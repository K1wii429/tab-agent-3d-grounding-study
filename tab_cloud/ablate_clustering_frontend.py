# -*- coding: utf-8 -*-
"""Suite A-2：同 SAM3 掩码前端聚类对比消融（3D AABB IoU 并查集 vs 视角共识聚类）。

在完全相同的 24 帧与 SAM3 分割掩码输入（thresh=0.45）下，对比：
  1) AABB-Union 基线：仅按 3D AABB IoU >= 0.25 做连通分量合并，同尺度点云清洗与 top-14 截断；
  2) View-Consensus：我们的方法（深度遮挡感知可见性投影 + 跨视角投票矩阵 + 同帧互斥 + 凝聚聚类）。

输出逐条配对 JSONL（仅用于前端 Oracle@0.5 / Oracle@0.25 / mIoU / 簇数统计）。
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
sys.path.insert(0, TAB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_our_method_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _our_method_root not in sys.path:
    sys.path.insert(0, _our_method_root)
from our_method.view_consensus import (  # noqa: E402
    _clean_instance_points,
    build_frame_label_map,
    cluster_masks_view_consensus,
    compute_robust_aabb,
)
from e2e_harness_eval import (  # noqa: E402
    _safe_frame_points,
    iou_3d,
    is_valid_bbox,
    parse_query_targets,
)


def _node_aabb(pts):
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return np.concatenate([(mn + mx) * 0.5, np.maximum(mx - mn, 1e-3)]).astype(np.float64)


def cluster_masks_aabb_baseline(mask_nodes, iou_thresh=0.25, max_clusters=14, clean_mode='strict'):
    """Matched-budget 3D AABB IoU connected-component baseline over identical SAM3 masks."""
    n = len(mask_nodes)
    if n == 0:
        return []
    node_boxes = [_node_aabb(np.asarray(nd['pts'], dtype=np.float32)) for nd in mask_nodes]
    parent = list(range(n))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if iou_3d(node_boxes[i], node_boxes[j]) >= float(iou_thresh):
                _union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    clusters = []
    for members in groups.values():
        pts_cat = np.vstack([np.asarray(mask_nodes[m]['pts'], dtype=np.float32) for m in members])
        if len(pts_cat) < 20:
            continue
        pts_clean = _clean_instance_points(pts_cat, clean_mode=clean_mode)
        if len(pts_clean) < 15:
            pts_clean = pts_cat
        bbox, pts_final = compute_robust_aabb(pts_clean, q_low=0.0, q_high=100.0, tail_jump_ratio=0.0)
        if not is_valid_bbox(bbox):
            continue
        frames = {int(mask_nodes[m]['frame_idx']) for m in members}
        mean_sc = float(np.mean([float(mask_nodes[m].get('score', 0.5)) for m in members]))
        clusters.append({
            'node_ids': sorted(members),
            'n_frames': len(frames),
            'mean_score': mean_sc,
            'bbox': [float(x) for x in bbox],
            'pts_aligned': pts_final,
        })

    clusters.sort(
        key=lambda c: (int(c['n_frames']), float(c['mean_score']), len(c['pts_aligned'])),
        reverse=True,
    )
    if len(clusters) > 6:
        mv = [c for c in clusters if int(c['n_frames']) >= 2]
        if len(mv) >= 4:
            clusters = mv
    if max_clusters is not None and int(max_clusters) > 0:
        clusters = clusters[:int(max_clusters)]
    return clusters


def extract_mask_nodes_for_frames(proc, model, fine_triples, info, axis, cls_name, thresh=0.45, sc_data=None):
    """Run SAM3 once on fixed frames and collect identical mask_nodes + frames_meta."""
    from agent.tools.diag_candidates import _mask_to_np
    from agent.tools.sub_tools import segment_mask

    W_c, H_c = int(info['colorWidth']), int(info['colorHeight'])
    fp_cache = sc_data['fp_cache'] if sc_data is not None else {}
    dep_cache = sc_data['dep_cache'] if sc_data is not None else {}
    img_cache = sc_data['img_cache'] if sc_data is not None else {}

    mask_nodes = []
    frames_meta = []
    for f_i, (rgb_p, dep_p, T_d2w) in enumerate(fine_triples):
        img = img_cache.get(rgb_p)
        if img is None:
            img = Image.open(rgb_p).convert('RGB')
            if sc_data is not None:
                img_cache[rgb_p] = img
        _, res = segment_mask(proc, model, img, cls_name, thresh)
        ms = res.get('masks') if isinstance(res, dict) else None
        sc = res.get('scores') if isinstance(res, dict) else None

        if rgb_p in dep_cache:
            dep_m = dep_cache[rgb_p]
        else:
            dep_m = None
            if os.path.exists(dep_p):
                d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
                if d_raw is not None:
                    dep_m = d_raw.astype(np.float32) / 1000.0
            if sc_data is not None:
                dep_cache[rgb_p] = dep_m

        local_masks = []
        if ms is not None and len(ms) > 0:
            fp = fp_cache.get(rgb_p)
            if fp is None:
                fp = _safe_frame_points(rgb_p, dep_p, T_d2w, info, axis)
                if sc_data is not None:
                    fp_cache[rgb_p] = fp
            if fp is not None:
                pts_w, ui, vi, ch, cw = fp
                for sid in range(len(ms)):
                    m = _mask_to_np(ms[sid])
                    if m is None or m.sum() < 50:
                        continue
                    if m.shape[0] != ch or m.shape[1] != cw:
                        m = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                    sel = m[vi, ui]
                    if sel.sum() < 20:
                        continue
                    pts = pts_w[sel]
                    score = float(sc[sid]) if sc is not None and len(sc) > sid else 0.5
                    local_id = len(local_masks)
                    local_masks.append(m)
                    mask_nodes.append({
                        'frame_idx': f_i,
                        'local_id': local_id,
                        'pts': pts.astype(np.float32),
                        'score': score,
                    })

        lmap = build_frame_label_map(local_masks, H_c, W_c)
        frames_meta.append({'T_d2w': T_d2w, 'label_map': lmap, 'depth_m': dep_m, 'rgb_path': rgb_p})

    return mask_nodes, frames_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anno', default='/root/anno_250_with_gt.json')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--frames_dir', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--sam_path', default='/root/autodl-tmp/models/sam3')
    ap.add_argument('--out', default='/root/autodl-tmp/e2e_results/ablation_suite_a/clustering_aabb_vs_vc.jsonl')
    ap.add_argument('--only_idx', default='')
    ap.add_argument('--k_frames', type=int, default=24)
    ap.add_argument('--thresh', type=float, default=0.45)
    ap.add_argument('--tau_vc', type=float, default=0.55)
    ap.add_argument('--aabb_iou_thresh', type=float, default=0.25)
    ap.add_argument('--max_clusters', type=int, default=14)
    ap.add_argument('--cached_parse', default='')
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    args = ap.parse_args()

    anno_list = json.load(open(args.anno, encoding='utf-8'))
    if args.only_idx:
        keep = {int(x) for x in args.only_idx.replace(' ', '').split(',') if x.strip()}
        anno_list = [a for a in anno_list if int(a['idx']) in keep]
    anno_list.sort(key=lambda a: (a['scene_id'], int(a['idx'])))

    parsed_map = {}
    if args.cached_parse:
        with open(args.cached_parse, encoding='utf-8') as fc:
            for line in fc:
                if line.strip():
                    rec = json.loads(line)
                    parsed_map[int(rec['idx'])] = rec

    planned_sig = [[int(a['idx']), hashlib.sha256(a['description'].encode('utf-8')).hexdigest()] for a in anno_list]
    cfg_sig = {
        'suite': 'suite_a_cluster_ablation',
        'k_frames': args.k_frames, 'thresh': args.thresh, 'tau_vc': args.tau_vc,
        'aabb_iou_thresh': args.aabb_iou_thresh, 'max_clusters': args.max_clusters,
    }
    run_id = hashlib.sha256(json.dumps({'planned': planned_sig, 'cfg': cfg_sig}, sort_keys=True).encode('utf-8')).hexdigest()[:16]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    mf_path = args.out + '.manifest.json'
    if os.path.exists(mf_path):
        mf = json.load(open(mf_path, encoding='utf-8'))
        if mf.get('run_id') != run_id:
            raise RuntimeError(f'Manifest mismatch: {mf.get("run_id")} vs {run_id}')
    else:
        with open(mf_path, 'w', encoding='utf-8') as fmf:
            json.dump({'run_id': run_id, 'planned_ids': [int(a['idx']) for a in anno_list], 'cfg': cfg_sig}, fmf, ensure_ascii=False, indent=2)

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as f_in:
            for line in f_in:
                if line.strip():
                    try:
                        done.add(int(json.loads(line)['idx']))
                    except Exception:
                        continue

    import torch
    from transformers import Sam3Processor, Sam3Model
    from agent.client import Client
    from agent.tools.diag_candidates import _load_info
    from agent.tools.sub_tools import load_extrinsics
    from datasets.scanref import read_axis_alignment

    proc = Sam3Processor.from_pretrained(args.sam_path)
    model = Sam3Model.from_pretrained(args.sam_path, dtype=torch.float16).to('cuda:0').eval()
    client = None if parsed_map else Client(args.model)

    scene_cache = {}
    mask_cache = {}
    fout = open(args.out, 'a', encoding='utf-8')

    for n_q, a in enumerate(anno_list, 1):
        idx = int(a['idx'])
        if idx in done:
            continue
        t0 = time.time()
        scene = a['scene_id']
        desc = a['description']
        gt_bbox = a.get('gt_bbox')

        if scene not in scene_cache:
            scene_cache.clear()
            mask_cache.clear()
            txt_p = os.path.join(args.scene_dir, scene, scene + '.txt')
            info = _load_info(txt_p)
            axis = np.asarray(read_axis_alignment(txt_p), dtype=np.float64)
            jpgs = sorted(glob.glob(os.path.join(args.frames_dir, scene, '*.jpg')))
            all_triples = []
            for f in jpgs:
                ext = f.replace('.jpg', '.txt')
                dep = f.replace('.jpg', '.png')
                if not (os.path.exists(ext) and os.path.exists(dep)):
                    continue
                T = load_extrinsics(ext)
                if hasattr(T, 'cpu'):
                    T = T.cpu().numpy()
                T = np.asarray(T, dtype=np.float64)
                if np.isfinite(T).all():
                    all_triples.append((f, dep, T))
            base_k = min(24, int(args.k_frames))
            step_v21 = max(1, len(jpgs) // max(1, base_k))
            picked_set = set(jpgs[::step_v21][:base_k])
            fine_triples = [t for t in all_triples if t[0] in picked_set]
            scene_cache[scene] = {
                'info': info, 'axis': axis, 'fine_triples': fine_triples,
                'fp_cache': {}, 'dep_cache': {}, 'img_cache': {},
            }

        sc_data = scene_cache[scene]
        if idx in parsed_map:
            target_cls = str(parsed_map[idx].get('target_cls') or 'object').strip().lower()
        else:
            target_cls, _, _ = parse_query_targets(client, desc, return_explicit=True)

        mkey = (scene, target_cls)
        if mkey not in mask_cache:
            mask_nodes, frames_meta = extract_mask_nodes_for_frames(
                proc, model, sc_data['fine_triples'], sc_data['info'], sc_data['axis'],
                target_cls, thresh=args.thresh, sc_data=sc_data,
            )
            aabb_clusters = cluster_masks_aabb_baseline(
                mask_nodes, iou_thresh=args.aabb_iou_thresh, max_clusters=args.max_clusters, clean_mode='strict',
            )
            vc_clusters = cluster_masks_view_consensus(
                mask_nodes, frames_meta, sc_data['axis'], sc_data['info'],
                tau_vc=args.tau_vc, min_covis=2, min_cluster_frames=1,
                bbox_q_low=0.0, bbox_q_high=100.0, bbox_tail_jump=0.0,
                clean_mode='strict',
            )
            if len(vc_clusters) > 6:
                mv = [c for c in vc_clusters if int(c.get('n_frames', 1)) >= 2]
                if len(mv) >= 4:
                    vc_clusters = mv
            vc_clusters = vc_clusters[:args.max_clusters]
            mask_cache[mkey] = (len(mask_nodes), aabb_clusters, vc_clusters)

        n_masks, aabb_clusters, vc_clusters = mask_cache[mkey]
        aabb_boxes = [c['bbox'] for c in aabb_clusters]
        vc_boxes = [c['bbox'] for c in vc_clusters]
        has_gt = gt_bbox is not None and is_valid_bbox(gt_bbox)
        aabb_or = max((iou_3d(gt_bbox, b) for b in aabb_boxes), default=0.0) if has_gt else None
        vc_or = max((iou_3d(gt_bbox, b) for b in vc_boxes), default=0.0) if has_gt else None

        rec = {
            'idx': idx, 'scene_id': scene, 'type': a.get('type', 'unknown'), 'run_id': run_id,
            'target_cls': target_cls, 'n_masks': n_masks,
            'aabb_n_clusters': len(aabb_boxes), 'vc_n_clusters': len(vc_boxes),
            'aabb_oracle_iou': float(aabb_or) if has_gt else None,
            'vc_oracle_iou': float(vc_or) if has_gt else None,
            'aabb_top14_bboxes': aabb_boxes,
            'vc_top14_bboxes': vc_boxes,
            'elapsed_s': round(time.time() - t0, 2),
        }
        fout.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
        fout.flush()
        print(
            f'[cluster_ablate] {n_q}/{len(anno_list)} idx={idx} cls={target_cls:10s} '
            f'aabb_or={aabb_or or 0.0:.3f}(nc={len(aabb_boxes)}) vc_or={vc_or or 0.0:.3f}(nc={len(vc_boxes)})',
            flush=True,
        )

    fout.close()
    print(f'[cluster_ablate] DONE -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
