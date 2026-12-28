# -*- coding: utf-8 -*-
"""v5.0 Gate A 零 API 隔离验证器：评测 Pillar 1（3D 核心反投影像素锁定重建 + 局部 RGB-D 地面物理接地）。

测试集合（约 72 条，基于 v4.3 全量结果，零 VLM / API 费用）：
  - mid_picked：v4.3 中全部已被后端选对但几何落在 0.25..0.50 的样本；
  - guard_ge0.5：35 条 v4.3 >= 0.50 保护样本（优先覆盖阶梯地面高危压力用例 14,74,92,102,121,142,145,162,163,164,170,214,224,235）。
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
sys.path.insert(0, TAB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.tools.diag_candidates import _load_info  # noqa: E402
from agent.tools.sub_tools import load_extrinsics  # noqa: E402
_our_method_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _our_method_root not in sys.path:
    sys.path.insert(0, _our_method_root)
from our_method.view_consensus import fuse_rgbd_scene_cloud  # noqa: E402
from datasets.scanref import read_axis_alignment  # noqa: E402
from e2e_harness_eval import complete_target_bbox_core_projection, iou_3d  # noqa: E402

STRESS_GUARD_IDS = [14, 74, 92, 102, 121, 142, 145, 162, 163, 164, 170, 214, 224, 235]


def _seed_points_from_bbox(pts_scene, bbox):
    if pts_scene is None or len(pts_scene) == 0 or bbox is None:
        return np.zeros((0, 3), dtype=np.float32)
    b = np.asarray(bbox, dtype=np.float64).reshape(6)
    mn = b[:3] - b[3:] * 0.5
    mx = b[:3] + b[3:] * 0.5
    m = np.all((pts_scene >= mn) & (pts_scene <= mx), axis=1)
    return pts_scene[m].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v43', default='/root/autodl-tmp/e2e_results/results_e2e_full250_v43.jsonl')
    ap.add_argument('--anno', default='/root/anno_250_with_gt.json')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--frames_dir', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--sam_path', default='/root/autodl-tmp/models/sam3')
    ap.add_argument('--out', default='/root/autodl-tmp/e2e_results/results_gate_a_core_v5.jsonl')
    ap.add_argument('--k_views', type=int, default=32)
    ap.add_argument('--thresh', type=float, default=0.45)
    ap.add_argument('--n_guard', type=int, default=35)
    args = ap.parse_args()

    import torch
    from transformers import Sam3Processor, Sam3Model

    anno = {int(a['idx']): a for a in json.load(open(args.anno, encoding='utf-8'))}
    v43 = {int(r['idx']): r for r in (json.loads(l) for l in open(args.v43, encoding='utf-8') if l.strip())}

    mid_ids = sorted(i for i, r in v43.items() if 0.25 <= float(r.get('pred_iou', 0.0)) < 0.5 and r.get('pred_bbox'))
    good_all = sorted(i for i, r in v43.items() if float(r.get('pred_iou', 0.0)) >= 0.5 and r.get('pred_bbox'))
    guard_set = [i for i in STRESS_GUARD_IDS if i in good_all]
    rem_good = [i for i in good_all if i not in set(guard_set)]
    need = max(0, int(args.n_guard) - len(guard_set))
    if need > 0 and rem_good:
        if len(rem_good) <= need:
            guard_set.extend(rem_good)
        else:
            step = len(rem_good) / float(need)
            guard_set.extend(rem_good[int(k * step)] for k in range(need))
    guard_set = sorted(guard_set[:args.n_guard])

    eval_ids = [(i, 'mid_picked') for i in mid_ids] + [(i, 'guard_ge0.5') for i in guard_set]
    eval_ids.sort(key=lambda x: (anno[x[0]]['scene_id'], x[0]))

    done = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    done.add(int(json.loads(line)['idx']))

    print(f"[gate_a_core] target={len(eval_ids)} (mid={len(mid_ids)}, guard={len(guard_set)}), skipped={len(done)}", flush=True)

    proc = Sam3Processor.from_pretrained(args.sam_path)
    model = Sam3Model.from_pretrained(args.sam_path, dtype=torch.float16).to('cuda:0').eval()

    scene_cache = {}
    fout = open(args.out, 'a', encoding='utf-8')
    for n, (idx, bucket) in enumerate(eval_ids, 1):
        if idx in done:
            continue
        t0 = time.time()
        a = anno[idx]
        r_old = v43[idx]
        scene = a['scene_id']
        if scene not in scene_cache:
            scene_cache.clear()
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
            n_bg = min(24, len(all_triples))
            bg_pos = np.round(np.linspace(0, max(0, len(all_triples) - 1), n_bg)).astype(int) if n_bg > 0 else []
            pts_scene, _ = fuse_rgbd_scene_cloud([all_triples[int(i)] for i in bg_pos], info, axis, max_points=180000)
            scene_cache[scene] = {
                'info': info, 'axis': axis, 'all_triples': all_triples,
                'pts_scene': pts_scene, 'fp_cache': {}, 'dep_cache': {}, 'img_cache': {},
            }

        sc = scene_cache[scene]
        orig_bbox = r_old['pred_bbox']
        orig_pts = _seed_points_from_bbox(sc['pts_scene'], orig_bbox)
        win_c = {'bbox': orig_bbox, 'pts_aligned': orig_pts}

        fin_bbox, _, c_meta = complete_target_bbox_core_projection(
            proc, model, win_c, r_old['target_cls'], sc['all_triples'], sc['info'], sc['axis'],
            pts_scene=sc['pts_scene'], sc_data=sc, k_views=args.k_views,
            thresh=args.thresh, use_floor_grounding=True,
        )
        old_iou = iou_3d(a['gt_bbox'], orig_bbox)
        core_iou = iou_3d(a['gt_bbox'], c_meta.get('core_bbox', orig_bbox))
        new_iou = iou_3d(a['gt_bbox'], fin_bbox)
        rec = {
            'idx': idx,
            'bucket': bucket,
            'scene_id': scene,
            'target_cls': r_old['target_cls'],
            'old_iou': round(old_iou, 4),
            'core_iou': round(core_iou, 4),
            'new_iou': round(new_iou, 4),
            'core_refined': bool(c_meta.get('core_refined', False)),
            'floor_grounded': bool(c_meta.get('floor_grounded', False)),
            'views_used': int(c_meta.get('views_used', 0)),
            'n_accepted': int(c_meta.get('n_accepted', 0)),
            'azimuth_span_deg': float(c_meta.get('azimuth_span_deg', 0.0)),
            'vol_ratio': c_meta.get('vol_ratio', 1.0),
            'core_ret': c_meta.get('core_ret', 1.0),
            'reason': c_meta.get('reason', ''),
            'elapsed_s': round(time.time() - t0, 2),
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fout.flush()
        print(
            f"[gateA] {n:2d}/{len(eval_ids)} {bucket:11s} idx={idx:3d} {r_old['target_cls'][:12]:12s} "
            f"IoU:{old_iou:.3f}->{core_iou:.3f}->{new_iou:.3f} "
            f"core={int(rec['core_refined'])} flr={int(rec['floor_grounded'])} "
            f"acc={rec['n_accepted']}/{rec['views_used']} {rec['elapsed_s']:.1f}s",
            flush=True,
        )

    fout.close()
    rows = [json.loads(l) for l in open(args.out, encoding='utf-8') if l.strip()]
    print("\n=== v5.0 Gate A 核心投影补全 + 局部物理接地汇总 ===")
    for nm in ('OVERALL', 'mid_picked', 'guard_ge0.5'):
        sub = rows if nm == 'OVERALL' else [r for r in rows if r['bucket'] == nm]
        if not sub:
            continue
        o_l = [r['old_iou'] for r in sub]
        c_l = [r['core_iou'] for r in sub]
        n_l = [r['new_iou'] for r in sub]
        wc = sum(r['old_iou'] < 0.5 and r['core_iou'] >= 0.5 for r in sub)
        lc = sum(r['old_iou'] >= 0.5 and r['core_iou'] < 0.5 for r in sub)
        wf = sum(r['old_iou'] < 0.5 and r['new_iou'] >= 0.5 for r in sub)
        lf = sum(r['old_iou'] >= 0.5 and r['new_iou'] < 0.5 for r in sub)
        print(
            f"[{nm:11s} n={len(sub):2d}] mIoU:{np.mean(o_l):.4f}->{np.mean(c_l):.4f}->{np.mean(n_l):.4f} | "
            f"core@0.5:{sum(x>=0.5 for x in o_l)}->{sum(x>=0.5 for x in c_l)} (+{wc}/-{lc}, net {wc-lc:+d}) | "
            f"final@0.5:{sum(x>=0.5 for x in n_l)} (+{wf}/-{lf}, net {wf-lf:+d}) | "
            f"core={sum(r['core_refined'] for r in sub)} flr={sum(r['floor_grounded'] for r in sub)}"
        )


if __name__ == '__main__':
    main()
