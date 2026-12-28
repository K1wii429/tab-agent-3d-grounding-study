# -*- coding: utf-8 -*-
"""Stage 3 独立零 API 验证器（在 v2.1 预测结果上隔离评测目标锁定多角度 3D 精修增益）

选取 v2.1 中已被后端选对但几何欠佳的全部 33 条样本（0.25 <= pred_iou < 0.50）
以及 15 条均匀抽样高分保底样本（pred_iou >= 0.50），共 48 条按场景分组评测：
  - 零 VLM / API 费用；
  - 从 v2.1 的 pred_bbox 裁剪纯 RGB-D 点云初始化 orig_pts，仅运行 refine_target_bbox_multiview；
  - 打印两桶各自与总体的 @0.5 净增及平均耗时。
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
from e2e_harness_eval import iou_3d, refine_target_bbox_multiview  # noqa: E402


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
    ap.add_argument('--v21', default='/root/autodl-tmp/e2e_results/results_e2e_full250_v21.jsonl')
    ap.add_argument('--anno', default='/root/anno_250_with_gt.json')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--frames_dir', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--sam_path', default='/root/autodl-tmp/models/sam3')
    ap.add_argument('--out', default='/root/autodl-tmp/e2e_results/results_stage3_val48.jsonl')
    ap.add_argument('--k_views', type=int, default=12)
    ap.add_argument('--thresh', type=float, default=0.35)
    ap.add_argument('--n_guard', type=int, default=15)
    args = ap.parse_args()

    import torch
    from transformers import Sam3Processor, Sam3Model

    anno = {int(a['idx']): a for a in json.load(open(args.anno, encoding='utf-8'))}
    v21 = {int(r['idx']): r for r in (json.loads(l) for l in open(args.v21, encoding='utf-8') if l.strip())}

    mid33 = sorted(i for i, r in v21.items() if 0.25 <= float(r.get('pred_iou', 0.0)) < 0.5)
    good_all = sorted(i for i, r in v21.items() if float(r.get('pred_iou', 0.0)) >= 0.5)
    if len(good_all) <= args.n_guard:
        guard = good_all
    else:
        step = len(good_all) / float(args.n_guard)
        guard = [good_all[int(k * step)] for k in range(args.n_guard)]

    eval_ids = [(i, 'mid_0.25_0.5') for i in mid33] + [(i, 'guard_ge0.5') for i in guard]
    eval_ids.sort(key=lambda x: (anno[x[0]]['scene_id'], x[0]))

    done = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    done.add(int(json.loads(line)['idx']))

    print(f"[stage3_val] target={len(eval_ids)} (mid={len(mid33)}, guard={len(guard)}), skipped={len(done)}", flush=True)

    proc = Sam3Processor.from_pretrained(args.sam_path)
    model = Sam3Model.from_pretrained(args.sam_path, dtype=torch.float16).to('cuda:0').eval()

    scene_cache = {}
    fout = open(args.out, 'a', encoding='utf-8')
    for n, (idx, bucket) in enumerate(eval_ids, 1):
        if idx in done:
            continue
        t0 = time.time()
        a = anno[idx]
        r_old = v21[idx]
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
                'pts_scene': pts_scene, 'fp_cache': {}, 'img_cache': {},
            }

        sc = scene_cache[scene]
        orig_bbox = r_old['pred_bbox']
        orig_pts = _seed_points_from_bbox(sc['pts_scene'], orig_bbox)
        win_c = {'bbox': orig_bbox, 'pts_aligned': orig_pts}

        ref_bbox, _, ref_meta = refine_target_bbox_multiview(
            proc, model, win_c, r_old['target_cls'], sc['all_triples'], sc['info'], sc['axis'],
            sc_data=sc, k_views=args.k_views, thresh_refine=args.thresh,
            q_low=2.0, q_high=98.0, tail_jump_ratio=0.20,
        )
        old_iou = iou_3d(a['gt_bbox'], orig_bbox)
        new_iou = iou_3d(a['gt_bbox'], ref_bbox)
        rec = {
            'idx': idx,
            'bucket': bucket,
            'scene_id': scene,
            'target_cls': r_old['target_cls'],
            'old_iou': round(old_iou, 4),
            'new_iou': round(new_iou, 4),
            'refined': bool(ref_meta.get('refined', False)),
            'views_used': int(ref_meta.get('views_used', 0)),
            'n_accepted': int(ref_meta.get('n_accepted', 0)),
            'azimuth_span_deg': float(ref_meta.get('azimuth_span_deg', 0.0)),
            'reason': ref_meta.get('reason', ''),
            'elapsed_s': round(time.time() - t0, 2),
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fout.flush()
        print(
            f"[stage3] {n:2d}/{len(eval_ids)} {bucket:12s} idx={idx:3d} {r_old['target_cls'][:12]:12s} "
            f"IoU:{old_iou:.3f}->{new_iou:.3f} ref={int(rec['refined'])} "
            f"acc={rec['n_accepted']}/{rec['views_used']} {rec['elapsed_s']:.1f}s",
            flush=True,
        )

    fout.close()

    rows = [json.loads(l) for l in open(args.out, encoding='utf-8') if l.strip()]
    print("\n=== Stage 3 隔离精修验证汇总 ===")
    for nm in ('OVERALL', 'mid_0.25_0.5', 'guard_ge0.5'):
        sub = rows if nm == 'OVERALL' else [r for r in rows if r['bucket'] == nm]
        if not sub:
            continue
        o_l = [r['old_iou'] for r in sub]
        n_l = [r['new_iou'] for r in sub]
        w = sum(r['old_iou'] < 0.5 and r['new_iou'] >= 0.5 for r in sub)
        lo = sum(r['old_iou'] >= 0.5 and r['new_iou'] < 0.5 for r in sub)
        print(
            f"[{nm:12s} n={len(sub):2d}] mIoU: {np.mean(o_l):.4f}->{np.mean(n_l):.4f} | "
            f"@0.5: {sum(x>=0.5 for x in o_l)}->{sum(x>=0.5 for x in n_l)} (+{w}/-{lo}, net {w-lo:+d}) | "
            f"refined={sum(r['refined'] for r in sub)}/{len(sub)}"
        )


if __name__ == '__main__':
    main()
