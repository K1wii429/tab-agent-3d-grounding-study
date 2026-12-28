# -*- coding: utf-8 -*-
"""v5.0 Gate B 隔离验证器：在 15 条前端低召回/截断且 TAB-Base 命中的样本上单独验证 Pillar 2 主动视觉救援恢复率。"""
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
from e2e_harness_eval import iou_3d, run_active_visual_rescue  # noqa: E402

DEFAULT_RESCUE_IDS = '23,32,42,44,52,65,108,155,174,188,195,199,209,240,248'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v43', default='/root/autodl-tmp/e2e_results/results_e2e_full250_v43.jsonl')
    ap.add_argument('--anno', default='/root/anno_250_with_gt.json')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--frames_dir', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--sam_path', default='/root/autodl-tmp/models/sam3')
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    ap.add_argument('--idx_list', default=DEFAULT_RESCUE_IDS)
    ap.add_argument('--out', default='/root/autodl-tmp/e2e_results/results_gate_b_rescue_v5.jsonl')
    ap.add_argument('--img_dir', default='/root/autodl-tmp/e2e_results/imgs_gate_b_rescue_v5')
    ap.add_argument('--k_views', type=int, default=32)
    args = ap.parse_args()

    import torch
    from transformers import Sam3Processor, Sam3Model
    from agent.client import Client

    anno = {int(a['idx']): a for a in json.load(open(args.anno, encoding='utf-8'))}
    v43 = {int(r['idx']): r for r in (json.loads(l) for l in open(args.v43, encoding='utf-8') if l.strip())}
    ids = [int(x) for x in args.idx_list.replace(' ', '').split(',') if x]
    ids.sort(key=lambda i: (anno[i]['scene_id'], i))

    done = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(args.img_dir, exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    done.add(int(json.loads(line)['idx']))

    print(f"[gate_b_rescue] target={len(ids)}, skipped={len(done)}", flush=True)
    proc = Sam3Processor.from_pretrained(args.sam_path)
    model = Sam3Model.from_pretrained(args.sam_path, dtype=torch.float16).to('cuda:0').eval()
    client = Client(args.model)

    scene_cache = {}
    fout = open(args.out, 'a', encoding='utf-8')
    for n, idx in enumerate(ids, 1):
        if idx in done:
            continue
        t0 = time.time()
        a = anno[idx]
        r_old = v43.get(idx, {})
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
        tc_old = r_old.get('target_cls', 'object')
        r_box, _, r_meta = run_active_visual_rescue(
            proc, model, client, a['description'], tc_old, sc['all_triples'], sc['info'], sc['axis'],
            sc['pts_scene'], args.img_dir, idx, sc_data=sc, k_views=args.k_views, use_floor_grounding=True,
        )
        old_iou = float(r_old.get('pred_iou', 0.0))
        new_iou = iou_3d(a['gt_bbox'], r_box) if r_box is not None else 0.0
        rec = {
            'idx': idx,
            'scene_id': scene,
            'old_cls': tc_old,
            'seg_prompt': r_meta.get('seg_prompt', ''),
            'old_iou': round(old_iou, 4),
            'new_iou': round(new_iou, 4),
            'succeeded': bool(r_meta.get('succeeded', False)),
            'tile_picked': int(r_meta.get('tile_picked', 0)),
            'views_used': int(r_meta.get('views_used', 0)),
            'n_accepted': int(r_meta.get('n_accepted', 0)),
            'core_refined': bool(r_meta.get('core_refined', False)),
            'floor_grounded': bool(r_meta.get('floor_grounded', False)),
            'reason': r_meta.get('reason', ''),
            'elapsed_s': round(time.time() - t0, 2),
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fout.flush()
        print(
            f"[gateB] {n:2d}/{len(ids)} idx={idx:3d} cls={tc_old[:10]:10s}->'{rec['seg_prompt'][:12]:12s}' "
            f"IoU:{old_iou:.3f}->{new_iou:.3f} ok={int(rec['succeeded'])} "
            f"tile=F{rec['tile_picked']} acc={rec['n_accepted']}/{rec['views_used']} {rec['elapsed_s']:.1f}s",
            flush=True,
        )

    fout.close()
    rows = [json.loads(l) for l in open(args.out, encoding='utf-8') if l.strip()]
    hits5 = sum(r['new_iou'] >= 0.5 for r in rows)
    hits25 = sum(r['new_iou'] >= 0.25 for r in rows)
    print(f"\n=== v5.0 Gate B 主动视觉救援汇总 (n={len(rows)}) ===")
    print(f"Mask 成功选中={sum(r['succeeded'] for r in rows)}/{len(rows)} | 救援至 @0.25={hits25}/{len(rows)} | 救援至 @0.5={hits5}/{len(rows)}")


if __name__ == '__main__':
    main()
