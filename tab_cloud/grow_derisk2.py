# -*- coding: utf-8 -*-
"""Idea 1 变体 B：保守生长（针对 v1 的失败原因修正）

v1 失败原因诊断：
  1. 1% 分位裁剪会削掉真实结构（吸收=0 的样本 IoU 也从 0.394 掉到 0.079）
  2. 吸收判据用 min(体素数) 作分母，种子小时几乎什么都满足 -> 吞进无关物体（31 条变差）

变体 B 的修正：
  * 不做分位裁剪（与"生长前"口径一致，只隔离"吸收"本身的影响）
  * 重叠分母改为 max(体素数) —— 要求双向多数重叠
  * 每轮只吸收**最匹配的那一个**（贪心），最多 4 轮
  * 尺寸护栏：合并后任一轴超过种子 1.6 倍就撤销并停止
"""
import glob
import json
import os
import sys

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
SAM_PATH = os.environ.get('SAM_PATH', '/root/autodl-tmp/models/sam3')
OUT = os.environ.get('GB_OUT', '/root/gr/results_b.jsonl')

K_FRAMES = int(os.environ.get('GB_K', '24'))
THRESH = float(os.environ.get('GB_THRESH', '0.5'))
VOXEL = float(os.environ.get('GB_VOXEL', '0.06'))
OVERLAP = float(os.environ.get('GB_OVERLAP', '0.45'))
MAX_SEEDS = int(os.environ.get('GB_SEEDS', '10'))
ROUNDS = int(os.environ.get('GB_ROUNDS', '4'))
SIZE_GUARD = float(os.environ.get('GB_GUARD', '1.6'))
MAX_PTS = 1500

sys.path.insert(0, TAB)
from PIL import Image  # noqa: E402
import cv2  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np  # noqa: E402


def iou3(g, p):
    g = np.asarray(g, float); p = np.asarray(p, float)
    gmn, gmx = g[:3] - g[3:] / 2, g[:3] + g[3:] / 2
    pmn, pmx = p[:3] - p[3:] / 2, p[:3] + p[3:] / 2
    inter = np.maximum(0, np.minimum(gmx, pmx) - np.maximum(gmn, pmn))
    vi = float(inter.prod())
    if vi <= 0:
        return 0.0
    vg, vp = float(g[3:].prod()), float(p[3:].prod())
    den = vg + vp - vi
    return vi / den if den > 0 else 0.0


def vox(pts, size):
    return set(map(tuple, np.floor(pts / size).astype(np.int64)))


def raw_box(pts):
    if len(pts) == 0:
        return np.zeros(6)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    return np.concatenate([(mn + mx) / 2, mx - mn])


def true_class(scene, object_id):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[object_id] if 0 <= object_id < len(labels) else None


def grow_conservative(seed_idx, cands):
    cur = cands[seed_idx]['pts']
    seed_size = cands[seed_idx]['box'][3:].copy()
    cur_vox = cands[seed_idx]['vox']
    used = {seed_idx}
    absorbed = 0
    for _ in range(ROUNDS):
        best_j, best_ov = -1, OVERLAP
        for j, c in enumerate(cands):
            if j in used or len(cur_vox) == 0:
                continue
            inter = len(c['vox'] & cur_vox)
            denom = max(len(c['vox']), len(cur_vox)) or 1
            ov = inter / denom
            if ov > best_ov:
                best_j, best_ov = j, ov
        if best_j < 0:
            break
        merged = np.concatenate([cur, cands[best_j]['pts']], axis=0)
        mb = raw_box(merged)
        if np.any(mb[3:] > seed_size * SIZE_GUARD):
            break                       # 尺寸护栏：撤销并停止
        cur = merged
        cur_vox = vox(cur, VOXEL)
        used.add(best_j)
        absorbed += 1
    return cur, absorbed


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    import torch
    from transformers import Sam3Processor, Sam3Model
    print(f'[gb] 保守生长 K={K_FRAMES} vox={VOXEL} ov>={OVERLAP} guard={SIZE_GUARD}', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, gt = a['scene_id'], int(a['object_id']), a['gt_bbox']
            cls = true_class(scene, oid)
            if not cls:
                continue
            info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
            frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            if not frames:
                continue
            step = max(1, len(frames) // K_FRAMES)
            picked = frames[::step][:K_FRAMES]

            cands = []
            for fi, f in enumerate(picked):
                try:
                    img = Image.open(f).convert('RGB')
                    _, results = segment_mask(proc, model, img, cls, THRESH)
                    masks = results.get('masks') if isinstance(results, dict) else None
                    if masks is None or len(masks) == 0:
                        continue
                    scores = results.get('scores')
                    fp = _frame_points(f, info, DATA, scene)
                    if fp is None:
                        continue
                    pts_w, ui, vi, ch, cw = fp
                    for sid in range(len(masks)):
                        m = _mask_to_np(masks[sid])
                        if m is None or m.sum() == 0:
                            continue
                        if m.shape[0] != ch or m.shape[1] != cw:
                            m = cv2.resize(m.astype(np.uint8), (cw, ch),
                                           interpolation=cv2.INTER_NEAREST) > 0
                        pts = pts_w[m[vi, ui]]
                        if pts.shape[0] < 10:
                            continue
                        pv = pts if len(pts) <= MAX_PTS else pts[
                            np.random.RandomState(0).choice(len(pts), MAX_PTS, replace=False)]
                        mn, mx = pts.min(axis=0), pts.max(axis=0)
                        box = np.concatenate([(mn + mx) / 2, mx - mn])
                        try:
                            sam = float(scores[sid]) if scores is not None and len(scores) > sid else 0.5
                        except Exception:
                            sam = 0.5
                        cands.append({'pts': pv, 'vox': vox(pv, VOXEL), 'box': box,
                                      'sam': sam, 'frame': fi})
                except Exception:
                    continue
            if not cands:
                fout.write(json.dumps({'idx': idx, 'n': 0}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            cands.sort(key=lambda c: -c['sam'])
            orig = [iou3(gt, c['box']) for c in cands]
            best_orig = max(orig)

            seeds = list(range(min(MAX_SEEDS, len(cands))))
            grown = []
            for si in seeds:
                pts2, nab = grow_conservative(si, cands)
                grown.append((float(iou3(gt, raw_box(pts2))), si, nab))
            best_grown, best_si, best_nab = max(grown, key=lambda x: x[0])

            pts_r, nab_r = grow_conservative(0, cands)
            real_grown = float(iou3(gt, raw_box(pts_r)))

            rec = {'idx': idx, 'cls': cls, 'n': len(cands),
                   'best_orig': round(float(best_orig), 4), 'best_grown': round(float(best_grown), 4),
                   'grown_seed_rank': best_si, 'absorbed': best_nab,
                   'real_orig': round(float(orig[0]), 4), 'real_grown': round(real_grown, 4),
                   'real_absorbed': nab_r}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[gb] {n}/{len(idx_list)} idx={idx} n={len(cands)} "
                  f"orig={best_orig:.3f}->{best_grown:.3f}(吸{best_nab}) | "
                  f"real {orig[0]:.3f}->{real_grown:.3f}(吸{nab_r})", flush=True)
        except Exception as e:
            import traceback
            print(f'[gb] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[gb] DONE', flush=True)


if __name__ == '__main__':
    main()
