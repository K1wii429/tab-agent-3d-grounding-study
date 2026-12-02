# -*- coding: utf-8 -*-
"""Idea 1 去风险实验：种子锚定的跨帧掩码生长

问题：54 条零分里 16 条卡在 IoU 0.25–0.5，不是选错物体，而是**掩码只切到一部分**。
做法：以某个候选为种子，把其它帧中与其**体素重叠足够**的候选点云并进来，再重算 AABB。
      不做全局聚类（已证明会碎片化），只做"从种子向外补全"。

两种口径：
  A. 神谕生长（oracle-grow）：对 SAM 前 10 个种子各生长一次，取最好的 → 方法上界
  B. 现实生长（real-grow）  ：只生长 SAM 分数最高的那个种子 → 近似 agent 会选的那个

判据（预设）：神谕生长后 ≥0.5 的条数 ≥8 → 值得投入实现。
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
OUT = os.environ.get('GR_OUT', '/root/gr/results.jsonl')

K_FRAMES = int(os.environ.get('GR_K', '24'))
THRESH = float(os.environ.get('GR_THRESH', '0.5'))
VOXEL = float(os.environ.get('GR_VOXEL', '0.06'))
OVERLAP = float(os.environ.get('GR_OVERLAP', '0.25'))
MAX_SEEDS = int(os.environ.get('GR_SEEDS', '10'))
MAX_ABSORB = int(os.environ.get('GR_MAXABSORB', '10'))
ROUNDS = int(os.environ.get('GR_ROUNDS', '2'))
MAX_PTS = 1500
TRIM = 0.01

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


def box_of(pts):
    if len(pts) == 0:
        return np.zeros(6)
    p = pts
    for ax in range(3):
        lo, hi = np.percentile(p[:, ax], [TRIM * 100, 100 - TRIM * 100])
        c = p[(p[:, ax] >= lo) & (p[:, ax] <= hi)]
        if len(c) >= 10:
            p = c
    mn, mx = p.min(axis=0), p.max(axis=0)
    return np.concatenate([(mn + mx) / 2, mx - mn])


def true_class(scene, object_id):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[object_id] if 0 <= object_id < len(labels) else None


def grow(seed_idx, cands):
    """从 seed 出发，吸收体素重叠足够的其它帧候选；返回 (生长后点云, 吸收数)"""
    seeds_pts = cands[seed_idx]['pts']
    cur = seeds_pts
    cur_vox = vox(cur, VOXEL)
    used = {seed_idx}
    absorbed = 0
    for _ in range(ROUNDS):
        added = False
        for j, c in enumerate(cands):
            if j in used:
                continue
            if len(cur_vox) == 0:
                break
            inter = len(c['vox'] & cur_vox)
            denom = min(len(c['vox']), len(cur_vox)) or 1
            if inter / denom < OVERLAP:
                continue
            # 防跑飞：候选点云不能比当前种子大太多
            if len(c['vox']) > 3 * len(cur_vox):
                continue
            cur = np.concatenate([cur, c['pts']], axis=0)
            used.add(j)
            absorbed += 1
            added = True
            if absorbed >= MAX_ABSORB:
                break
        cur_vox = vox(cur, VOXEL)
        if not added:
            break
    return cur, absorbed


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    import torch
    from transformers import Sam3Processor, Sam3Model
    print(f'[gr] SAM3 加载, K={K_FRAMES} voxel={VOXEL} overlap={OVERLAP} seeds={MAX_SEEDS}', flush=True)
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
                        if len(pts) > MAX_PTS:
                            sub = np.random.RandomState(0).choice(len(pts), MAX_PTS, replace=False)
                            pv = pts[sub]
                        else:
                            pv = pts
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
                print(f'[gr] {n}/{len(idx_list)} idx={idx} 无候选', flush=True)
                continue

            cands.sort(key=lambda c: -c['sam'])
            orig = [iou3(gt, c['box']) for c in cands]
            best_orig = max(orig)

            # A) 神谕生长：前 MAX_SEEDS 个种子各生长
            seeds = list(range(min(MAX_SEEDS, len(cands))))
            grown = []
            for si in seeds:
                pts2, nab = grow(si, cands)
                grown.append((float(iou3(gt, box_of(pts2))), si, nab))
            best_grown, best_si, best_nab = max(grown, key=lambda x: x[0])

            # B) 现实生长：只生长 SAM 最高分那个
            pts_r, nab_r = grow(0, cands)
            real_grown = float(iou3(gt, box_of(pts_r)))

            rec = {'idx': idx, 'cls': cls, 'n': len(cands),
                   'best_orig': round(float(best_orig), 4),
                   'best_grown': round(float(best_grown), 4),
                   'grown_seed_rank': best_si, 'absorbed': best_nab,
                   'real_orig': round(float(orig[0]), 4),
                   'real_grown': round(real_grown, 4), 'real_absorbed': nab_r}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[gr] {n}/{len(idx_list)} idx={idx} n={len(cands)} "
                  f"orig={best_orig:.3f} -> grown={best_grown:.3f} (吸{best_nab}) | "
                  f"real {orig[0]:.3f}->{real_grown:.3f}", flush=True)
        except Exception as e:
            import traceback
            print(f'[gr] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()

    fout.close()
    print('[gr] DONE', flush=True)


if __name__ == '__main__':
    main()
