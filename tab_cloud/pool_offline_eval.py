# -*- coding: utf-8 -*-
"""M1+M2：多帧候选池化 + 3D 一致性投票，离线评估。

对每条查询：
  1. 均匀取 K 帧，用**真实类别名**跑 SAM3，收集所有候选
  2. 每个候选反投影成 3D 框（center+size），记录帧号与点数
  3. 跨帧按 AABB IoU 连边 -> 并查集 -> 3D 簇
  4. score = 支持帧数 × (0.5 + 簇内平均 IoU)
  5. 最高簇 -> 融合出框（两种融合方式都算，便于对比）
  6. 与 GT 算 IoU，并与**基线实际结果**对比

输出：
  results.jsonl  每条一行
  控制台汇总：基线 vs 池化（V1 中位数融合 / V2 点并集）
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
OUT = os.environ.get('POOL_OUT', '/root/pool/results.jsonl')
BASELINE = os.environ.get('POOL_BASE', '/root/autodl-tmp/results_full250/results.jsonl')

K_FRAMES = int(os.environ.get('POOL_K', '16'))
THRESH = float(os.environ.get('POOL_THRESH', '0.5'))
TAU = float(os.environ.get('POOL_TAU', '0.25'))
TRIM = float(os.environ.get('POOL_TRIM', '0.01'))
MAX_CAND_PER_FRAME = int(os.environ.get('POOL_MAXCAND', '20'))
MIN_SUPPORT = int(os.environ.get('POOL_MINSUP', '2'))

sys.path.insert(0, TAB)
from PIL import Image  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np  # noqa: E402


def iou3(g, p):
    g = np.asarray(g, float)
    p = np.asarray(p, float)
    gmn, gmx = g[:3] - g[3:] / 2, g[:3] + g[3:] / 2
    pmn, pmx = p[:3] - p[3:] / 2, p[:3] + p[3:] / 2
    inter = np.maximum(0, np.minimum(gmx, pmx) - np.maximum(gmn, pmn))
    vi = float(inter.prod())
    if vi <= 0:
        return 0.0
    vg, vp = float(g[3:].prod()), float(p[3:].prod())
    den = vg + vp - vi
    return vi / den if den > 0 else 0.0


def pairwise_iou(boxes):
    """boxes: [N,6] center+size -> [N,N] IoU"""
    mn = boxes[:, :3] - boxes[:, 3:] / 2
    mx = boxes[:, :3] + boxes[:, 3:] / 2
    lo = np.maximum(mn[:, None, :], mn[None, :, :])
    hi = np.minimum(mx[:, None, :], mx[None, :, :])
    inter = np.clip(hi - lo, 0, None).prod(axis=2)
    vol = boxes[:, 3:].prod(axis=1)
    union = vol[:, None] + vol[None, :] - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def true_class(scene, object_id):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[object_id] if 0 <= object_id < len(labels) else None


def fuse_median(boxes):
    c = np.median(boxes[:, :3], axis=0)
    s = np.median(boxes[:, 3:], axis=0)
    return np.concatenate([c, s])


def fuse_points(pts_list):
    pts = np.concatenate(pts_list, axis=0)
    if TRIM > 0:
        for ax in range(3):
            lo, hi = np.percentile(pts[:, ax], [TRIM * 100, 100 - TRIM * 100])
            pts = pts[(pts[:, ax] >= lo) & (pts[:, ax] <= hi)]
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    return np.concatenate([(mn + mx) / 2, mx - mn])


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}
    base = {}
    if os.path.exists(BASELINE):
        for line in open(BASELINE, encoding='utf-8'):
            if line.strip():
                r = json.loads(line)
                base[r['idx']] = r['iou']

    import torch
    import cv2
    from transformers import Sam3Processor, Sam3Model
    print(f'[pool] loading SAM3, K={K_FRAMES} tau={TAU} trim={TRIM} ...', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        a = anno[idx]
        scene, oid, gt = a['scene_id'], int(a['object_id']), a['gt_bbox']
        try:
            cls = true_class(scene, oid)
        except Exception as e:
            print(f'[pool] idx={idx} 类别失败 {e}', flush=True)
            continue
        if not cls:
            continue

        info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
        frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
        if not frames:
            continue
        step = max(1, len(frames) // K_FRAMES)
        picked = frames[::step][:K_FRAMES]

        boxes, frame_ids, pts_samples = [], [], []
        for fi, f in enumerate(picked):
            try:
                img = Image.open(f).convert('RGB')
                _, results = segment_mask(proc, model, img, cls, THRESH)
                masks = results.get('masks') if isinstance(results, dict) else None
                if masks is None or len(masks) == 0:
                    continue
                fp = _frame_points(f, info, DATA, scene)
                if fp is None:
                    continue
                pts_w, ui, vi, ch, cw = fp
                cand = []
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
                    mn, mx = pts.min(axis=0), pts.max(axis=0)
                    box = np.concatenate([(mn + mx) / 2, mx - mn])
                    cand.append((box, pts))
                cand.sort(key=lambda x: -x[0][3:].prod())
                for box, pts in cand[:MAX_CAND_PER_FRAME]:
                    boxes.append(box)
                    frame_ids.append(fi)
                    if len(pts) > 2000:
                        sel = np.random.RandomState(0).choice(len(pts), 2000, replace=False)
                        pts = pts[sel]
                    pts_samples.append(pts)
            except Exception as e:
                print(f'[pool] idx={idx} 帧异常 {e}', flush=True)

        if not boxes:
            fout.write(json.dumps({'idx': idx, 'class': cls, 'n_cand': 0,
                                   'v1': 0.0, 'v2': 0.0, 'base': base.get(idx)},
                                  ensure_ascii=False) + '\n')
            fout.flush()
            print(f'[pool] {n}/{len(idx_list)} idx={idx} 无候选', flush=True)
            continue

        boxes = np.array(boxes)
        frame_ids = np.array(frame_ids)
        I = pairwise_iou(boxes)
        uf = UF(len(boxes))
        ii, jj = np.where((I >= TAU) & (frame_ids[:, None] != frame_ids[None, :]))
        for x, y in zip(ii, jj):
            uf.union(int(x), int(y))
        groups = {}
        for i in range(len(boxes)):
            groups.setdefault(uf.find(i), []).append(i)

        best = None
        clusters_dbg = []
        for root, members in groups.items():
            sup = len({int(frame_ids[m]) for m in members})
            sub = I[np.ix_(members, members)]
            coh = float(sub[np.triu_indices(len(members), 1)].mean()) if len(members) > 1 else 0.0
            sc = sup * (0.5 + coh)
            # 诊断：每个簇的真实 IoU（仅供分析，不参与选择）
            try:
                ciou = iou3(gt, fuse_points([pts_samples[m] for m in members]))
            except Exception:
                ciou = 0.0
            clusters_dbg.append({'sup': sup, 'coh': round(coh, 3), 'score': round(sc, 3),
                                 'iou': round(float(ciou), 4), 'n': len(members)})
            if sup < MIN_SUPPORT:
                continue
            if best is None or sc > best[0]:
                best = (sc, sup, coh, members)

        if best is None:
            v1 = v2 = 0.0
            sup = coh = 0
            members = []
        else:
            _, sup, coh, members = best
            v1 = iou3(gt, fuse_median(boxes[members]))
            v2 = iou3(gt, fuse_points([pts_samples[m] for m in members]))

        rec = {'idx': idx, 'class': cls, 'n_cand': int(len(boxes)),
               'n_clusters': len(groups), 'best_support': sup, 'best_cohesion': round(coh, 3),
               'v1': round(float(v1), 4), 'v2': round(float(v2), 4),
               'base': base.get(idx),
               'clusters': sorted(clusters_dbg, key=lambda c: -c['score'])[:8]}
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fout.flush()
        print(f"[pool] {n}/{len(idx_list)} idx={idx} 候选{len(boxes)} 簇{len(groups)} "
              f"sup={sup} V1={v1:.3f} V2={v2:.3f} base={rec['base']}", flush=True)

    fout.close()
    print('[pool] DONE', flush=True)


if __name__ == '__main__':
    main()
