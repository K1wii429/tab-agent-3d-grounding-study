# -*- coding: utf-8 -*-
"""组件 ①：多帧掩码 → 实例（点级/体素投票整合），并测它是否保住 27.8% 的天花板

背景（实验 D 的结论）：
    单帧 SAM3 掩码的天花板只有 5.9%（acc@0.5）
    跨 24 帧、取最佳掩码的天花板是 27.8%
    => 只要能把"同一物体的多帧掩码"合并成实例，天花板就能从 5.9% 抬到 27.8%

本脚本只测天花板，不调 VLM：
  1. 收 24 帧的全部同类掩码（全量点用于出框，抽样点用于体素）
  2. 体素重叠聚类（对 τ = 0.15/0.25/0.35 各做一次并查集）
  3. 每个簇用三种融合规则出框：并集点 / 中位数框 / 簇内 SAM 最高的成员的框
  4. 统计每种组合下"最佳簇 IoU >= 0.5"的条数
判据：任一组合能保住 ~15 条（27.8%），说明整合不损失天花板。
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
OUT = os.environ.get('MG_OUT', '/root/mg/results.jsonl')

K_FRAMES = int(os.environ.get('MG_K', '24'))
THRESH = float(os.environ.get('MG_THRESH', '0.5'))
VOXEL = float(os.environ.get('MG_VOXEL', '0.05'))
TAUS = [0.15, 0.25, 0.35]
MAX_PTS = 4000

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


def raw_box(pts):
    if len(pts) == 0:
        return np.zeros(6)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    return np.concatenate([(mn + mx) / 2, mx - mn])


def true_class(scene, oid):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[oid] if 0 <= oid < len(labels) else None


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def f(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def u(self, a, b):
        ra, rb = self.f(a), self.f(b)
        if ra != rb:
            self.p[rb] = ra


def cluster(ov, tau):
    n = ov.shape[0]
    uf = UF(n)
    ii, jj = np.where(ov >= tau)
    for a, b in zip(ii, jj):
        if a < b:
            uf.u(int(a), int(b))
    g = {}
    for i in range(n):
        g.setdefault(uf.f(i), []).append(i)
    return list(g.values())


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    import torch
    from transformers import Sam3Processor, Sam3Model
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()
    print(f'[mg] K={K_FRAMES} voxel={VOXEL} taus={TAUS}', flush=True)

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

            masks = []
            for f in picked:
                try:
                    img = Image.open(f).convert('RGB')
                    _, results = segment_mask(proc, model, img, cls, THRESH)
                    mk = results.get('masks') if isinstance(results, dict) else None
                    if mk is None or len(mk) == 0:
                        continue
                    sc = results.get('scores')
                    fp = _frame_points(f, info, DATA, scene)
                    if fp is None:
                        continue
                    pts_w, ui, vi, ch, cw = fp
                    for sid in range(len(mk)):
                        m = _mask_to_np(mk[sid])
                        if m is None or m.sum() < 50:
                            continue
                        if m.shape[0] != ch or m.shape[1] != cw:
                            m = cv2.resize(m.astype(np.uint8), (cw, ch),
                                           interpolation=cv2.INTER_NEAREST) > 0
                        sel = m[vi, ui]
                        if sel.sum() < 10:
                            continue
                        pts = pts_w[sel]
                        pv = pts if len(pts) <= MAX_PTS else pts[
                            np.random.RandomState(0).choice(len(pts), MAX_PTS, replace=False)]
                        vox = set(map(tuple, np.floor(pv / VOXEL).astype(np.int64)))
                        try:
                            sam = float(sc[sid]) if sc is not None and len(sc) > sid else 0.5
                        except Exception:
                            sam = 0.5
                        masks.append({'pts': pts, 'vox': vox, 'sam': sam, 'f': f})
                except Exception:
                    continue
            if not masks:
                fout.write(json.dumps({'idx': idx, 'n': 0}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            n_m = len(masks)
            ov = np.zeros((n_m, n_m), dtype=np.float32)
            for i in range(n_m):
                for j in range(i + 1, n_m):
                    if masks[i]['f'] == masks[j]['f']:
                        ov[i, j] = ov[j, i] = 0.0
                        continue
                    inter = len(masks[i]['vox'] & masks[j]['vox'])
                    v = inter / max(len(masks[i]['vox']), len(masks[j]['vox']), 1)
                    ov[i, j] = ov[j, i] = v

            single_best = max(iou3(gt, raw_box(m['pts'])) for m in masks)
            rec = {'idx': idx, 'cls': cls, 'n_mask': n_m,
                   'single_best': round(float(single_best), 4), 'results': {}}

            for tau in TAUS:
                groups = cluster(ov, tau)
                best = {'union': 0.0, 'median': 0.0, 'topsam': 0.0}
                for g in groups:
                    boxes = [raw_box(masks[i]['pts']) for i in g]
                    u = raw_box(np.concatenate([masks[i]['pts'] for i in g], axis=0))
                    med = np.median(np.array(boxes), axis=0)
                    top = boxes[int(np.argmax([masks[i]['sam'] for i in g]))]
                    best['union'] = max(best['union'], iou3(gt, u))
                    best['median'] = max(best['median'], iou3(gt, med))
                    best['topsam'] = max(best['topsam'], iou3(gt, top))
                rec['results'][str(tau)] = {
                    'n_clusters': len(groups),
                    'union': round(float(best['union']), 4),
                    'median': round(float(best['median']), 4),
                    'topsam': round(float(best['topsam']), 4),
                }
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            t25 = rec['results']['0.25']
            print(f"[mg] {n}/{len(idx_list)} idx={idx} 掩码={n_m} 单帧最佳={single_best:.3f} | "
                  f"τ0.25: 簇={t25['n_clusters']} union={t25['union']:.3f} "
                  f"median={t25['median']:.3f} topsam={t25['topsam']:.3f}", flush=True)
        except Exception as e:
            import traceback
            print(f'[mg] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[mg] DONE', flush=True)


if __name__ == '__main__':
    main()
