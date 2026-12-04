# -*- coding: utf-8 -*-
"""NR3D 250 双口径官方评测脚本（严格零调参，沿用 ScanRefer 锁定阈值）

输出两套顶会标准评测口径 + McNemar 精确双侧显著性检验：
  1. 3D IoU 口径（mIoU / acc@0.25 / acc@0.5，分 ALL / easy / hard / dep / indep / unique / multiple）
  2. ReferIt3D / NR3D 官方实例匹配口径（完全对齐 TAB-Agent/result_nr3d.py：
     场景内与 pred_bbox 3D IoU 最大的 GT 实例 ID，若全 0 则质心最近实例，报 overall / easy / hard / dep / indep）
"""
import argparse
import json
from math import comb
import os
import sys
import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
sys.path.insert(0, TAB)


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def iou_3d(g, p):
    if g is None or p is None:
        return 0.0
    g = np.asarray(g, dtype=float).reshape(-1)
    p = np.asarray(p, dtype=float).reshape(-1)
    if g.size != 6 or p.size != 6:
        return 0.0
    g0, g1 = g[:3] - g[3:] / 2.0, g[:3] + g[3:] / 2.0
    p0, p1 = p[:3] - p[3:] / 2.0, p[:3] + p[3:] / 2.0
    inter = np.maximum(0.0, np.minimum(g1, p1) - np.maximum(g0, p0))
    vi = float(inter.prod())
    den = float(g[3:].prod()) + float(p[3:].prod()) - vi
    return vi / den if den > 0 else 0.0


def match_nr3d_id(pred_bbox, scene_bboxes):
    """完全对齐 TAB-Agent/result_nr3d.py 的实例匹配规则。"""
    if pred_bbox is None or len(pred_bbox) != 6:
        return -1
    pred_bbox = np.asarray(pred_bbox, dtype=float)
    pred_id, max_iou = -1, 0.0
    for idx, bbox in enumerate(scene_bboxes):
        iou = iou_3d(pred_bbox, bbox)
        if iou > max_iou:
            max_iou = iou
            pred_id = idx
    if max_iou == 0.0:
        min_d = 1e9
        for idx, bbox in enumerate(scene_bboxes):
            d = float(np.linalg.norm(bbox[:3] - pred_bbox[:3]))
            if d < min_d:
                min_d = d
                pred_id = idx
    return pred_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nr3d_gt', default='/root/nr3d_250_with_gt.json')
    ap.add_argument('--base_jsonl', default='/root/autodl-tmp/nr3d_results/base/results.jsonl')
    ap.add_argument('--e2e_jsonl', default='/root/autodl-tmp/nr3d_results/results_nr3d_e2e_v21.jsonl')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--skip_official_match', action='store_true')
    args = ap.parse_args()

    gt_list = {int(x['idx']): x for x in json.load(open(args.nr3d_gt, encoding='utf-8'))}
    base = {int(r['idx']): r for r in (json.loads(l) for l in open(args.base_jsonl, encoding='utf-8') if l.strip())}
    e2e = {int(r['idx']): r for r in (json.loads(l) for l in open(args.e2e_jsonl, encoding='utf-8') if l.strip())}
    idxs = sorted(set(gt_list) & set(base) & set(e2e))
    print(f"=== NR3D 250 Paired Evaluation (n={len(idxs)}) ===")

    scene_bboxes_map = {}
    if not args.skip_official_match and os.path.isdir(args.scene_dir):
        from datasets.nr3d import load_bboxes, read_axis_alignment
        for i in idxs:
            sc = gt_list[i]['scene_id']
            if sc not in scene_bboxes_map:
                sc_p = os.path.join(args.scene_dir, sc)
                axis = read_axis_alignment(os.path.join(sc_p, f'{sc}.txt'))
                _, bboxes = load_bboxes(
                    os.path.join(sc_p, f'{sc}_vh_clean_2.ply'),
                    os.path.join(sc_p, f'{sc}_vh_clean_2.0.010000.segs.json'),
                    os.path.join(sc_p, f'{sc}.aggregation.json'),
                    axis,
                )
                scene_bboxes_map[sc] = bboxes

    def geo_dual(pb, pe):
        if pb and pe:
            ov = iou_3d(pb, pe)
            if ov >= 0.50:
                return pe
            if ov >= 0.30:
                return ((np.asarray(pb) + np.asarray(pe)) / 2.0).tolist()
        return pb if pb else pe

    def geo_single(pb, pe):
        if pb and pe and iou_3d(pb, pe) >= 0.35:
            return pe
        return pb if pb else pe

    configs = [
        ('1. TAB-Agent Baseline (NR3D)', lambda pb, pe: pb),
        ('2. Pure E2E v2.1 (NR3D)', lambda pb, pe: pe),
        ('3. + View-Consensus Geo-Refine Dual (0.30/0.50, zero-tuning)', geo_dual),
        ('4. + View-Consensus Geo-Refine Single (0.35, zero-tuning)', geo_single),
    ]

    base_iou50 = {}
    base_match = {}
    for cfg_idx, (name, fn) in enumerate(configs):
        ious = []
        hits50 = {}
        hits_match = {}
        buckets = {'easy': [], 'hard': [], 'dep': [], 'indep': [], 'unique': [], 'multiple': []}
        match_buckets = {'easy': [], 'hard': [], 'dep': [], 'indep': []}

        for i in idxs:
            pb = base[i].get('pred_bbox')
            pe = e2e[i].get('pred_bbox')
            pb = pb if (pb and len(pb) == 6) else None
            pe = pe if (pe and len(pe) == 6) else None
            pred = fn(pb, pe)
            v = iou_3d(gt_list[i]['gt_bbox'], pred)
            ious.append(v)
            h50 = v >= 0.5
            hits50[i] = h50
            buckets[gt_list[i]['easy_or_hard']].append(h50)
            buckets[gt_list[i]['dep_or_indep']].append(h50)
            buckets[gt_list[i]['type']].append(h50)

            if scene_bboxes_map:
                sc = gt_list[i]['scene_id']
                pid = match_nr3d_id(pred, scene_bboxes_map[sc])
                hm = (pid == int(gt_list[i]['object_id']))
                hits_match[i] = hm
                match_buckets[gt_list[i]['easy_or_hard']].append(hm)
                match_buckets[gt_list[i]['dep_or_indep']].append(hm)

        if cfg_idx == 0:
            base_iou50 = dict(hits50)
            base_match = dict(hits_match)

        g50 = sum(hits50[i] and not base_iou50[i] for i in idxs)
        l50 = sum(base_iou50[i] and not hits50[i] for i in idxs)
        p50 = mcnemar_p(g50, l50)
        n = len(idxs)
        print(f"\n[{name}]")
        print(
            f"  3D IoU  : mIoU={np.mean(ious):.4f} | @0.25={sum(x>=0.25 for x in ious)/n*100:5.1f}% "
            f"| @0.5={sum(hits50.values())/n*100:5.1f}% ({sum(hits50.values())}/{n}) "
            f"| vs Base +{g50}/-{l50} (McNemar p={p50:.4f})"
        )
        print(
            f"    @0.5 sub: easy={np.mean(buckets['easy'])*100:5.1f}% hard={np.mean(buckets['hard'])*100:5.1f}% "
            f"dep={np.mean(buckets['dep'])*100:5.1f}% indep={np.mean(buckets['indep'])*100:5.1f}%"
        )
        if scene_bboxes_map:
            gm = sum(hits_match[i] and not base_match[i] for i in idxs)
            lm = sum(base_match[i] and not hits_match[i] for i in idxs)
            pm = mcnemar_p(gm, lm)
            print(
                f"  Official: overall={sum(hits_match.values())/n*100:5.1f}% ({sum(hits_match.values())}/{n}) "
                f"| easy={np.mean(match_buckets['easy'])*100:5.1f}% hard={np.mean(match_buckets['hard'])*100:5.1f}% "
                f"dep={np.mean(match_buckets['dep'])*100:5.1f}% indep={np.mean(match_buckets['indep'])*100:5.1f}% "
                f"| vs Base +{gm}/-{lm} (McNemar p={pm:.4f})"
            )


if __name__ == '__main__':
    main()
