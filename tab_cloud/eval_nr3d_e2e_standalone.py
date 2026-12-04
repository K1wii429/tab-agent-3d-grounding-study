# -*- coding: utf-8 -*-
"""独立评估 NR3D 210 条 E2E v2.1 的 3D IoU 与 ReferIt3D 官方实例匹配口径指标。"""
import argparse
import json
import os
import sys
import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
sys.path.insert(0, TAB)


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
    ap.add_argument('--e2e_jsonl', default='/root/autodl-tmp/nr3d_results/results_nr3d_e2e_v21.jsonl')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    args = ap.parse_args()

    from datasets.nr3d import load_bboxes, read_axis_alignment

    gt_map = {int(x['idx']): x for x in json.load(open(args.nr3d_gt, encoding='utf-8'))}
    e2e_map = {int(r['idx']): r for r in (json.loads(l) for l in open(args.e2e_jsonl, encoding='utf-8') if l.strip())}
    idxs = sorted(set(gt_map) & set(e2e_map))

    scene_bboxes_map = {}
    for i in idxs:
        sc = gt_map[i]['scene_id']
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

    n = len(idxs)
    p_ious = [float(e2e_map[i]['pred_iou']) for i in idxs]
    o_ious = [float(e2e_map[i]['oracle_iou']) for i in idxs]
    be_n = sum(x >= 0.5 for x in o_ious)
    be_hit = sum(e2e_map[i]['pred_iou'] >= 0.5 for i in idxs if e2e_map[i]['oracle_iou'] >= 0.5)

    match_hits = {'all': [], 'easy': [], 'hard': [], 'dep': [], 'indep': []}
    iou25_hits = {'all': [], 'easy': [], 'hard': [], 'dep': [], 'indep': []}
    iou50_hits = {'all': [], 'easy': [], 'hard': [], 'dep': [], 'indep': []}

    for i in idxs:
        g = gt_map[i]
        r = e2e_map[i]
        pb = r.get('pred_bbox')
        pb = pb if (pb and len(pb) == 6) else None
        pid = match_nr3d_id(pb, scene_bboxes_map[g['scene_id']])
        hm = int(pid == int(g['object_id']))
        h25 = int(float(r['pred_iou']) >= 0.25)
        h50 = int(float(r['pred_iou']) >= 0.50)
        for key in ('all', g['easy_or_hard'], g['dep_or_indep']):
            if key in match_hits:
                match_hits[key].append(hm)
                iou25_hits[key].append(h25)
                iou50_hits[key].append(h50)

    print(f"=== NR3D E2E v2.1 Standalone Official Evaluation (n={n}) ===")
    print(f"3D IoU Pred  : mIoU={np.mean(p_ious):.4f} | @0.25={sum(iou25_hits['all'])}/{n} ({np.mean(iou25_hits['all'])*100:.1f}%) | @0.5={sum(iou50_hits['all'])}/{n} ({np.mean(iou50_hits['all'])*100:.1f}%)")
    print(f"3D IoU Oracle: mIoU={np.mean(o_ious):.4f} | @0.25={sum(x>=0.25 for x in o_ious)}/{n} ({sum(x>=0.25 for x in o_ious)/n*100:.1f}%) | @0.5={be_n}/{n} ({be_n/n*100:.1f}%) | BE|O>=0.5={be_hit}/{be_n} ({be_hit/max(be_n,1)*100:.1f}%)")
    print("ReferIt3D Official Instance Match Acc:")
    for k in ('all', 'easy', 'hard', 'dep', 'indep'):
        arr = match_hits[k]
        print(f"  {k:6s} (n={len(arr):3d}): OfficialMatch={sum(arr):3d}/{len(arr):3d} ({np.mean(arr)*100:5.1f}%) | IoU@0.25={np.mean(iou25_hits[k])*100:5.1f}% | IoU@0.5={np.mean(iou50_hits[k])*100:5.1f}%")


if __name__ == '__main__':
    main()
