# -*- coding: utf-8 -*-
"""本地零成本主会防御分析：
1. 几何精修双阈值 (tl, th) 敏感性网格（验证平坦鲁棒区、非过拟合）；
2. 单阈值纯多视角替换敏感性（最简零超参版本）；
3. 116 条分歧仲裁的胜负特征与零 GT 门控潜力分析。
"""
import json
from math import comb
import numpy as np


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def iou3d(g, p):
    if g is None or p is None:
        return 0.0
    g, p = np.asarray(g, float).reshape(-1), np.asarray(p, float).reshape(-1)
    if g.size != 6 or p.size != 6:
        return 0.0
    g0, g1 = g[:3] - g[3:] / 2.0, g[:3] + g[3:] / 2.0
    p0, p1 = p[:3] - p[3:] / 2.0, p[:3] + p[3:] / 2.0
    inter = np.maximum(0.0, np.minimum(g1, p1) - np.maximum(g0, p0))
    vi = float(inter.prod())
    den = float(g[3:].prod()) + float(p[3:].prod()) - vi
    return vi / den if den > 0 else 0.0


def main():
    base = {int(r['idx']): r for r in (json.loads(l) for l in open(r'tab_cloud\results_full250\results.jsonl', encoding='utf-8') if l.strip())}
    e2e = {int(r['idx']): r for r in (json.loads(l) for l in open(r'tab_cloud\e2e_results\results_e2e_full250_v21.jsonl', encoding='utf-8') if l.strip())}
    arb = {int(r['idx']): r for r in (json.loads(l) for l in open(r'tab_cloud\e2e_results\results_dual_arb250.jsonl', encoding='utf-8') if l.strip())}

    print("=== 1. Geo-Refine Threshold Sensitivity (tl=avg, th=e2e) ===")
    ths = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    print("tl\\th  | " + " | ".join(f" {th:.2f} " for th in ths))
    for tl in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
        cells = []
        for th in ths:
            if th < tl:
                cells.append("  --  ")
                continue
            hit = 0
            for i in range(250):
                pb = base[i].get('pred_bbox')
                pe = e2e[i].get('pred_bbox')
                pb = pb if (pb and len(pb) == 6) else None
                pe = pe if (pe and len(pe) == 6) else None
                if pb and pe:
                    ov = iou3d(pb, pe)
                    if ov >= th:
                        pred = pe
                    elif ov >= tl:
                        pred = ((np.asarray(pb) + np.asarray(pe)) / 2.0).tolist()
                    else:
                        pred = pb
                else:
                    pred = pb if pb else pe
                if iou3d(base[i]['gt_bbox'], pred) >= 0.5:
                    hit += 1
            cells.append(f"{hit/250*100:5.1f}%")
        print(f" {tl:.2f}  | " + " | ".join(cells))

    print("\n=== 2. Single-Threshold Pure Multi-View Swap (ov >= t -> E2E, else Base) ===")
    for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        hit = gain = loss = 0
        for i in range(250):
            pb = base[i].get('pred_bbox')
            pe = e2e[i].get('pred_bbox')
            pb = pb if (pb and len(pb) == 6) else None
            pe = pe if (pe and len(pe) == 6) else None
            pred = pe if (pb and pe and iou3d(pb, pe) >= t) else (pb if pb else pe)
            v = iou3d(base[i]['gt_bbox'], pred)
            if v >= 0.5:
                hit += 1
            if v >= 0.5 and base[i]['iou'] < 0.5:
                gain += 1
            if base[i]['iou'] >= 0.5 and v < 0.5:
                loss += 1
        print(f"t={t:.2f}: acc@0.5={hit/250*100:5.1f}% ({hit}/250) | +{gain}/-{loss} | McNemar p={mcnemar_p(gain, loss):.4f}")

    print("\n=== 3. Arb 116 Diagnostics (Wins vs Losses) ===")
    wins = [r for r in arb.values() if r['iou_arb'] >= 0.5 and r['iou_base'] < 0.5]
    losses = [r for r in arb.values() if r['iou_base'] >= 0.5 and r['iou_arb'] < 0.5]
    print(f"Wins ({len(wins)}):")
    for r in wins:
        print(f"  idx={r['idx']:3d} type={r['type']:8s} nc={r['n_clusters']:2d} ov={r['ov']:.3f} base={r['iou_base']:.3f} e2e={r['iou_e2e']:.3f} sec={base[r['idx']].get('seconds',0):.0f}")
    print(f"Losses ({len(losses)}):")
    for r in losses:
        print(f"  idx={r['idx']:3d} type={r['type']:8s} nc={r['n_clusters']:2d} ov={r['ov']:.3f} base={r['iou_base']:.3f} e2e={r['iou_e2e']:.3f} sec={base[r['idx']].get('seconds',0):.0f}")


if __name__ == '__main__':
    main()
