# -*- coding: utf-8 -*-
"""分析端到端评测结果（前端聚类神谕截断分析 + 后端选错归因）"""
import json
import sys
import numpy as np


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else r'tab_cloud\e2e_results\results_e2e_fail54.jsonl'
    rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    n = len(rows)
    p = [float(r.get('pred_iou', 0.0)) for r in rows]
    o = [float(r.get('oracle_iou', 0.0)) for r in rows]
    print(f"Total={n}")
    print(f"Pred  : mIoU={np.mean(p):.4f} | @0.25={sum(x>=0.25 for x in p)}/{n} ({sum(x>=0.25 for x in p)/n*100:.1f}%) | @0.5={sum(x>=0.5 for x in p)}/{n} ({sum(x>=0.5 for x in p)/n*100:.1f}%)")
    print(f"Oracle: mIoU={np.mean(o):.4f} | @0.25={sum(x>=0.25 for x in o)}/{n} ({sum(x>=0.25 for x in o)/n*100:.1f}%) | @0.5={sum(x>=0.5 for x in o)}/{n} ({sum(x>=0.5 for x in o)/n*100:.1f}%)")

    c_cap = [r for r in rows if r.get('n_clusters', 0) >= 8]
    c_mid = [r for r in rows if 0 < r.get('n_clusters', 0) < 8]
    c_zero = [r for r in rows if r.get('n_clusters', 0) == 0]
    print(f"\nCluster count breakdown:")
    print(f"  n_clusters>=8 (capped): {len(c_cap)} | oracle@0.5={sum(r['oracle_iou']>=0.5 for r in c_cap)}/{len(c_cap)} | oracle==0: {sum(r['oracle_iou']==0 for r in c_cap)}/{len(c_cap)}")
    print(f"  0<n_clusters<8        : {len(c_mid)} | oracle@0.5={sum(r['oracle_iou']>=0.5 for r in c_mid)}/{len(c_mid)} | oracle==0: {sum(r['oracle_iou']==0 for r in c_mid)}/{len(c_mid)}")
    print(f"  n_clusters==0         : {len(c_zero)}")

    or_ok = [r for r in rows if r['oracle_iou'] >= 0.5]
    be_hit = sum(r['pred_iou'] >= 0.5 for r in or_ok)
    print(f"\nBackend accuracy given Oracle>=0.5: {be_hit}/{len(or_ok)} ({be_hit/max(len(or_ok),1)*100:.1f}%)")
    print(f"pick==0 (parse fail) count: {sum(r.get('pick', 0) == 0 for r in rows)}")

    print("\n--- Backend Misses (Oracle>=0.5 but Pred<0.5) ---")
    for r in or_ok:
        if r['pred_iou'] < 0.5:
            why = str(r.get('why', '')).replace('\n', ' ')[:90]
            print(f"  idx={r['idx']:3d} cls={r['target_cls']:16s} anc={r.get('anchors')} n={r['n_clusters']} pick={r.get('pick')} o={r['oracle_iou']:.3f} p={r['pred_iou']:.3f} | {why}")

    print("\n--- Frontend Complete Misses (Oracle==0) ---")
    for r in rows:
        if r['oracle_iou'] == 0:
            print(f"  idx={r['idx']:3d} cls={r['target_cls']:18s} n={r['n_clusters']} err={r.get('error','')}")

    print("\n--- Frontend Partial (0 < Oracle < 0.5) ---")
    for r in rows:
        if 0 < r['oracle_iou'] < 0.5:
            print(f"  idx={r['idx']:3d} cls={r['target_cls']:18s} n={r['n_clusters']} o={r['oracle_iou']:.3f} p={r['pred_iou']:.3f}")


if __name__ == '__main__':
    main()
