# -*- coding: utf-8 -*-
"""精确统计 NR3D 100 条跨库受控 B2-v2 vs B6a 消融结果：
- 严格取两侧均无 skip 的交集 idx
- 分层统计：Overall / dep / indep / hard / easy / n_cand>=3
- 输出精确随机基线 mean(1/n_cand)、Poisson-binomial DP 检验 p 值与精确双侧 McNemar 检验 p 值
"""
import json
from math import comb
import os
import sys
import numpy as np


def pois_bin_pval(probs, k_obs):
    """精确计算 P(X >= k_obs)，其中 X = sum Bernoulli(p_i)。"""
    n = len(probs)
    if n == 0:
        return 1.0
    dp = np.zeros(n + 1, dtype=np.float64)
    dp[0] = 1.0
    for p in probs:
        ndp = np.zeros(n + 1, dtype=np.float64)
        ndp[:-1] += dp[:-1] * (1.0 - p)
        ndp[1:] += dp[:-1] * p
        dp = ndp
    return float(dp[k_obs:].sum())


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def load_valid(path):
    all_rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    valid = {int(r['idx']): r for r in all_rows if 'skip' not in r}
    skips = [r for r in all_rows if 'skip' in r]
    return valid, skips, len(all_rows)


def report_subset(name, idxs, b2, b6):
    n = len(idxs)
    if n == 0:
        print(f"{name:14s}: n=0")
        return
    rprobs = [float(b2[i]['random_p']) for i in idxs]
    rand_acc = float(np.mean(rprobs))
    k2 = sum(bool(b2[i]['ok']) for i in idxs)
    k6 = sum(bool(b6[i]['ok']) for i in idxs)
    p2 = pois_bin_pval(rprobs, k2)
    p6 = pois_bin_pval(rprobs, k6)
    gain = sum(bool(b6[i]['ok']) and not bool(b2[i]['ok']) for i in idxs)
    loss = sum(bool(b2[i]['ok']) and not bool(b6[i]['ok']) for i in idxs)
    pmc = mcnemar_p(gain, loss)
    diff = (k6 - k2) / n * 100.0
    print(
        f"{name:14s} (n={n:2d}) | Rand={rand_acc*100:4.1f}% | "
        f"B2={k2:2d}/{n:2d} ({k2/n*100:5.1f}%, p={p2:.4f}) | "
        f"B6a={k6:2d}/{n:2d} ({k6/n*100:5.1f}%, p={p6:.6f}) | "
        f"Δ={diff:+5.1f}pt | +{gain}/-{loss} McNemar p={pmc:.5f}"
    )


def main():
    p_b2 = sys.argv[1] if len(sys.argv) > 1 else r'tab_cloud\nr3d_results\nr3d_b2_fp.jsonl'
    p_b6 = sys.argv[2] if len(sys.argv) > 2 else r'tab_cloud\nr3d_results\nr3d_b6a_full.jsonl'
    b2, sk2, tot2 = load_valid(p_b2)
    b6, sk6, tot6 = load_valid(p_b6)
    idxs = sorted(set(b2) & set(b6))
    print(f"Loaded B2: total={tot2}, valid={len(b2)}, skips={len(sk2)} | B6a: total={tot6}, valid={len(b6)}, skips={len(sk6)}")
    print(f"Strictly Paired Valid Intersection: n={len(idxs)}")
    report_subset("Overall", idxs, b2, b6)
    report_subset("View-Dep", [i for i in idxs if b2[i].get('dep_or_indep') == 'dep'], b2, b6)
    report_subset("View-Indep", [i for i in idxs if b2[i].get('dep_or_indep') == 'indep'], b2, b6)
    report_subset("Hard", [i for i in idxs if b2[i].get('easy_or_hard') == 'hard'], b2, b6)
    report_subset("Easy", [i for i in idxs if b2[i].get('easy_or_hard') == 'easy'], b2, b6)
    report_subset("n_cand >= 3", [i for i in idxs if int(b2[i]['n_cand']) >= 3], b2, b6)


if __name__ == '__main__':
    main()
