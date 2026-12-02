# -*- coding: utf-8 -*-
"""B3（第一人称 + BEV）vs B2-v2（单第一人称）严格配对统计检验：
1. 泊松二项精确单侧检验（对比精确随机基线 mean(1/n_cand)）
2. McNemar 精确配对检验（对比 B2-v2：多少条被 BEV 救回 vs 弄坏）
3. 排除二选一（n_cand >= 3）分层统计
"""
import json
import math
import os
import sys

import numpy as np


def load_jsonl(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows[int(r["idx"])] = r
    return rows


def poisson_binomial_p(probs, hits):
    dp = [1.0]
    for p in probs:
        ndp = [0.0] * (len(dp) + 1)
        for k, v in enumerate(dp):
            ndp[k] += v * (1.0 - p)
            ndp[k + 1] += v * p
        dp = ndp
    return sum(dp[hits:]) if hits < len(dp) else 0.0


def mcnemar_exact_two_sided(b, c):
    # b = B2错 & B3对 (救回), c = B2对 & B3错 (弄坏)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, p)


def main():
    b2_path = sys.argv[1] if len(sys.argv) > 1 else "/root/rb/results_full_v2_54.jsonl"
    b3_path = sys.argv[2] if len(sys.argv) > 2 else "/root/rb/results_b3_bev_54.jsonl"

    b2 = load_jsonl(b2_path)
    b3 = load_jsonl(b3_path)

    valid3 = [r for r in b3.values() if not r.get("skip")]
    hits3 = sum(1 for r in valid3 if r.get("ok"))
    probs3 = [1.0 / max(1, int(r["n_cand"])) for r in valid3]
    p_rand3 = poisson_binomial_p(probs3, hits3)

    hard3 = [r for r in valid3 if int(r["n_cand"]) >= 3]
    hard_hits3 = sum(1 for r in hard3 if r.get("ok"))
    hard_probs3 = [1.0 / int(r["n_cand"]) for r in hard3]
    hard_p3 = poisson_binomial_p(hard_probs3, hard_hits3)

    print("=== B3（第一人称 + BEV 俯视双图）整体结果 ===")
    print(f"有效条数: {len(valid3)}/{len(b3)} | 命中: {hits3}/{len(valid3)} = {hits3/len(valid3)*100:.1f}%")
    print(f"精确随机基线 mean(1/n_cand): {np.mean(probs3)*100:.1f}% (期望 {np.sum(probs3):.2f}/{len(valid3)})")
    print(f"泊松二项精确单侧 p-value: {p_rand3:.6f} ({'显著 p<0.05' if p_rand3 < 0.05 else '不显著'})")
    if hard3:
        print(f"排除二选一 (n_cand>=3): {hard_hits3}/{len(hard3)} = {hard_hits3/len(hard3)*100:.1f}% "
              f"vs 随机 {np.mean(hard_probs3)*100:.1f}% (p={hard_p3:.6f})")
    print()

    # 严格配对对比 B2-v2 vs B3
    paired = [i for i in sorted(b3) if i in b2 and not b2[i].get("skip") and not b3[i].get("skip")]
    b2_ok = sum(1 for i in paired if b2[i].get("ok"))
    b3_ok = sum(1 for i in paired if b3[i].get("ok"))
    rescued = [i for i in paired if (not b2[i].get("ok")) and b3[i].get("ok")]
    broken = [i for i in paired if b2[i].get("ok") and (not b3[i].get("ok"))]
    p_mc = mcnemar_exact_two_sided(len(rescued), len(broken))

    print("=== B3 vs B2-v2 严格配对检验 ===")
    print(f"配对条数: {len(paired)}")
    print(f"B2-v2（单第一人称）: {b2_ok}/{len(paired)} = {b2_ok/len(paired)*100:.1f}%")
    print(f"B3（第一人称 + BEV）: {b3_ok}/{len(paired)} = {b3_ok/len(paired)*100:.1f}% (净增 {(b3_ok-b2_ok)/len(paired)*100:+.1f}pt)")
    print(f"BEV 救回: {len(rescued)} 条 {rescued}")
    print(f"BEV 弄坏: {len(broken)} 条 {broken}")
    print(f"McNemar 精确双侧检验 p-value: {p_mc:.6f} ({'显著 p<0.05' if p_mc < 0.05 else '不显著'})")


if __name__ == "__main__":
    main()
