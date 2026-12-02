# -*- coding: utf-8 -*-
"""分析 AutoDL 止血实验产物，输出可直接写入论文的统计检验结果：
1. 修正版 B2（全量 54 条）：真实命中率 vs 精确随机基线 mean(1/n_cand)，附精确置换/二项 p 值
2. 成功对照组（50 条 multiple）vs 失败组（54 条 multiple）：好帧比例、24 帧神谕、掩码数对比
3. 修正坐标系后的 hybrid_track：视频追踪 + 图像掩码上界对比
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def analyze_b2(path):
    rows = load_jsonl(path)
    if not rows:
        print(f"[B2] 未找到文件: {path}")
        return
    valid = [r for r in rows if not r.get("skip")]
    skips = [r for r in rows if r.get("skip")]
    n_tot = len(rows)
    n_val = len(valid)
    hits = sum(1 for r in valid if r.get("ok"))
    probs = [1.0 / max(1, int(r["n_cand"])) for r in valid]
    rand_mean = float(np.mean(probs)) if probs else 0.0
    exp_hits = float(np.sum(probs))

    # Poisson-binomial exact p-value via DP: P(X >= hits) under independent Bernoulli(p_i)
    dp = [1.0]
    for p in probs:
        ndp = [0.0] * (len(dp) + 1)
        for k, v in enumerate(dp):
            ndp[k] += v * (1.0 - p)
            ndp[k + 1] += v * p
        dp = ndp
    p_val = sum(dp[hits:]) if hits < len(dp) else 0.0

    # 分层统计：仅看 n_cand >= 3（排除二选一干扰）
    hard = [r for r in valid if int(r["n_cand"]) >= 3]
    hard_hits = sum(1 for r in hard if r.get("ok"))
    hard_rand = float(np.mean([1.0 / int(r["n_cand"]) for r in hard])) if hard else 0.0

    print("=== 1. 修正版 B2（GT 实例 + 整帧标注） ===")
    print(f"总记录: {n_tot} | 有效: {n_val} | 跳过: {len(skips)}")
    print(f"有效口径命中: {hits}/{n_val} = {hits/n_val*100:.1f}%  (全量口径: {hits}/{n_tot} = {hits/n_tot*100:.1f}%)")
    print(f"精确随机基线 mean(1/n_cand): {rand_mean*100:.1f}% (期望命中 {exp_hits:.2f}/{n_val})")
    print(f"泊松二项精确单侧检验 p-value: {p_val:.6f}  ({'显著 p<0.05' if p_val < 0.05 else '不显著'})")
    if hard:
        print(f"排除二选一 (n_cand>=3): {hard_hits}/{len(hard)} = {hard_hits/len(hard)*100:.1f}% vs 随机 {hard_rand*100:.1f}%")
    print()


def summarize_frames(rows, label):
    if not rows:
        print(f"[FrameStats:{label}] 无数据")
        return None
    by_q = defaultdict(list)
    for r in rows:
        by_q[int(r["idx"])].append(r)
    n_f = len(rows)
    good_f = sum(1 for r in rows if r["best_iou"] >= 0.5)
    oracles = [max(x["best_iou"] for x in xs) for xs in by_q.values()]
    acc25 = sum(1 for x in oracles if x >= 0.25) / len(oracles)
    acc50 = sum(1 for x in oracles if x >= 0.5) / len(oracles)
    mean_nmask = float(np.mean([r["n_mask"] for r in rows]))
    print(f"[{label}] 查询数={len(by_q)} | 帧数={n_f} | 好帧(>=0.5)={good_f}/{n_f} ({good_f/n_f*100:.2f}%) | "
          f"24帧神谕 IoU={np.mean(oracles):.4f} acc@0.25={acc25*100:.1f}% acc@0.5={acc50*100:.1f}% | 平均掩码数={mean_nmask:.2f}")
    return oracles


def analyze_hybrid(path):
    rows = load_jsonl(path)
    if not rows:
        print(f"[Hybrid] 未找到文件: {path}")
        return
    best_track = [float(r.get("best_track_iou", r.get("best_iou", 0.0))) for r in rows]
    img_upper = [float(r.get("img_upper_iou", r.get("upper_iou", 0.0))) for r in rows]
    print("=== 3. 修正坐标系后 Hybrid 视频追踪 ===")
    print(f"样本数={len(rows)} | 最佳 Track 平均 IoU={np.mean(best_track):.4f} "
          f"(>=0.5: {sum(x>=0.5 for x in best_track)}/{len(rows)}) | "
          f"同窗图像上界平均 IoU={np.mean(img_upper):.4f} "
          f"(>=0.5: {sum(x>=0.5 for x in img_upper)}/{len(rows)})")
    print()


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/root"
    analyze_b2(os.path.join(root, "rb", "results_full_v2_54.jsonl"))
    print("=== 2. 失败组 vs 成功对照组（24 帧统计） ===")
    summarize_frames(load_jsonl(os.path.join(root, "fe", "frames.jsonl")), "失败组(54条)")
    summarize_frames(load_jsonl(os.path.join(root, "fe", "frames_success50.jsonl")), "成功对照组(50条)")
    print()
    analyze_hybrid(os.path.join(root, "hy_v2", "hybrid.jsonl"))


if __name__ == "__main__":
    main()
