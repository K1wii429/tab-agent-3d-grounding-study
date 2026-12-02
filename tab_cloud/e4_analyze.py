# -*- coding: utf-8 -*-
"""E4：失败可预测性——用「决策时可得」的特征预测 IoU=0

特征（全部在出框前就能拿到，不含 GT）：
  n_cand      : 候选掩码数
  best_sam    : 最高的 SAM3 置信度
  rank_best   : 最佳（真实 IoU 最高）候选在 SAM 榜里的排名——注意：部署时拿不到
                => 正式特征里**剔除**，只在诊断里报告
  top10_hit   : 是否有候选进 SAM 前 10（弱代理，部署时也用不到 GT）
  n_frames    : 有候选的帧数

由于 rank_best 与 top10_hit 依赖 GT，真正可部署的特征只有 n_cand / best_sam / n_frames。
这里两种都报，用来区分「理论上界」与「可部署版」。
"""
import json
import os
import statistics

import numpy as np

ZERO = r"D:\tab_cloud\e1_results\results.jsonl"     # 54 条零分（解析类别）
HIT = r"D:\tab_cloud\e4_results\hits.jsonl"          # 104 条命中（数据集标签）


def load(p):
    out = {}
    for line in open(p, encoding='utf-8'):
        if line.strip():
            r = json.loads(line)
            out[r['idx']] = r
    return out


def auroc(scores, labels):
    """labels: 1=失败(IoU=0), 0=成功"""
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    # 秩和法（含并列取平均秩）
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # 处理并列
    vals, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(vals))
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    r_pos = ranks[y == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    z = load(ZERO)
    h = load(HIT)
    print(f"零分 {len(z)} 条，命中 {len(h)} 条")

    rows = []
    for i, r in z.items():
        rows.append({'idx': i, 'fail': 1, 'n_cand': r['par_n'], 'best_sam': r['par_sam'],
                     'rank_best': r['par_rank'], 'best_iou': r['par_best_iou']})
    for i, r in h.items():
        rows.append({'idx': i, 'fail': 0, 'n_cand': r['par_n'], 'best_sam': r['par_sam'],
                     'rank_best': r['par_rank'], 'best_iou': r['par_best_iou']})

    y = [r['fail'] for r in rows]

    print("\n=== 可部署特征（不含 GT 信息）的 AUC ===")
    print('| 特征 | 方向 | AUC | 失败组均值 | 成功组均值 |')
    print('|---|---|---|---|---|')
    feats = [('n_cand', '候选越少越易失败', -1), ('best_sam', 'SAM 分数越低越易失败', -1)]
    for name, desc, sign in feats:
        s = [sign * r[name] for r in rows]
        a = auroc(s, y)
        fz = statistics.mean([r[name] for r in rows if r['fail'] == 1])
        ok = statistics.mean([r[name] for r in rows if r['fail'] == 0])
        print(f'| {name} | {desc} | **{a:.3f}** | {fz:.2f} | {ok:.2f} |')

    # 组合特征（逻辑回归不可用则用简单加权）
    s = [-(r['n_cand'] / 100.0) - 2.0 * r['best_sam'] for r in rows]
    print(f'| n_cand + best_sam 线性组合 | — | **{auroc(s, y):.3f}** | — | — |')

    print("\n=== 含 GT 的诊断特征（不可部署，仅作上界）===")
    s = [r['rank_best'] if r['rank_best'] >= 0 else 999 for r in rows]
    print(f'- 最佳候选的 SAM 排名（越大越易失败）：AUC = {auroc(s, y):.3f}')
    s2 = [1 if (0 <= r['rank_best'] < 10) else 0 for r in rows]
    print(f'- 最佳候选是否进前 10：AUC = {auroc([-x for x in s2], y):.3f}（负数表示"进前10"更像成功）')

    print("\n=== 分位阈值示例（可部署版）===")
    scores = [-(r['n_cand'] / 100.0) - 2.0 * r['best_sam'] for r in rows]
    order = np.argsort(scores)[::-1]
    n = len(order)
    for frac in (0.1, 0.2, 0.3):
        k = int(n * frac)
        sel = [rows[j]['fail'] for j in order[:k]]
        print(f'- 取分数最高 {frac*100:.0f}%（{k} 条）触发"扩搜"：其中失败样本占比 {100*sum(sel)/k:.1f}%'
              f'（基线失败率 {100*sum(y)/n:.1f}%）')

    print("\n注：负例=IoU=0 的 multiple 样本(54)，正例=命中的 multiple 样本(104)；"
          "零分用 query_parse 类别，命中用数据集标签，两侧提示词不同，可能低估 AUC。")


if __name__ == '__main__':
    main()
