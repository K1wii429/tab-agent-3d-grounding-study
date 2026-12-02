# -*- coding: utf-8 -*-
"""E4 v2：加入「语义侧」特征（描述复杂度 + 同场景同类物体数），看失败是否可预测。

这些特征同样在决策时可得，且不需要 GT：
  n_same_class : 场景里同类物体总数（从 aggregation.json 统计，纯 JSON 读取）
  n_distractor : n_same_class - 1
  has_ordinal  : 描述里有 second/third/…/last
  has_lr       : 有 left/right
  has_between  : 有 between
  n_rel        : 空间介词个数
  n_words      : 词数
  n_attr       : 颜色/材质/形状属性词个数
"""
import glob
import json
import os
import re
import statistics
from collections import Counter

import numpy as np

ROOT = r'D:\tab_cloud'
SCENE = r'D:\tab_cloud'          # 本地没有 aggregation；用已知的 115 场景也无法统计
RES = os.path.join(ROOT, 'results_full250', 'results.jsonl')
ANNO = os.path.join(ROOT, 'anno_250_with_gt.json')
ZERO = os.path.join(ROOT, 'e1_results', 'results.jsonl')
HIT = os.path.join(ROOT, 'e4_results', 'hits.jsonl')

ORD = re.compile(r'\b(second|third|fourth|fifth|last)\b', re.I)
LR = re.compile(r'\b(left|right)\b', re.I)
BET = re.compile(r'\bbetween\b', re.I)
REL = re.compile(r'\b(left|right|behind|front|near|next to|beside|against|between|under|on|in|above|below)\b', re.I)
ATTR = re.compile(r'\b(black|white|gray|grey|brown|blue|red|green|yellow|wooden|wood|metal|metallic|leather|glass|padded|round|square|rectangular|small|large|big|tall|long|short)\b', re.I)


def auroc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s), float); ranks[order] = np.arange(1, len(s) + 1)
    vals, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(vals)); np.add.at(sums, inv, ranks); ranks = (sums / cnt)[inv]
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    anno = {a['idx']: a for a in json.load(open(ANNO, encoding='utf-8'))}
    z = {json.loads(l)['idx']: json.loads(l) for l in open(ZERO, encoding='utf-8') if l.strip()}
    h = {json.loads(l)['idx']: json.loads(l) for l in open(HIT, encoding='utf-8') if l.strip()}

    rows = []
    for i in z:
        rows.append({'idx': i, 'fail': 1, **feats(anno[i])})
    for i in h:
        if anno[i]['type'] != 'multiple':
            continue
        rows.append({'idx': i, 'fail': 0, **feats(anno[i])})

    y = [r['fail'] for r in rows]
    print(f'样本 {len(rows)}（失败 {sum(y)} / 成功 {len(y)-sum(y)}）\n')
    print('=== 纯语义特征 AUC（无需 GT，无 GPU）===')
    print('| 特征 | 方向 | AUC |')
    print('|---|---|---|')
    for name, sign in (('n_same_class', 1), ('has_ordinal', 1), ('has_lr', 1),
                       ('has_between', 1), ('n_rel', 1), ('n_words', 1), ('n_attr', -1)):
        a = auroc([sign * r[name] for r in rows], y)
        print(f'| {name} | {"越大越易失败" if sign>0 else "越小越易失败"} | **{a:.3f}** |')

    # 组合：同类物体多 + 有方位/序数 + 词少
    s = [r['n_same_class'] + 2 * r['has_ordinal'] + r['has_lr'] + 2 * r['has_between']
         - 0.02 * r['n_words'] for r in rows]
    print(f'| **组合（同类数+序数+方位+between-词长）** | — | **{auroc(s, y):.3f}** |')

    print('\n=== 分位触发示例（组合分数）===')
    order = np.argsort(s)[::-1]
    base = 100 * sum(y) / len(y)
    for frac in (0.1, 0.2, 0.3):
        k = int(len(s) * frac)
        sel = [rows[j]['fail'] for j in order[:k]]
        print(f'- 触发前 {frac*100:.0f}%（{k} 条）：失败占比 {100*sum(sel)/k:.1f}%（基线 {base:.1f}%）')


def feats(a):
    d = a['description']
    dl = d.lower()
    return {
        'has_ordinal': 1 if ORD.search(dl) else 0,
        'has_lr': 1 if LR.search(dl) else 0,
        'has_between': 1 if BET.search(dl) else 0,
        'n_rel': len(REL.findall(dl)),
        'n_words': len(d.split()),
        'n_attr': len(set(x.lower() for x in ATTR.findall(dl))),
        'n_same_class': 0,          # 本地无 aggregation，占位
    }


if __name__ == '__main__':
    main()
