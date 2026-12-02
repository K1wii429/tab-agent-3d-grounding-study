# -*- coding: utf-8 -*-
"""实验 E 分析：哪种逐帧统计能选出"有好掩码的那一帧"？

数据：947 个帧记录（54 条查询 × ~18 帧/条），每条帧有
    n_mask / max_area / mean_area / max_sam / mean_sam / best_iou

对每种统计量，模拟"按它排序后选第 1 帧"，统计：
    acc@0.5（选中帧的 best_iou >= 0.5）
    acc@0.25
    平均 IoU
并与两个参照比：随机选帧、以及"神谕（该查询所有帧里最高 IoU）"。
"""
import json
from collections import defaultdict

import numpy as np

P = r"D:\tab_cloud\fe_results\frames.jsonl"

rows = [json.loads(l) for l in open(P, encoding='utf-8') if l.strip()]
by = defaultdict(list)
for r in rows:
    by[r['idx']].append(r)

print(f'查询 {len(by)} 条，帧记录 {len(rows)} 条，平均每条 {len(rows)/len(by):.1f} 帧')

# 参照
oracle = [max(x['best_iou'] for x in v) for v in by.values()]
print(f'\n=== 参照 ===')
print(f'神谕（每条查询所有帧里最高 IoU）：平均 {np.mean(oracle):.3f}，'
      f'acc@0.25 {100*np.mean([o>=.25 for o in oracle]):.1f}%，'
      f'acc@0.5 {100*np.mean([o>=.5 for o in oracle]):.1f}%')

# 各种选帧策略：返回 (name, key_fn, reverse)
strategies = [
    ('掩码数 少', lambda r: r['n_mask'], False),
    ('掩码数 多', lambda r: r['n_mask'], True),
    ('最大掩码面积 大', lambda r: r['max_area'], True),
    ('平均掩码面积 大', lambda r: r['mean_area'], True),
    ('最高 SAM 分数 高', lambda r: r['max_sam'], True),
    ('平均 SAM 分数 高', lambda r: r['mean_sam'], True),
    ('面积/掩码数 比 高', lambda r: r['max_area'] / max(1, r['n_mask']), True),
    ('掩码数少 + 面积大（排序和）',
     lambda r: -r['n_mask'] / max(1e-6, np.mean([x['n_mask'] for x in by[r['idx']]]))
     + r['max_area'] / max(1e-6, np.mean([x['max_area'] for x in by[r['idx']]])), True),
]

print(f'\n=== 选帧策略对比（每条查询选 1 帧）===')
print('| 策略 | 平均 IoU | acc@0.25 | acc@0.5 |')
print('|---|---|---|---|')
results = {}
for name, key, rev in strategies:
    picked = []
    for idx, fr in by.items():
        try:
            best = max(fr, key=key) if rev else min(fr, key=key)
        except Exception:
            best = fr[0]
        picked.append(best['best_iou'])
    results[name] = picked
    print(f'| {name} | {np.mean(picked):.3f} | {100*np.mean([p>=.25 for p in picked]):.1f}% | '
          f'{100*np.mean([p>=.5 for p in picked]):.1f}% |')

# 随机选帧（多跑几次取平均）
rng = np.random.RandomState(0)
accs = []
for _ in range(200):
    picked = [fr[rng.randint(len(fr))]['best_iou'] for fr in by.values()]
    accs.append((np.mean(picked), np.mean([p >= .25 for p in picked]), np.mean([p >= .5 for p in picked])))
m = np.mean(accs, axis=0)
print(f'| 随机选帧（200 次平均） | {m[0]:.3f} | {100*m[1]:.1f}% | {100*m[2]:.1f}% |')

print('\n=== 相关性（帧级）===')
vals = {k: np.array([r[k] for r in rows], float)
        for k in ('n_mask', 'max_area', 'mean_area', 'max_sam', 'mean_sam', 'best_iou')}
for k in ('n_mask', 'max_area', 'mean_area', 'max_sam', 'mean_sam'):
    c = np.corrcoef(vals[k], vals['best_iou'])[0, 1]
    print(f'  {k:<10} vs best_iou: r = {c:+.3f}')

print('\n=== 「好帧」vs「坏帧」的特征均值 ===')
good = [r for r in rows if r['best_iou'] >= 0.5]
bad = [r for r in rows if r['best_iou'] < 0.05]
print(f'  好帧 {len(good)} 个，坏帧 {len(bad)} 个')
for k in ('n_mask', 'max_area', 'mean_area', 'max_sam'):
    if good and bad:
        print(f'  {k:<10} 好帧均值 {np.mean([r[k] for r in good]):9.1f} | 坏帧均值 {np.mean([r[k] for r in bad]):9.1f}')
