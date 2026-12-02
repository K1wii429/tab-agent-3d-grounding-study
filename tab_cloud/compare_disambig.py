# -*- coding: utf-8 -*-
"""对比消歧 A/B：新结果 vs 基线 250 条结果。"""
import json
import glob
import os

BASE = '/root/autodl-tmp/results_full250'
NEW = '/root/autodl-tmp/results_disambig'


def load(d):
    out = {}
    for p in glob.glob(os.path.join(d, 'res_q*.json')):
        try:
            r = json.load(open(p))
            out[r['idx']] = r
        except Exception:
            pass
    return out


base = load(BASE)
new = load(NEW)

if not new:
    print('新结果为空，检查日志')
    raise SystemExit(1)

rows = []
for idx in sorted(new):
    b = base.get(idx, {})
    n = new[idx]
    rows.append((idx, b.get('iou', 0.0), n.get('iou', 0.0), n.get('status'), n.get('seconds')))

improved = [r for r in rows if r[2] > r[1] + 1e-9]
worse = [r for r in rows if r[2] < r[1] - 1e-9]
same = [r for r in rows if abs(r[2] - r[1]) <= 1e-9]

print('\n=== 消歧 A/B 结果（%d 条）===' % len(rows))
print(f"{'idx':>4} {'before':>7} {'after':>7} {'delta':>7}  status")
for idx, b, a, st, sec in rows:
    flag = '↑' if a > b + 1e-9 else ('↓' if a < b - 1e-9 else '=')
    print(f'{idx:>4} {b:7.3f} {a:7.3f} {a-b:+7.3f}  {st} {flag}')

print(f'\n改善 {len(improved)} 条，变差 {len(worse)} 条，持平 {len(same)} 条')
print('平均 IoU: %.4f -> %.4f (%+.4f)' % (
    sum(r[1] for r in rows) / len(rows), sum(r[2] for r in rows) / len(rows),
    (sum(r[2] for r in rows) - sum(r[1] for r in rows)) / len(rows)))
print('acc@0.25: %.1f%% -> %.1f%%' % (
    100 * sum(1 for r in rows if r[1] >= .25) / len(rows),
    100 * sum(1 for r in rows if r[2] >= .25) / len(rows)))
print('acc@0.5 : %.1f%% -> %.1f%%' % (
    100 * sum(1 for r in rows if r[1] >= .5) / len(rows),
    100 * sum(1 for r in rows if r[2] >= .5) / len(rows)))
