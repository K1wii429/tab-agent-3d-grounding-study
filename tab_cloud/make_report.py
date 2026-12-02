"""生成全量 250 条复现报告（可在本地对 results.jsonl 运行）。

用法:
  python make_report.py <results.jsonl> <anno_250_with_gt.json> <out.md> [usage.jsonl]
"""
import json
import sys
from collections import Counter

RES = sys.argv[1]
ANNO = sys.argv[2]
OUT = sys.argv[3]
USAGE = sys.argv[4] if len(sys.argv) > 4 else None

rows = [json.loads(l) for l in open(RES, encoding='utf-8') if l.strip()]
anno = json.load(open(ANNO, encoding='utf-8'))
by_idx = {a['idx']: a for a in anno}

for r in rows:
    a = by_idx.get(r['idx'], {})
    r['type'] = a.get('type', '?')
    r['paper_iou'] = a.get('paper_iou', None)

done = len(rows)
total_iou = sum(r['iou'] for r in rows) / done
paper_iou = sum(r['paper_iou'] for r in rows) / done
acc25 = sum(1 for r in rows if r['iou'] >= 0.25) / done
acc50 = sum(1 for r in rows if r['iou'] >= 0.5) / done
pacc25 = sum(1 for r in rows if r['paper_iou'] >= 0.25) / done
pacc50 = sum(1 for r in rows if r['paper_iou'] >= 0.5) / done
fails = [r for r in rows if r['status'] != 'ok']
better = sum(1 for r in rows if r['iou'] > r['paper_iou'] + 1e-9)
tie = sum(1 for r in rows if abs(r['iou'] - r['paper_iou']) <= 1e-9)
avg_sec = sum(r['seconds'] for r in rows) / done

# 按类型
def by_type(t):
    sub = [r for r in rows if r['type'] == t]
    if not sub:
        return None
    return (len(sub), sum(r['iou'] for r in sub) / len(sub),
            sum(1 for r in sub if r['iou'] >= 0.25) / len(sub),
            sum(1 for r in sub if r['iou'] >= 0.5) / len(sub),
            sum(r['paper_iou'] for r in sub) / len(sub))

usage_tot = {}
if USAGE:
    last = None
    for line in open(USAGE, encoding='utf-8'):
        if line.strip():
            last = json.loads(line)
    usage_tot = last or {}

# 失败明细
fail_lines = []
for r in fails:
    fail_lines.append('| %d | %s | %s | %s | %d 步内未完成 |' % (
        r['idx'], r['scene_id'], r['object_name'], r['status'], 0))

# 最好/最差
good = sorted(rows, key=lambda r: -r['iou'])[:5]
bad = sorted([r for r in rows if r['iou'] == 0], key=lambda r: r['idx'])[:5]

L = []
L.append('# TAB-Agent 全量复现报告（ScanRefer val 250 refined，qwen3.5-35b-a3b via API）\n')
L.append('## 1. 总体成绩（%d/250 条）\n' % done)
L.append('| 指标 | 本次复现 | 论文官方（同批同样条） | 差值 |')
L.append('|---|---|---|---|')
L.append('| 平均 IoU | **%.4f** | %.4f | %+.4f |' % (total_iou, paper_iou, total_iou - paper_iou))
L.append('| acc@0.25 | **%.1f%%** | %.1f%% | %+.1f pt |' % (acc25 * 100, pacc25 * 100, (acc25 - pacc25) * 100))
L.append('| acc@0.5 | **%.1f%%** | %.1f%% | %+.1f pt |' % (acc50 * 100, pacc50 * 100, (acc50 - pacc50) * 100))
L.append('')
L.append('逐条对比：我们更好 **%d** 条、持平 %d 条、更差 %d 条；失败（no_bbox/exception）**%d** 条（%.1f%%）。\n' % (
    better, tie, done - better - tie, len(fails), 100 * len(fails) / done))

L.append('## 2. 按描述类型拆分\n')
L.append('| 类型 | 条数 | 本次 IoU | 本次 acc@0.25 | 本次 acc@0.5 | 论文 IoU |')
L.append('|---|---|---|---|---|---|')
for t in ('unique', 'multiple'):
    s = by_type(t)
    if s:
        L.append('| %s | %d | %.4f | %.1f%% | %.1f%% | %.4f |' % (t, s[0], s[1], s[2] * 100, s[3] * 100, s[4]))
L.append('')

L.append('## 3. 运行开销\n')
L.append('| 项目 | 数值 |')
L.append('|---|---|')
L.append('| 平均耗时 | %.0f 秒/条 |' % avg_sec)
L.append('| 总耗时 | %.1f 小时 |' % (sum(r['seconds'] for r in rows) / 3600))
if usage_tot:
    L.append('| 输入 token | %s |' % format(usage_tot.get('total_in', 0), ','))
    L.append('| 输出 token | %s |' % format(usage_tot.get('total_out', 0), ','))
    L.append('| API 调用次数 | %s |' % format(usage_tot.get('calls', 0), ','))
    tin = usage_tot.get('total_in', 0) + usage_tot.get('total_out', 0)
    L.append('| 平均 token/条 | %s |' % format(int(tin / done), ','))
L.append('')

if fail_lines:
    L.append('## 4. 失败样例\n')
    L.append('| idx | 场景 | 物体 | 状态 | 原因 |')
    L.append('|---|---|---|---|---|')
    L.extend(fail_lines)
    L.append('')

L.append('## 5. 典型样例\n')
L.append('**最好 5 条**\n')
L.append('| idx | 场景 | 物体 | 本次 IoU | 论文 IoU |')
L.append('|---|---|---|---|---|')
for r in good:
    L.append('| %d | %s | %s | %.4f | %.4f |' % (r['idx'], r['scene_id'], r['object_name'], r['iou'], r['paper_iou']))
L.append('')
if bad:
    L.append('**完全失败（IoU=0）前 5 条**\n')
    L.append('| idx | 场景 | 物体 | 论文 IoU |')
    L.append('|---|---|---|---|')
    for r in bad:
        L.append('| %d | %s | %s | %.4f |' % (r['idx'], r['scene_id'], r['object_name'], r['paper_iou']))
    L.append('')

md = '\n'.join(L)
open(OUT, 'w', encoding='utf-8').write(md)
print(md)
