#!/bin/bash
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json, os

OUT = '/root/autodl-tmp/results_full250/results.jsonl'
REF = '/root/autodl-tmp/tab_cloud/data/scanref/anno_250_with_gt.json'

rows = [json.loads(l) for l in open(OUT) if l.strip()] if os.path.exists(OUT) else []
ref = json.load(open(REF)) if os.path.exists(REF) else []

print('已完成 %d/250' % len(rows))
if not rows:
    raise SystemExit

mine = [r['iou'] for r in rows]
paper = [ref[r['idx']]['paper_iou'] for r in rows]
n = len(rows)


def stat(v, tag):
    print('  %-8s 平均IoU=%.4f  acc@0.25=%.1f%% (%d/%d)  acc@0.5=%.1f%% (%d/%d)' % (
        tag, sum(v) / len(v),
        100 * sum(1 for x in v if x >= 0.25) / len(v), sum(1 for x in v if x >= 0.25), len(v),
        100 * sum(1 for x in v if x >= 0.5) / len(v), sum(1 for x in v if x >= 0.5), len(v)))


stat(mine, '本次')
stat(paper, '论文')
win = sum(1 for a, b in zip(mine, paper) if a > b + 1e-9)
tie = sum(1 for a, b in zip(mine, paper) if abs(a - b) <= 1e-9)
print('  逐条对比: 我们更好 %d 条，持平 %d 条，更差 %d 条' % (win, tie, n - win - tie))
print('  失败(no_bbox/exception): %d 条' % sum(1 for r in rows if r['status'] != 'ok'))
avg = sum(r['seconds'] for r in rows) / n
print('  平均 %.0fs/条，剩余 %d 条 -> 预计 %.1f 小时' % (avg, 250 - n, (250 - n) * avg / 3600))

print('  最近 6 条:')
for r in rows[-6:]:
    print('    idx=%3d %-12s %-8s IoU=%.4f (论文 %.4f)' % (
        r['idx'], r['scene_id'], r['object_name'][:8], r['iou'], ref[r['idx']]['paper_iou']))
PY
