#!/bin/bash
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json
p = '/root/autodl-tmp/results_full250/results.jsonl'
rows = [json.loads(l) for l in open(p) if l.strip()]
print('已完成 %d 条' % len(rows))
tot = 0
for r in rows:
    tot += r['seconds']
    print('  idx=%3d %-12s %-9s IoU=%.4f %-8s %5.0fs' % (
        r['idx'], r['scene_id'], r['object_name'][:9], r['iou'], r['status'], r['seconds']))
if rows:
    avg = tot / len(rows)
    print('平均耗时 %.0fs/条，剩余 %d 条 -> 预计 %.1f 小时' % (avg, 250 - len(rows), (250 - len(rows)) * avg / 3600))
    print('acc@0.25 = %d/%d  acc@0.5 = %d/%d' % (
        sum(1 for r in rows if r['iou'] >= 0.25), len(rows),
        sum(1 for r in rows if r['iou'] >= 0.5), len(rows)))
PY
tail -1 /root/autodl-tmp/results_full250/usage.jsonl
