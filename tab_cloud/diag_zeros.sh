#!/bin/bash
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json, math

res = [json.loads(l) for l in open('/root/autodl-tmp/results_full250/results.jsonl') if l.strip()]
for r in res:
    if r['idx'] < 8 or r['idx'] > 11:
        continue
    g, p = r['gt_bbox'], r['pred_bbox']
    if not p:
        print(r['idx'], 'no pred'); continue
    dist = math.dist(g[:3], p[:3])
    print('idx=%d %s %s  中心距=%.2fm  尺寸 gt=(%.2f %.2f %.2f) pred=(%.2f %.2f %.2f)' % (
        r['idx'], r['scene_id'], r['object_name'], dist,
        g[3], g[4], g[5], p[3], p[4], p[5]))
PY
grep -a 'query 10/250' -A6 /root/run_full250.log | grep -aE 'Thought' | head -3
