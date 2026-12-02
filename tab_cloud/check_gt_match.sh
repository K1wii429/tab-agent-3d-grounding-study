#!/bin/bash
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json

res = [json.loads(l) for l in open('/root/autodl-tmp/results_full250/results.jsonl') if l.strip()]
ref = json.load(open('/root/autodl-tmp/tab_cloud/data/scanref/anno_250_with_gt.json'))

def d(a, b):
    return max(abs(x - y) for x, y in zip(a, b))

print('idx  gt差异  ours_iou  paper_iou   pred_bbox(前3)')
for r in res:
    g_ref = ref[r['idx']]['gt_bbox']
    diff = d(r['gt_bbox'], g_ref)
    pb = r['pred_bbox']
    pstr = '[]' if not pb else '[%.2f %.2f %.2f]' % tuple(pb[:3])
    flag = '  <<< gt 不一致' if diff > 1e-3 else ''
    print('%3d  %.4f   %.4f    %.4f     %s%s' % (r['idx'], diff, r['iou'], ref[r['idx']]['paper_iou'], pstr, flag))
PY
