#!/bin/bash
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json
rows = [json.loads(l) for l in open('/root/autodl-tmp/results_full250/results.jsonl') if l.strip()]
for r in rows:
    if r['status'] != 'ok':
        print(json.dumps({k: r[k] for k in ('idx','scene_id','object_id','object_name','status','seconds')}, ensure_ascii=False))
        print('  pred:', r['pred_bbox'])
PY
echo '--- 该条日志尾部 ---'
grep -a -n 'query 4[0-9]/250' /root/run_full250.log | tail -3
