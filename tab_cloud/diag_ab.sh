#!/bin/bash
echo "== usage 统计 =="
python3 - <<'PY'
import json
rows=[json.loads(l) for l in open('/root/autodl-tmp/results_flash/usage.jsonl') if l.strip()]
print("calls", len(rows), "total_in", rows[-1]['total_in'], "out", rows[-1]['total_out'])
empt=[r for r in rows if r['out']==0]
print("out=0 的调用:", len(empt))
for r in empt[:5]: print("  ", r)
big=[r for r in rows if r['in']>4000]
print("clip 调用数:", len(big), "最大 in:", max(r['in'] for r in rows))
PY
echo "== vlm_score 报错处上下文 =="
grep -an 'vlm_score' /root/run_ab.log | head -5
echo "== 是否有 Client 提示 =="
grep -a '\[Client\]' /root/run_ab.log | tail -5
echo "== 最近 action =="
grep -aoE 'Action: [a-z_]+' /root/run_ab.log | tail -8
