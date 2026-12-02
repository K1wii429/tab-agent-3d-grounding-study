#!/bin/bash
echo "== 各次运行的 usage 总量 =="
for f in /root/autodl-tmp/results_vlplus/usage.jsonl \
         /root/autodl-tmp/results_a3b/usage.jsonl \
         /root/autodl-tmp/results_a3b_q1/usage*.jsonl \
         /root/autodl-tmp/results_flash/usage.jsonl; do
  [ -f "$f" ] && echo "$f -> $(tail -1 "$f")"
done
echo ""
echo "== a3b q001 重跑明细（前后各1条） =="
head -1 /root/autodl-tmp/results_a3b_q1/usage*.jsonl 2>/dev/null
tail -1 /root/autodl-tmp/results_a3b_q1/usage*.jsonl 2>/dev/null
echo ""
echo "== 最终结果 =="
cat /root/autodl-tmp/results_vlplus/results.jsonl
cat /root/autodl-tmp/results_a3b/results.jsonl
cat /root/autodl-tmp/results_a3b_q1/results.jsonl
