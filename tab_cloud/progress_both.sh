#!/bin/bash
echo "== 当前模型 =="
grep -aoE '==== .* ====' /root/ab_both.log | tail -1
for TAG in vlplus a3b; do
  L=/root/run_$TAG.log
  [ -f "$L" ] || continue
  echo "-- $TAG --"
  grep -aoE '^\-\-\- Step [0-9]+' "$L" | tail -1
  grep -aoE '\[usage\] call=[0-9]+ in=[0-9]+ out=[0-9]+ \| TOTAL in=[0-9]+ out=[0-9]+' "$L" | tail -1
  echo -n "完成: "; cat /root/autodl-tmp/results_$TAG/results.jsonl 2>/dev/null | wc -l
  grep -ac '收到空响应' "$L" | sed 's/^/空响应重试: /'
done
echo "== 整体 =="
tail -c 300 /root/ab_both.log | tr -d '\r' | tail -3
