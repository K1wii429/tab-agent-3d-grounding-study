#!/bin/bash
LOG=${1:-/root/run_ab2.log}
echo "== 进度 =="
grep -aoE '^\-\-\- Step [0-9]+' "$LOG" | tail -1
grep -aoE '\[usage\] call=[0-9]+ in=[0-9]+ out=[0-9]+ \| TOTAL in=[0-9]+ out=[0-9]+' "$LOG" | tail -1
echo "== 完成条数 =="
wc -l < /root/autodl-tmp/results_flash/results.jsonl 2>/dev/null || echo 0
echo "== 空响应重试次数 =="
grep -ac '收到空响应' "$LOG"
echo "== 报错 =="
grep -aiE 'vlm_score: |Traceback|RUN_EXIT' "$LOG" | tail -3
echo "== 尾部 =="
tail -c 400 "$LOG" | tr -d '\r' | tail -4
