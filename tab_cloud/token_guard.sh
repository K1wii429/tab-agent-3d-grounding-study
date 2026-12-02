#!/bin/bash
# 免费额度守门员：累计 token 超限就停掉评测（默认 90 万，留 10 万缓冲）
# 用法: tmux new -s guard 'bash token_guard.sh 900000'
LIMIT=${1:-900000}
LOG=/root/autodl-tmp/results_api/usage.jsonl
echo "[guard] 限额 $LIMIT tokens，监控 $LOG"
while true; do
  sleep 20
  if ! pgrep -f "run_benchmark.py" > /dev/null; then
    echo "[guard] 评测进程已退出，守门结束"
    break
  fi
  if [ -f "$LOG" ]; then
    T=$(/root/miniconda3/bin/python -c "
import json,sys
last=None
for line in open('$LOG'):
    line=line.strip()
    if line:
        last=json.loads(line)
print((last or {}).get('total_in',0)+(last or {}).get('total_out',0))
" 2>/dev/null)
    echo "[guard] 已用 ${T:-0} / $LIMIT"
    if [ -n "$T" ] && [ "$T" -ge "$LIMIT" ]; then
      echo "[guard] ⛔ 达到额度上限，停止评测"
      pkill -f "run_benchmark.py"
      break
    fi
  fi
done
