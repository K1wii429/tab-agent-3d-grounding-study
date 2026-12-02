#!/bin/bash
PID=$(pgrep -f run_benchmark.py | head -1)
echo "PID=$PID"
if [ -n "$PID" ] && [ -e "/proc/$PID/environ" ]; then
  tr '\0' '\n' < "/proc/$PID/environ" | grep -E 'TAB_USAGE_LOG|TAB_IMG_MAX_SIDE|TAB_THINKING|DASHSCOPE_BASE_URL|TAB_SAM'
else
  echo "no process env readable"
fi
echo "== usage file =="
ls -l /root/autodl-tmp/results_api/ | grep -i usage || echo "NO_USAGE_FILE"
echo "== client patch =="
grep -c "_record_usage" /root/autodl-tmp/tab-agent/agent/client.py
echo "== token total =="
grep -o 'TOTAL in=[0-9]* out=[0-9]*' /root/autodl-tmp/results_api/eval_stdout.log 2>/dev/null | tail -1
echo "== progress =="
tail -c 800 /root/autodl-tmp/results_api/eval_stdout.log | tr '\r' '\n' | tail -6
