#!/bin/bash
echo "=== SAM worker CPU/MEM ==="
ps aux | grep -E "python" | grep -v grep | awk '{printf "%s cpu=%s%% mem=%s%% cmd=%s\n", $2, $3, $4, substr($0, index($0,$11), 60)}' | head -10
echo "=== torch threads in main ==="
cat /proc/$(pgrep -f run_benchmark.py | head -1)/status 2>/dev/null | grep Threads
echo "=== 每帧最近的进度（最后3行含进度条）==="
L=$(ls -t /root/autodl-tmp/results/eval_*.log | head -1)
tail -c 2000 "$L" | tr '\r' '\n' | tail -4
