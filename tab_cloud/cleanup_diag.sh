#!/bin/bash
# 停掉诊断进程（谨慎：只杀 run_diag.sh / run_benchmark.py / janitor 子循环）
MY=$$
for p in $(ps -eo pid,args | grep '[r]un_diag\.sh' | awk '{print $1}'); do
  [ "$p" = "$MY" ] && continue; kill -9 "$p" 2>/dev/null && echo "killed run_diag.sh $p"
done
sleep 1
for p in $(ps -eo pid,args | grep '[r]un_benchmark\.py' | awk '{print $1}'); do
  [ "$p" = "$MY" ] && continue; kill -9 "$p" 2>/dev/null && echo "killed run_benchmark $p"
done
sleep 1
echo "--- 残留 ---"
echo "run_diag: $(ps -eo args | grep -c '[r]un_diag\.sh')  run_bench: $(ps -eo args | grep -c '[r]un_benchmark\.py')"
echo "--- 清理 ---"
rm -rf /root/autodl-tmp/diag_out /root/autodl-tmp/ws_diag
rm -f /root/diag/DONE /root/diag/FAILED /root/diag/SHUTDOWN_NOW /root/diag/candidates.jsonl
: > /root/diag/diag.log
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "CLEAN_OK"
