#!/bin/bash
# 干净地停掉所有门禁相关进程并清空状态（幂等）
echo "=== 停止进程 ==="
MY=$$

# run_gate.sh
for p in $(ps -eo pid,args | grep '[r]un_gate\.sh' | awk '{print $1}'); do
  [ "$p" = "$MY" ] && continue
  kill -9 "$p" 2>/dev/null && echo "  killed run_gate.sh pid=$p"
done
sleep 1

# run_benchmark.py
for p in $(ps -eo pid,args | grep '[r]un_benchmark\.py' | awk '{print $1}'); do
  [ "$p" = "$MY" ] && continue
  kill -9 "$p" 2>/dev/null && echo "  killed run_benchmark pid=$p"
done
sleep 1

# janitor 子循环（run_gate 里的 sleep 60 循环）
for p in $(ps -eo pid,args | grep '[j]anitor' | awk '{print $1}'); do
  kill -9 "$p" 2>/dev/null
done

echo
echo "=== 残留检查 ==="
n1=$(ps -eo args | grep -c '[r]un_gate\.sh')
n2=$(ps -eo args | grep -c '[r]un_benchmark\.py')
echo "run_gate 残留: $n1   run_benchmark 残留: $n2"

echo
echo "=== 清理状态目录 ==="
rm -rf /root/autodl-tmp/gate_off /root/autodl-tmp/gate_on \
       /root/autodl-tmp/ws_gate_off /root/autodl-tmp/ws_gate_on
rm -f /root/gate/DONE /root/gate/FAILED /root/gate/SHUTDOWN_NOW \
      /root/gate/gate_results.tgz /root/gate/disambig_reports.tgz /root/gate/compare_result.md
rm -rf /root/gate/reports
mkdir -p /root/gate/reports
: > /root/gate/gate.log
echo "已清理"

echo
echo "=== GPU 状态 ==="
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo
echo "=== 磁盘 ==="
df -h /root/autodl-tmp | tail -1
echo "CLEANUP_OK"
