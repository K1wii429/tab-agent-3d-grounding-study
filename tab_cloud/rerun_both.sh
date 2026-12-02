#!/bin/bash
# 应用 loop.py 补丁后重跑两个模型（清空各自工作区与结果）
pkill -f "[r]un_both_ab.sh" 2>/dev/null
pkill -f "[r]un_benchmark.py" 2>/dev/null
sleep 3
for TAG in vlplus a3b; do
  rm -rf /root/autodl-tmp/ws_$TAG /root/autodl-tmp/results_$TAG
  rm -f /root/run_$TAG.log
done
nohup bash /root/autodl-tmp/tab_cloud/run_both_ab.sh > /root/ab_both2.log 2>&1 &
echo "RESTARTED pid=$!"
sleep 15
tail -3 /root/ab_both2.log
