#!/bin/bash
pkill -f "[r]un_benchmark.py" 2>/dev/null || true
sleep 3
mv /root/run_ab.log /root/run_ab_round1.log 2>/dev/null
rm -rf /root/autodl-tmp/eval_workspace_flash/q000
mv /root/autodl-tmp/results_flash/usage.jsonl /root/autodl-tmp/results_flash/usage_round1.jsonl 2>/dev/null
cd /root/autodl-tmp/tab-agent
nohup bash /root/autodl-tmp/tab_cloud/run_api_flash.sh \
  --anno /root/autodl-tmp/tab_cloud/data/scanref/anno_ab2.json --start 0 --limit 2 \
  > /root/run_ab2.log 2>&1 &
echo "RESTARTED pid=$!"
sleep 20
tail -3 /root/run_ab2.log
