#!/bin/bash
# 补丁后只重跑 a3b 的第 2 条（idx=1）
rm -rf /root/autodl-tmp/ws_a3b_q1
cd /root/autodl-tmp/tab-agent || exit 1
export DASHSCOPE_BASE_URL=https://tokendance.space/gateway/v1
export DASHSCOPE_API_KEY=$(cat /root/relay_key)
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=1024
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache TAB_COARSE_RES=0
export TAB_SAM_BATCH=1 TAB_SAM_WORKERS=1 TAB_SAM_DTYPE=fp16 TAB_SAM_INT8=0
export TAB_USAGE_LOG=/root/autodl-tmp/results_a3b/usage_q1.jsonl
nohup /root/autodl-tmp/tabenv/bin/python /root/autodl-tmp/tab_cloud/run_benchmark.py \
  --client_id "api:qwen3.5-35b-a3b" --device cuda:0 \
  --cache_dir /root/autodl-tmp/ws_a3b_q1 --out_dir /root/autodl-tmp/results_a3b_q1 \
  --anno /root/autodl-tmp/tab_cloud/data/scanref/anno_ab2.json --start 1 --limit 2 \
  > /root/run_a3b_q1.log 2>&1 &
echo "STARTED pid=$!"
sleep 10
tail -2 /root/run_a3b_q1.log
