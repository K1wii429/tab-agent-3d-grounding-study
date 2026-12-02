#!/bin/bash
# 评测启动脚本（中转站 API + qwen3.5-flash；SAM3 用本机 GPU）
# 用法: bash run_api_flash.sh --anno .../anno_ab2.json --start 0 --limit 2
set -e
API_MODEL=${API_MODEL:-qwen3.5-flash}
export DASHSCOPE_BASE_URL=${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}
if [ -z "${DASHSCOPE_API_KEY:-}" ] && [ -f /root/relay_key ]; then
  export DASHSCOPE_API_KEY=$(cat /root/relay_key)
fi
: "${DASHSCOPE_API_KEY:?need DASHSCOPE_API_KEY}"

export TAB_FORCE_MULTI_IMAGE=1
export TAB_THINKING=0
export TAB_IMG_MAX_SIDE=640
export TAB_API_MAX_TOKENS=1024
export TAB_USAGE_LOG=/root/autodl-tmp/results_flash/usage.jsonl
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache
export TAB_COARSE_RES=0
export TAB_SAM_BATCH=1
export TAB_SAM_WORKERS=1
export TAB_SAM_PATH=/root/autodl-tmp/models/sam3
export TAB_SAM_DEVICE=cuda:0
export TAB_SAM_DTYPE=fp16
export TAB_SAM_INT8=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TAB_NUM_THREADS=16
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export PYTHONIOENCODING=utf-8

cd /root/autodl-tmp/tab-agent
mkdir -p /root/autodl-tmp/results_flash
/root/autodl-tmp/tabenv/bin/python /root/autodl-tmp/tab_cloud/run_benchmark.py \
  --client_id "api:${API_MODEL}" \
  --device cuda:0 \
  --cache_dir /root/autodl-tmp/eval_workspace_flash \
  --out_dir /root/autodl-tmp/results_flash \
  "$@" 2>&1 | tee /root/autodl-tmp/results_flash/eval_$(date +%m%d_%H%M).log
