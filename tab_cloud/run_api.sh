#!/bin/bash
# 评测启动脚本（API 模式：Qwen3.5-27B 走云端 API；SAM3 用本机 GPU）
# 前置：/root/tab_api_key 或 DASHSCOPE_API_KEY
# 用法: API_MODEL=qwen3.5-27b bash run_api.sh --limit 3
set -e
API_MODEL=${API_MODEL:-qwen3.5-27b}
export DASHSCOPE_BASE_URL=${DASHSCOPE_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}
if [ -z "${DASHSCOPE_API_KEY:-}" ] && [ -f /root/tab_api_key ]; then
  export DASHSCOPE_API_KEY=$(cat /root/tab_api_key)
fi
: "${DASHSCOPE_API_KEY:?need DASHSCOPE_API_KEY}"

export TAB_FORCE_MULTI_IMAGE=1
export TAB_THINKING=0
export TAB_IMG_MAX_SIDE=640
export TAB_API_MAX_TOKENS=1024
export TAB_USAGE_LOG=/root/autodl-tmp/results_api/usage.jsonl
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
mkdir -p /root/autodl-tmp/results_api
/root/autodl-tmp/vllm-env/bin/python /root/autodl-tmp/tab_cloud/run_benchmark.py \
  --client_id "api:${API_MODEL}" \
  --device cuda:0 \
  --cache_dir /root/autodl-tmp/eval_workspace_api \
  --out_dir /root/autodl-tmp/results_api \
  "$@" 2>&1 | tee /root/autodl-tmp/results_api/eval_$(date +%m%d_%H%M).log
