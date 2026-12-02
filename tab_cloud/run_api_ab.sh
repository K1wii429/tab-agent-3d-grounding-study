#!/bin/bash
# 通用：用任意 API 模型跑 A/B 两条（MODEL / TAG 由环境变量传入）
MODEL=${MODEL:?need MODEL}
TAG=${TAG:?need TAG}

export DASHSCOPE_BASE_URL=https://tokendance.space/gateway/v1
export DASHSCOPE_API_KEY=$(cat /root/relay_key)
export TAB_FORCE_MULTI_IMAGE=1
export TAB_THINKING=0
export TAB_IMG_MAX_SIDE=640
export TAB_API_MAX_TOKENS=1024
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache
export TAB_COARSE_RES=0
export TAB_SAM_BATCH=1
export TAB_SAM_WORKERS=1
export TAB_SAM_DTYPE=fp16
export TAB_SAM_INT8=0

OUT=/root/autodl-tmp/results_$TAG
mkdir -p "$OUT"
export TAB_USAGE_LOG=$OUT/usage.jsonl

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python /root/autodl-tmp/tab_cloud/run_benchmark.py \
  --client_id "api:$MODEL" --device cuda:0 \
  --cache_dir "/root/autodl-tmp/ws_$TAG" --out_dir "$OUT" \
  --anno /root/autodl-tmp/tab_cloud/data/scanref/anno_ab2.json \
  --start 0 --limit 2 "$@"
