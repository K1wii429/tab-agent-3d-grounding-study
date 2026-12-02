#!/bin/bash
# 全量 250 条：qwen3.5-35b-a3b via 词元跳动中转站；断点续跑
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

OUT=/root/autodl-tmp/results_full250
WS=/root/autodl-tmp/ws_full250
mkdir -p "$OUT"
export TAB_USAGE_LOG=$OUT/usage.jsonl

cd /root/autodl-tmp/tab-agent || exit 1

for attempt in $(seq 1 12); do
  echo "================ attempt $attempt $(date '+%F %T') ================"
  /root/autodl-tmp/tabenv/bin/python -u /root/autodl-tmp/tab_cloud/run_benchmark.py \
    --client_id "api:qwen3.5-35b-a3b" --device cuda:0 \
    --cache_dir "$WS" --out_dir "$OUT" \
    --anno /root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json \
    --start 0 --limit 0 "$@"
  code=$?
  done_n=$(ls "$OUT"/res_q*.json 2>/dev/null | wc -l)
  echo "attempt $attempt exit=$code 已完成 $done_n/250 $(date '+%F %T')"
  [ "$code" -eq 0 ] && break

  # 磁盘紧张时清掉掩码缓存（只是加速缓存，删了安全）
  used=$(df /root/autodl-tmp | awk 'NR==2{gsub("%","",$5); print $5}')
  if [ "$used" -ge 85 ]; then
    echo "磁盘 ${used}%，清理掩码缓存"
    rm -rf /root/autodl-tmp/mask_cache/*
  fi
  sleep 30
done

echo "================ ALL_DONE $(date '+%F %T') ================"
