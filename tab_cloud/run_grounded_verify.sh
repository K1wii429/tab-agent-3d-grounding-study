#!/usr/bin/env bash
set -euo pipefail

PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n ')"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=1
export TAB_IMG_MAX_SIDE=800
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0

echo "================ FALSIFICATION-GATED 3D VERIFY START $(date '+%F %T') ================"
$PY -u "$CLOUD_DIR/grounded_3d_verify.py" \
  --base_jsonl "/root/autodl-tmp/results_full250/results.jsonl" \
  --e2e_jsonl "/root/autodl-tmp/e2e_results/results_e2e_full250_v21.jsonl" \
  --scene_dir "/root/autodl-tmp/scannet-dataset" \
  --frames_dir "/root/autodl-tmp/scannet-frames" \
  --model "$MODEL" \
  --ov_thresh 0.30 \
  --out "/root/autodl-tmp/e2e_results/results_fgv250.jsonl" \
  --img_dir "/root/autodl-tmp/e2e_results/imgs_fgv"
echo "================ FALSIFICATION-GATED 3D VERIFY DONE $(date '+%F %T') ================"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  sleep 90
  shutdown -h now
fi
