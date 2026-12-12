#!/usr/bin/env bash
set -euo pipefail

PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
ONLY_IDX="${ONLY_IDX:-}"

SAVE_DIR="/root/autodl-tmp/e2e_results"
OUT_FILE="${OUT_FILE:-${SAVE_DIR}/results_e2e_full250_v64.jsonl}"
IMG_DIR="${IMG_DIR:-${SAVE_DIR}/imgs_v64}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(tr -d '\r\n ' < /root/relay_key)"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=1
export TAB_IMG_MAX_SIDE=1024
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0
export PYTHONUNBUFFERED=1

mkdir -p "$SAVE_DIR" "$IMG_DIR"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  trap 'rc=$?; echo "[v64] EXIT(rc=$rc) $(date "+%F %T") - 900s to auto-shutdown"; sleep 900; shutdown -h now' EXIT
fi

echo "================ E2E v6.4 START (MODEL=$MODEL AUTO_SHUTDOWN=$AUTO_SHUTDOWN) $(date '+%F %T') ================"

"$PY" -u "$CLOUD_DIR/e2e_harness_eval.py" \
  --anno "$ANNO" \
  --scene_dir "/root/autodl-tmp/scannet-dataset" \
  --frames_dir "/root/autodl-tmp/scannet-frames" \
  --sam_path "/root/autodl-tmp/models/sam3" \
  --model "$MODEL" \
  --only_idx "$ONLY_IDX" \
  --out "$OUT_FILE" \
  --img_dir "$IMG_DIR" \
  --k_frames 24 \
  --expand_extra_frames 12 \
  --m2_trigger_max_base 5 \
  --m2_max_add 3 \
  --m2_min_score 0.50 \
  --direct_finalist_max_n 4 \
  --shortlist_max_k 3 \
  --shortlist_pad_min 2 \
  --no_tiebreak \
  --dual_view_verify \
  --dual_view_min_clusters 5 \
  --dual_view_always \
  --thresh 0.45 \
  --tau_vc 0.55 \
  --base_keep 10 \
  --max_clusters 14 \
  --coarse_frames 0 \
  --fallback_coarse_frames 64 \
  --bbox_q_low 0.0 \
  --bbox_q_high 100.0 \
  --bbox_tail_jump 0.0 \
  --erode_mask_px 0 \
  --landmark_weight 0.75 \
  --anchor_frames 16 \
  --core_max_orig_frames 2 \
  --core_min_vol_ratio 0.90 \
  --core_max_vol_ratio 2.5 \
  --core_max_xy_ratio 2.2 \
  --no_floor_ground

if [ -z "$ONLY_IDX" ]; then
  echo "=== E2E v6.4 审计汇总 ($OUT_FILE) ==="
  "$PY" "$CLOUD_DIR/offline_eval_audit.py" --anno "$ANNO" --results_dir "$SAVE_DIR" --out "${SAVE_DIR}/summary_e2e_v64.txt"
fi

echo "E2E_V64_DONE"
