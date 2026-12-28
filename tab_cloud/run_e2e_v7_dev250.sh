#!/usr/bin/env bash
set -euo pipefail

# Stage 2 / 3: E2E-v7 Full Unified Single-Pipeline Evaluation (Dev-250 / Split-V / Holdout-250 / Nr3D-250)
PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
ONLY_IDX="${ONLY_IDX:-}"
CACHED_PARSE="${CACHED_PARSE:-}"
THINKING_BUDGET="${THINKING_BUDGET:-0}"

SAVE_DIR="/root/autodl-tmp/e2e_results"
OUT_FILE="${OUT_FILE:-${SAVE_DIR}/results_e2e_full250_v71.jsonl}"
IMG_DIR="${IMG_DIR:-${SAVE_DIR}/imgs_v71}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export OUR_METHOD_DIR="${OUR_METHOD_DIR:-/root/autodl-tmp/our_method}"
export PYTHONPATH="$(dirname "$OUR_METHOD_DIR"):${TAB_DIR}:${CLOUD_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export DASHSCOPE_API_KEY="$(tr -d '\r\n ' < /root/relay_key)"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=1
export TAB_IMG_MAX_SIDE=1024
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0
export TAB_USAGE_LOG="${OUT_FILE}.usage.jsonl"
export PYTHONUNBUFFERED=1

mkdir -p "$SAVE_DIR" "$IMG_DIR"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  trap 'rc=$?; echo "[v7] EXIT(rc=$rc) $(date "+%F %T") - 900s to auto-shutdown"; sleep 900; shutdown -h now' EXIT
fi

echo "================ E2E-v7 START (MODEL=$MODEL THINKING_BUDGET=$THINKING_BUDGET AUTO_SHUTDOWN=$AUTO_SHUTDOWN) $(date '+%F %T') ================"

EXTRA_ARGS=()
if [ -n "$CACHED_PARSE" ]; then
  EXTRA_ARGS+=(--cached_parse "$CACHED_PARSE")
fi
if [ "$THINKING_BUDGET" != "0" ]; then
  EXTRA_ARGS+=(--v7_thinking_budget "$THINKING_BUDGET")
fi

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
  --m2_trigger_max_base 6 \
  --m2_max_add 3 \
  --m2_min_score 0.50 \
  --direct_finalist_max_n 4 \
  --shortlist_max_k 3 \
  --shortlist_pad_min 2 \
  --no_tiebreak \
  --dual_view_verify \
  --dual_view_min_clusters 5 \
  --thresh 0.45 \
  --tau_vc 0.55 \
  --base_keep 10 \
  --max_clusters 16 \
  --coarse_frames 0 \
  --fallback_coarse_frames 64 \
  --bbox_q_low 0.0 \
  --bbox_q_high 100.0 \
  --bbox_tail_jump 0.0 \
  --erode_mask_px 0 \
  --landmark_weight 0.75 \
  --anchor_frames 16 \
  --core_max_orig_frames 4 \
  --core_min_vol_ratio 0.90 \
  --core_max_vol_ratio 2.5 \
  --core_max_xy_ratio 2.2 \
  --no_floor_ground \
  --subtype_broad_union \
  --soft_tier_thresh 0.25 \
  --soft_tier_trigger_max_base 8 \
  --soft_tier_min_frames 2 \
  --soft_tier_mv_min_score 0.28 \
  --soft_tier_min_score 0.42 \
  --soft_tier_max_add 3 \
  --v7_anchor_zoom_frames 8 \
  --v7_anchor_zoom_radius 2.5 \
  --v7_fg_ranker \
  --v7_fg_base_keep 4 \
  --v7_fg_mmr_slots 2 \
  --v7_fg_mmr_lambda 0.10 \
  "${EXTRA_ARGS[@]}"

if [ -z "$ONLY_IDX" ]; then
  echo "=== E2E-v7.1 审计汇总 ($OUT_FILE) ==="
  "$PY" "$CLOUD_DIR/offline_eval_audit.py" --anno "$ANNO" --results_dir "$SAVE_DIR" --out "${SAVE_DIR}/summary_e2e_v71.txt"
fi

echo "E2E_V71_DONE"
