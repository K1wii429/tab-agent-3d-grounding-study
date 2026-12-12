#!/usr/bin/env bash
set -euo pipefail

PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
STEP="${STEP:-all}"
ARM="${ARM:-all}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
ONLY_IDX="${ONLY_IDX:-}"

SAVE_DIR="${OUT_DIR:-/root/autodl-tmp/e2e_results/suite_a_ablation}"
POOL_DIR="${POOL_DIR:-/root/autodl-tmp/e2e_results/frozen_pool_dev250}"
IMG_DIR="${IMG_DIR:-${SAVE_DIR}/imgs_pool}"
POOL_LOG="${POOL_LOG:-${SAVE_DIR}/results_pool_dump.jsonl}"
CLUSTER_OUT="${CLUSTER_OUT:-${SAVE_DIR}/clustering_aabb_vs_vc.jsonl}"
V63_JSONL="${V63_JSONL:-/root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(tr -d '\r\n ' < /root/relay_key)"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=1
export TAB_IMG_MAX_SIDE=1024
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0
export PYTHONUNBUFFERED=1

mkdir -p "$SAVE_DIR" "$POOL_DIR" "$IMG_DIR"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  trap 'rc=$?; echo "[suite_a] EXIT(rc=$rc) $(date "+%F %T") - 900s to auto-shutdown"; sleep 900; shutdown -h now' EXIT
fi

echo "================ SUITE A ABLATION START (STEP=$STEP ARM=$ARM AUTO_SHUTDOWN=$AUTO_SHUTDOWN) $(date '+%F %T') ================"

if [ "$STEP" = "all" ] || [ "$STEP" = "pool" ]; then
  echo "--- [Suite A Step 1] Dump Frozen Frontend Candidate Pool (Zero downstream VLM calls) ---"
  "$PY" -u "$CLOUD_DIR/e2e_harness_eval.py" \
    --anno "$ANNO" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --frames_dir "/root/autodl-tmp/scannet-frames" \
    --sam_path "/root/autodl-tmp/models/sam3" \
    --model "$MODEL" \
    --only_idx "$ONLY_IDX" \
    --out "$POOL_LOG" \
    --img_dir "$IMG_DIR" \
    --dump_pool_dir "$POOL_DIR" \
    --dump_pool_only \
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
fi

if [ "$STEP" = "all" ] || [ "$STEP" = "cluster" ]; then
  echo "--- [Suite A Step 2] Matched-Mask Frontend Clustering Ablation (AABB-Union vs View-Consensus) ---"
  "$PY" -u "$CLOUD_DIR/ablate_clustering_frontend.py" \
    --anno "$ANNO" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --frames_dir "/root/autodl-tmp/scannet-frames" \
    --sam_path "/root/autodl-tmp/models/sam3" \
    --out "$CLUSTER_OUT" \
    --only_idx "$ONLY_IDX" \
    --k_frames 24 \
    --thresh 0.45 \
    --tau_vc 0.55 \
    --aabb_iou_thresh 0.25 \
    --max_clusters 14 \
    --model "$MODEL"
fi

if [ "$STEP" = "all" ] || [ "$STEP" = "backend" ]; then
  echo "--- [Suite A Step 3] Zero-SAM 2x2 Matched-Pool Backend Ablation (ARM=$ARM) ---"
  "$PY" -u "$CLOUD_DIR/ablate_matched_pool.py" \
    --pool_dir "$POOL_DIR" \
    --anno "$ANNO" \
    --out_dir "$SAVE_DIR" \
    --arm "$ARM" \
    --model "$MODEL" \
    --only_idx "$ONLY_IDX" \
    --thinking 1
fi

if [ "$STEP" = "all" ] || [ "$STEP" = "audit" ]; then
  echo "--- [Suite A Step 4] Statistical Audit ---"
  EXTRA_ARGS=""
  if [ -f "$V63_JSONL" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --v63_jsonl $V63_JSONL"
  fi
  if [ -f "$CLUSTER_OUT" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --cluster_jsonl $CLUSTER_OUT"
  fi
  "$PY" -u "$CLOUD_DIR/audit_validation_suites.py" \
    --suite ablation \
    --anno "$ANNO" \
    --ablation_dir "$SAVE_DIR" \
    $EXTRA_ARGS \
    --out "${SAVE_DIR}/summary_suite_a_ablation.txt"
fi

echo "SUITE_A_DONE"
