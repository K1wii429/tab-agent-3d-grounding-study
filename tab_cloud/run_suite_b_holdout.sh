#!/usr/bin/env bash
set -euo pipefail

PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
DEV_ANNO="${DEV_ANNO:-/root/anno_250_with_gt.json}"
HOLDOUT_ANNO="${HOLDOUT_ANNO:-${CLOUD_DIR}/holdout_data/scanrefer_holdout_250.json}"
SCANREF_VAL_RAW="${SCANREF_VAL_RAW:-${CLOUD_DIR}/holdout_data/ScanRefer_filtered_val.json}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
STEP="${STEP:-all}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
ONLY_IDX="${ONLY_IDX:-}"

SAVE_DIR="/root/autodl-tmp/e2e_results/suite_b_holdout"
E2E_OUT="${E2E_OUT:-${SAVE_DIR}/results_e2e_holdout.jsonl}"
E2E_IMG="${E2E_IMG:-${SAVE_DIR}/imgs_e2e}"
BASE_OUT_DIR="${BASE_OUT_DIR:-${SAVE_DIR}/tab_base}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(tr -d '\r\n ' < /root/relay_key)"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_MASK_CACHE_DIR="${TAB_MASK_CACHE_DIR:-/root/autodl-tmp/mask_cache}"
export PYTHONUNBUFFERED=1

mkdir -p "$SAVE_DIR" "$E2E_IMG" "$BASE_OUT_DIR" "$TAB_MASK_CACHE_DIR"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  trap 'rc=$?; echo "[suite_b] EXIT(rc=$rc) $(date "+%F %T") - 900s to auto-shutdown"; sleep 900; shutdown -h now' EXIT
fi

echo "================ SUITE B HOLDOUT START (STEP=$STEP AUTO_SHUTDOWN=$AUTO_SHUTDOWN) $(date '+%F %T') ================"

if [ "$STEP" = "all" ] || [ "$STEP" = "prep" ]; then
  echo "--- [Suite B Step 1] Build Holdout Split (if missing), Download Scenes, Attach Exact GT ---"
  if [ ! -f "$HOLDOUT_ANNO" ]; then
    "$PY" -u "$CLOUD_DIR/build_scanrefer_holdout.py" \
      --dev_anno "$DEV_ANNO" \
      --scanrefer_val "$SCANREF_VAL_RAW" \
      --out_anno "$HOLDOUT_ANNO" \
      --out_scenes "${CLOUD_DIR}/holdout_data/scenes_holdout_250.txt" \
      --download
  fi
  "$PY" -u "$CLOUD_DIR/download_scenes_bulk.py" \
    --anno "$HOLDOUT_ANNO" \
    --out_root "/root/autodl-tmp"
  "$PY" -u "$CLOUD_DIR/build_scanrefer_holdout.py" \
    --dev_anno "$DEV_ANNO" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --out_anno "$HOLDOUT_ANNO" \
    --attach_gt_only
fi

if [ "$STEP" = "all" ] || [ "$STEP" = "e2e" ]; then
  echo "--- [Suite B Step 2] Run Frozen E2E-v6.3 on Scene-Disjoint Holdout ---"
  TAB_THINKING=1 TAB_IMG_MAX_SIDE=1024 TAB_API_MAX_TOKENS=4096 TAB_GEN_TEMPERATURE=0 \
  "$PY" -u "$CLOUD_DIR/e2e_harness_eval.py" \
    --anno "$HOLDOUT_ANNO" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --frames_dir "/root/autodl-tmp/scannet-frames" \
    --sam_path "/root/autodl-tmp/models/sam3" \
    --model "$MODEL" \
    --only_idx "$ONLY_IDX" \
    --out "$E2E_OUT" \
    --img_dir "$E2E_IMG" \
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

if [ "$STEP" = "all" ] || [ "$STEP" = "base" ]; then
  echo "--- [Suite B Step 3] Run Matched TAB-Base on Same Holdout Split ---"
  (
    cd "$TAB_DIR" || exit 1
    TAB_THINKING=0 TAB_IMG_MAX_SIDE=800 TAB_API_MAX_TOKENS=2048 TAB_GEN_TEMPERATURE=0 \
    "$PY" -u "$CLOUD_DIR/run_benchmark.py" \
      --anno "$HOLDOUT_ANNO" \
      --scannet_video_path "/root/autodl-tmp/scannet-frames" \
      --scannet_info_path "/root/autodl-tmp/scannet-dataset" \
      --sam_path "/root/autodl-tmp/models/sam3" \
      --client_id "$MODEL" \
      --device "cuda:0" \
      --cache_dir "/root/autodl-tmp/eval_workspace_holdout" \
      --out_dir "$BASE_OUT_DIR" \
      --only_idx "$ONLY_IDX"
  )
fi

if [ "$STEP" = "all" ] || [ "$STEP" = "audit" ]; then
  echo "--- [Suite B Step 4] Statistical Audit (Strict Zero-Overlap Verified) ---"
  "$PY" -u "$CLOUD_DIR/audit_validation_suites.py" \
    --suite holdout \
    --anno "$HOLDOUT_ANNO" \
    --dev_anno "$DEV_ANNO" \
    --e2e_jsonl "$E2E_OUT" \
    --base_jsonl "${BASE_OUT_DIR}/results.jsonl" \
    --out "${SAVE_DIR}/summary_suite_b_holdout.txt"
fi

echo "SUITE_B_DONE"
