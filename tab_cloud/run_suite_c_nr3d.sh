#!/usr/bin/env bash
set -euo pipefail

PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
DEV_ANNO="${DEV_ANNO:-/root/anno_250_with_gt.json}"
NR3D_RAW="${NR3D_RAW:-${CLOUD_DIR}/data_nr3d/nr3d_val_250_refined.json}"
NR3D_GT="${NR3D_GT:-${CLOUD_DIR}/data_nr3d/nr3d_250_with_gt.json}"
OFFICIAL_NR3D="${OFFICIAL_NR3D:-/root/autodl-tmp/tab-agent/results/nr3d_results.json}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
STEP="${STEP:-all}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
ONLY_IDX="${ONLY_IDX:-}"

SAVE_DIR="/root/autodl-tmp/e2e_results/suite_c_nr3d"
E2E_OUT="${E2E_OUT:-${SAVE_DIR}/results_e2e_nr3d.jsonl}"
E2E_IMG="${E2E_IMG:-${SAVE_DIR}/imgs_e2e}"
BASE_OUT_DIR="${BASE_OUT_DIR:-${SAVE_DIR}/tab_base}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(tr -d '\r\n ' < /root/relay_key)"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_MASK_CACHE_DIR="${TAB_MASK_CACHE_DIR:-/root/autodl-tmp/mask_cache}"
export PYTHONUNBUFFERED=1

mkdir -p "$SAVE_DIR" "$E2E_IMG" "$BASE_OUT_DIR" "$TAB_MASK_CACHE_DIR"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  trap 'rc=$?; echo "[suite_c] EXIT(rc=$rc) $(date "+%F %T") - 900s to auto-shutdown"; sleep 900; shutdown -h now' EXIT
fi

echo "================ SUITE C NR3D START (STEP=$STEP AUTO_SHUTDOWN=$AUTO_SHUTDOWN) $(date '+%F %T') ================"

if [ "$STEP" = "all" ] || [ "$STEP" = "prep" ]; then
  echo "--- [Suite C Step 1] Download Missing 18 Nr3D Scenes & Build Complete 250 GT Manifest ---"
  "$PY" -u "$CLOUD_DIR/download_scenes_bulk.py" \
    --anno "$NR3D_RAW" \
    --out_root "/root/autodl-tmp"
  "$PY" -u "$CLOUD_DIR/prepare_nr3d_gt.py" \
    --nr3d_json "$NR3D_RAW" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --out "$NR3D_GT"
fi

if [ "$STEP" = "all" ] || [ "$STEP" = "e2e" ]; then
  echo "--- [Suite C Step 2] Run Frozen E2E-v6.3 on Nr3D (Strict Zero-Tuning) ---"
  TAB_THINKING=1 TAB_IMG_MAX_SIDE=1024 TAB_API_MAX_TOKENS=4096 TAB_GEN_TEMPERATURE=0 \
  "$PY" -u "$CLOUD_DIR/e2e_harness_eval.py" \
    --anno "$NR3D_GT" \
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
  echo "--- [Suite C Step 3] Run Matched TAB-Base on Nr3D ---"
  (
    cd "$TAB_DIR" || exit 1
    TAB_THINKING=0 TAB_IMG_MAX_SIDE=800 TAB_API_MAX_TOKENS=2048 TAB_GEN_TEMPERATURE=0 \
    "$PY" -u "$CLOUD_DIR/run_benchmark.py" \
      --anno "$NR3D_GT" \
      --scannet_video_path "/root/autodl-tmp/scannet-frames" \
      --scannet_info_path "/root/autodl-tmp/scannet-dataset" \
      --sam_path "/root/autodl-tmp/models/sam3" \
      --client_id "$MODEL" \
      --device "cuda:0" \
      --cache_dir "/root/autodl-tmp/eval_workspace_nr3d" \
      --out_dir "$BASE_OUT_DIR" \
      --only_idx "$ONLY_IDX"
  )
fi

if [ "$STEP" = "all" ] || [ "$STEP" = "audit" ]; then
  echo "--- [Suite C Step 4] Dual-Protocol Audit (ReferIt3D Official Match + 3D IoU) ---"
  "$PY" -u "$CLOUD_DIR/audit_validation_suites.py" \
    --suite nr3d \
    --nr3d_gt "$NR3D_GT" \
    --nr3d_raw "$NR3D_RAW" \
    --dev_anno "$DEV_ANNO" \
    --official_json "$OFFICIAL_NR3D" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --e2e_jsonl "$E2E_OUT" \
    --base_jsonl "${BASE_OUT_DIR}/results.jsonl" \
    --out "${SAVE_DIR}/summary_suite_c_nr3d.txt"
fi

echo "SUITE_C_DONE"
