#!/usr/bin/env bash
set -euo pipefail

# FULL SPARF-3D v2.1 (M4+B1-B5) on Split-V (Locked-Val-300, ZERO hyperparameter tuning!)
# Failure-safe AUTO_SHUTDOWN=1 trap ensures billing stops even on unexpected exit.

PY=/root/autodl-tmp/tabenv/bin/python
TAB_DIR=/root/autodl-tmp/tab-agent
CLOUD_DIR=/root/autodl-tmp/tab_cloud
OUT_DIR=/root/autodl-tmp/e2e_results
OUT_JSONL="${OUT_DIR}/results_sparf3d_v2_locked_val_300.jsonl"
IMG_DIR="${OUT_DIR}/imgs_sparf3d_v2_locked_val_300"
LOG_FILE="${OUT_DIR}/run_sparf3d_v2_locked_val_300.log"
USAGE_LOG="${OUT_DIR}/usage_sparf3d_v2_locked_val_300.jsonl"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export DASHSCOPE_BASE_URL="https://tokendance.space/gateway/v1"
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n')"
export TAB_THINKING=1
export TAB_THINKING_BUDGET=1024
export TAB_API_MAX_TOKENS=1536
export TAB_IMG_MAX_SIDE=1280
export TAB_GEN_TEMPERATURE=0
export TAB_USAGE_LOG="${USAGE_LOG}"

export PYTHONPATH="${TAB_DIR}:${CLOUD_DIR}"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${OUT_DIR}" "${IMG_DIR}"

cleanup_shutdown() {
  local rc=$?
  echo "[sparf3d_val300] EXIT rc=${rc} at $(date '+%F %T')" | tee -a "${LOG_FILE}"
  if [ "${AUTO_SHUTDOWN}" = "1" ]; then
    echo "[sparf3d_val300] AUTO_SHUTDOWN=1 -> shutting down in 600s" | tee -a "${LOG_FILE}"
    sleep 600
    sync
    shutdown -h now
  fi
}
trap cleanup_shutdown EXIT

echo "[sparf3d_val300] START $(date '+%F %T') | arch=sparf3d_v2.1 | split=Locked-Val-300 | model=api:qwen3.5-35b-a3b | budget=${TAB_THINKING_BUDGET}" | tee -a "${LOG_FILE}"

"${PY}" -u "${CLOUD_DIR}/e2e_harness_eval.py" \
  --arch sparf3d \
  --profile_stages \
  --model api:qwen3.5-35b-a3b \
  --anno "${CLOUD_DIR}/holdout_data/scanrefer_locked_val_300.json" \
  --scene_dir /root/autodl-tmp/scannet-dataset \
  --frames_dir /root/autodl-tmp/scannet-frames \
  --sam_path /root/autodl-tmp/models/sam3 \
  --k_frames 24 \
  --anchor_frames 12 \
  --sparf_top_m 5 \
  --sparf_soft_thresh 0.22 \
  --sparf_seed_thresh 0.42 \
  --sparf_support_thresh 0.22 \
  --sparf_tau_fine 0.55 \
  --sparf_nms_iou 0.45 \
  --sparf_ext_min_gain 0.035 \
  --sparf_pass2_mode binary_v1 \
  --sparf_k_zoom 8 \
  --out "${OUT_JSONL}" \
  --img_dir "${IMG_DIR}" \
  2>&1 | tee -a "${LOG_FILE}"

echo "[sparf3d_val300] SPARF3D_LOCKED_VAL_300_DONE $(date '+%F %T')" | tee -a "${LOG_FILE}"
