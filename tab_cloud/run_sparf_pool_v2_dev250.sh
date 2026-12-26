#!/usr/bin/env bash
set -euo pipefail

# Stage E: Full Dev-250 sparf_pool_v2 Export (STRICT ZERO API, --require_zero_api, rescue_policy=frozen_pre_vlm)
# Run ONLY after Stage D pilot16 parity & disk footprint gate passes!

PY=/root/autodl-tmp/tabenv/bin/python
TAB_DIR=/root/autodl-tmp/tab-agent
CLOUD_DIR=/root/autodl-tmp/tab_cloud
OUT_DIR=/root/autodl-tmp/e2e_results
POOL_DIR="${OUT_DIR}/sparf_pool_v2_dev250"
OUT_JSONL="${OUT_DIR}/pool_v2_dev250_meta.jsonl"
IMG_DIR="${OUT_DIR}/imgs_pool_v2_dev250"
LOG_FILE="${OUT_DIR}/run_sparf_pool_v2_dev250.log"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export PYTHONPATH="${TAB_DIR}:${CLOUD_DIR}"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${OUT_DIR}" "${POOL_DIR}" "${IMG_DIR}"

cleanup_shutdown() {
  local rc=$?
  echo "[pool_v2_dev250] EXIT rc=${rc} at $(date '+%F %T')" | tee -a "${LOG_FILE}"
  if [ "${AUTO_SHUTDOWN}" = "1" ]; then
    echo "[pool_v2_dev250] AUTO_SHUTDOWN=1 -> shutting down in 600s" | tee -a "${LOG_FILE}"
    sleep 600
    sync
    shutdown -h now
  fi
}
trap cleanup_shutdown EXIT

echo "[pool_v2_dev250] START $(date '+%F %T') | schema=sparf_pool_v2 | split=Dev-250" | tee -a "${LOG_FILE}"

"${PY}" -u "${CLOUD_DIR}/e2e_harness_eval.py" \
  --arch sparf3d \
  --dump_pool_only \
  --require_zero_api \
  --profile_stages \
  --anno /root/anno_250_with_gt.json \
  --scene_dir /root/autodl-tmp/scannet-dataset \
  --frames_dir /root/autodl-tmp/scannet-frames \
  --sam_path /root/autodl-tmp/models/sam3 \
  --cached_parse "${CLOUD_DIR}/holdout_data/cached_parse_dev250_v2.jsonl" \
  --k_frames 24 \
  --anchor_frames 12 \
  --sparf_top_m 5 \
  --sparf_soft_thresh 0.22 \
  --sparf_seed_thresh 0.42 \
  --sparf_support_thresh 0.22 \
  --sparf_tau_fine 0.55 \
  --sparf_nms_iou 0.45 \
  --sparf_ext_min_gain 0.035 \
  --sparf_k_zoom 8 \
  --dump_pool_dir "${POOL_DIR}" \
  --out "${OUT_JSONL}" \
  --img_dir "${IMG_DIR}" \
  2>&1 | tee -a "${LOG_FILE}"

du -sh "${POOL_DIR}" | tee -a "${LOG_FILE}"
echo "[pool_v2_dev250] SPARF_POOL_V2_DEV250_DONE $(date '+%F %T')" | tee -a "${LOG_FILE}"
