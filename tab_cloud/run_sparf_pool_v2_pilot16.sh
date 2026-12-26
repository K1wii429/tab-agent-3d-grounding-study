#!/usr/bin/env bash
set -euo pipefail

# Stage D Pilot: 16-Query Real-GPU sparf_pool_v2 Export (STRICT ZERO API, --require_zero_api)
# Covers dense rooms, empty explicit_anchors, directional queries, dual-extent candidates, and sparse zoom.

PY=/root/autodl-tmp/tabenv/bin/python
TAB_DIR=/root/autodl-tmp/tab-agent
CLOUD_DIR=/root/autodl-tmp/tab_cloud
OUT_DIR=/root/autodl-tmp/e2e_results
POOL_DIR="${OUT_DIR}/sparf_pool_v2_pilot16"
OUT_JSONL="${OUT_DIR}/pool_v2_pilot16_meta.jsonl"
IMG_DIR="${OUT_DIR}/imgs_pool_v2_pilot16"
LOG_FILE="${OUT_DIR}/run_sparf_pool_v2_pilot16.log"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

PILOT16_IDS="0,1,7,9,10,11,26,32,42,68,70,94,137,161,176,240"

export PYTHONPATH="${TAB_DIR}:${CLOUD_DIR}"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${OUT_DIR}" "${POOL_DIR}" "${IMG_DIR}"

cleanup_shutdown() {
  local rc=$?
  echo "[pool_v2_pilot16] EXIT rc=${rc} at $(date '+%F %T')" | tee -a "${LOG_FILE}"
  if [ "${AUTO_SHUTDOWN}" = "1" ]; then
    echo "[pool_v2_pilot16] AUTO_SHUTDOWN=1 -> shutting down in 300s" | tee -a "${LOG_FILE}"
    sleep 300
    sync
    shutdown -h now
  fi
}
trap cleanup_shutdown EXIT

echo "[pool_v2_pilot16] START $(date '+%F %T') | schema=sparf_pool_v2 | ids=${PILOT16_IDS}" | tee "${LOG_FILE}"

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
  --only_idx "${PILOT16_IDS}" \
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
echo "[pool_v2_pilot16] SPARF_POOL_V2_PILOT16_DONE $(date '+%F %T')" | tee -a "${LOG_FILE}"
