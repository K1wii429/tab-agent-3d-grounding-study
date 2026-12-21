#!/usr/bin/env bash
set -euo pipefail

PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export PYTHONUNBUFFERED=1
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
ONLY_IDX="${ONLY_IDX:-}"
case "$AUTO_SHUTDOWN" in
  1) trap 'rc=$?; echo "EXIT(rc=$rc) - 900s to auto-shutdown"; sleep 900; shutdown -h now' EXIT ;;
  0) ;;
  *) echo "AUTO_SHUTDOWN must be 0 or 1" >&2; exit 2 ;;
esac

ANNO="${ANNO:-/root/anno_250_with_gt.json}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
SAVE_DIR="${OUT_DIR:-/root/autodl-tmp/e2e_results/r1_confound_nothink640}"

export TAB_THINKING=0
export TAB_IMG_MAX_SIDE=640
export TAB_API_MAX_TOKENS=1024
export TAB_GEN_TEMPERATURE=0
export TAB_FORCE_MULTI_IMAGE=1
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export DASHSCOPE_API_KEY="$(tr -d '\r\n ' < /root/relay_key)"
[[ -n "$DASHSCOPE_API_KEY" ]] || { echo "Missing relay key" >&2; exit 2; }

echo "=== R1 confound check | v6.3 algorithms | TAB-Base inference ==="
if [[ -n "$ONLY_IDX" ]]; then
  SAVE_DIR="$SAVE_DIR/smoke"
fi
mkdir -p "$SAVE_DIR/imgs"
echo "model=$MODEL idx=${ONLY_IDX:-all} thinking=$TAB_THINKING max_side=$TAB_IMG_MAX_SIDE max_tokens=$TAB_API_MAX_TOKENS temperature=$TAB_GEN_TEMPERATURE multi_image=$TAB_FORCE_MULTI_IMAGE profile_stages=1 out=$SAVE_DIR auto_shutdown=$AUTO_SHUTDOWN"

"$PY" -u "$CLOUD_DIR/e2e_harness_eval.py" \
  --anno "$ANNO" \
  --scene_dir "/root/autodl-tmp/scannet-dataset" \
  --frames_dir "/root/autodl-tmp/scannet-frames" \
  --sam_path "/root/autodl-tmp/models/sam3" \
  --model "$MODEL" \
  --only_idx "$ONLY_IDX" \
  --out "$SAVE_DIR/results.jsonl" \
  --img_dir "$SAVE_DIR/imgs" \
  --profile_stages \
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

echo "R1_CONFOUND_DONE"
