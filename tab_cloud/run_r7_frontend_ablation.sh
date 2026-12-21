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

MODE="${MODE:-components}"
CACHED_PARSE="${CACHED_PARSE:-}"
SAVE_DIR="${OUT_DIR:-/root/autodl-tmp/e2e_results/r7_frontend_ablation}"
case "$MODE" in
  components) options=(--k_frames 24) ;;
  k_scale) options=(--k_frames_list 12,24,48) ;;
  *) echo "Unknown MODE=$MODE" >&2; exit 2 ;;
esac
if [[ -n "$CACHED_PARSE" ]]; then
  options+=(--cached_parse "$CACHED_PARSE")
else
  options+=(--oracle_only)
fi

echo "=== R7 | mode=$MODE VLM=off idx=${ONLY_IDX:-all} auto_shutdown=$AUTO_SHUTDOWN ==="
"$PY" -u "$CLOUD_DIR/run_r7_frontend_ablation.py" \
  --anno "${ANNO:-/root/anno_250_with_gt.json}" \
  --mode "$MODE" --only_idx "$ONLY_IDX" --out_dir "$SAVE_DIR" "${options[@]}"

echo "R7_ABLATION_DONE"
