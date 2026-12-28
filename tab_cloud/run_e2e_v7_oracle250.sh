#!/usr/bin/env bash
set -euo pipefail

# Stage 1: E2E-v7 Oracle-Only Zero-API Verification & Lossless Pool Dump on Dev-250 (~25 min GPU, $0 API!)
PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
CACHED_PARSE="${CACHED_PARSE:-${CLOUD_DIR}/cached_parse_dev250_v2.jsonl}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
ONLY_IDX="${ONLY_IDX:-}"

SAVE_DIR="/root/autodl-tmp/e2e_results"
OUT_FILE="${OUT_FILE:-${SAVE_DIR}/results_e2e_v7_oracle250.jsonl}"
POOL_DIR="${POOL_DIR:-${SAVE_DIR}/v7_pool_dev250}"
IMG_DIR="${IMG_DIR:-${SAVE_DIR}/imgs_v7_oracle250}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export OUR_METHOD_DIR="${OUR_METHOD_DIR:-/root/autodl-tmp/our_method}"
export PYTHONPATH="$(dirname "$OUR_METHOD_DIR"):${TAB_DIR}:${CLOUD_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

mkdir -p "$SAVE_DIR" "$IMG_DIR" "$POOL_DIR"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  trap 'rc=$?; echo "[v7_ora] EXIT(rc=$rc) $(date "+%F %T") - 900s to auto-shutdown"; sleep 900; shutdown -h now' EXIT
fi

echo "================ E2E-v7 STAGE 1 ORACLE-ONLY + POOL DUMP START ($(date '+%F %T')) ================"

"$PY" -u "$CLOUD_DIR/e2e_harness_eval.py" \
  --anno "$ANNO" \
  --scene_dir "/root/autodl-tmp/scannet-dataset" \
  --frames_dir "/root/autodl-tmp/scannet-frames" \
  --sam_path "/root/autodl-tmp/models/sam3" \
  --cached_parse "$CACHED_PARSE" \
  --oracle_only \
  --require_zero_api \
  --dump_pool_dir "$POOL_DIR" \
  --only_idx "$ONLY_IDX" \
  --out "$OUT_FILE" \
  --img_dir "$IMG_DIR" \
  --k_frames 24 \
  --expand_extra_frames 12 \
  --m2_trigger_max_base 6 \
  --m2_max_add 3 \
  --m2_min_score 0.50 \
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
  --subtype_broad_union \
  --soft_tier_thresh 0.25 \
  --soft_tier_trigger_max_base 8 \
  --soft_tier_min_frames 2 \
  --soft_tier_mv_min_score 0.28 \
  --soft_tier_min_score 0.38 \
  --soft_tier_max_add 3 \
  --v7_anchor_zoom_frames 8 \
  --v7_anchor_zoom_radius 2.5 \
  --v7_fg_ranker \
  --v7_fg_base_keep 4 \
  --v7_fg_mmr_slots 2 \
  --v7_fg_mmr_lambda 0.10

echo "=== E2E-v7 Stage 1 Oracle Gate Summary ==="
"$PY" -c "
import json, collections
rows = [json.loads(l) for l in open('$OUT_FILE', encoding='utf-8') if l.strip()]
n = len(rows)
p50 = sum(1 for r in rows if (r.get('primary_oracle_iou') or 0) >= 0.5)
r50 = sum(1 for r in rows if (r.get('raw_oracle_iou') or 0) >= 0.5)
k50 = sum(1 for r in rows if (r.get('oracle_iou') or 0) >= 0.5)
avg_c = sum(int(r.get('n_clusters') or 0) for r in rows) / max(n, 1)
push4 = sum(1 for r in rows if int(r.get('n_primary_clusters') or 0) <= 4 and int(r.get('n_clusters') or 0) >= 5)
src = collections.Counter(r.get('best_oracle_source', 'none') for r in rows if (r.get('oracle_iou') or 0) >= 0.5)
print(f'n={n} | primary_ora@0.5={p50} ({p50/max(n,1)*100:.2f}%) | raw_ora@0.5={r50} ({r50/max(n,1)*100:.2f}%) | kept_ora@0.5={k50} ({k50/max(n,1)*100:.2f}%)')
print(f'avg_n_clusters={avg_c:.2f} | n_pushed_over_4={push4} | best_oracle_source_on_hits={dict(src)}')
"

echo "E2E_V7_ORACLE250_DONE"
