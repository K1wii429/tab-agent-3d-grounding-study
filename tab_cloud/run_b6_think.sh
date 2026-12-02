#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 实验 B6：B4-full（双图 Heading-Up BEV + 双向排名 3D 空间表）+ 深度思考模式
#   1) B6a: qwen3.5-35b-a3b (TAB_THINKING=1) — 同模型验证思考模式收益
#   2) B6b: qwen3.5-plus    (TAB_THINKING=1) — 旗舰多模态思考模型在 Harness 下的上限
# ==============================================================================
PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
RES250="${RES250:-/root/autodl-tmp/results_full250/results.jsonl}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export SCENE_DIR="${SCENE_DIR:-/root/autodl-tmp/scannet-dataset}"
export FRAMES_DIR="${FRAMES_DIR:-/root/autodl-tmp/scannet-frames}"
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n ')"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=1
export TAB_IMG_MAX_SIDE=800
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0
export B4_MODE="full"

SAVE_DIR="/root/autodl-tmp/b6_results"
mkdir -p "$SAVE_DIR"

echo "================ B6 THINKING HARNESS START $(date '+%F %T') ================"
IDX_FAIL=$($PY -c "
import json
rows = [json.loads(l) for l in open('$RES250', encoding='utf-8') if l.strip()]
idxs = sorted(r['idx'] for r in rows if r.get('type')=='multiple' and float(r.get('iou',0))==0.0)
print(','.join(map(str, idxs)))
")

echo "=== 1) B6a: B4-full + Thinking (qwen3.5-35b-a3b) $(date '+%T') ==="
RC_MODEL="api:qwen3.5-35b-a3b" \
B4_OUT="$SAVE_DIR/results_b6_a3b_think_54.jsonl" \
B4_IMGDIR="$SAVE_DIR/imgs_a3b" \
  $PY -u "$CLOUD_DIR/gt_b4_harness.py" "$IDX_FAIL" "$ANNO"
$PY -u "$CLOUD_DIR/analyze_b3.py" "/root/rb/results_full_v2_54.jsonl" "$SAVE_DIR/results_b6_a3b_think_54.jsonl" \
  | tee "$SAVE_DIR/summary_b6_a3b_think.txt"

echo "=== 2) B6b: B4-full + Thinking (qwen3.5-plus) $(date '+%T') ==="
RC_MODEL="api:qwen3.5-plus" \
B4_OUT="$SAVE_DIR/results_b6_q35plus_think_54.jsonl" \
B4_IMGDIR="$SAVE_DIR/imgs_q35plus" \
  $PY -u "$CLOUD_DIR/gt_b4_harness.py" "$IDX_FAIL" "$ANNO"
$PY -u "$CLOUD_DIR/analyze_b3.py" "/root/rb/results_full_v2_54.jsonl" "$SAVE_DIR/results_b6_q35plus_think_54.jsonl" \
  | tee "$SAVE_DIR/summary_b6_q35plus_think.txt"

tar czf "$SAVE_DIR/b6_bundle.tgz" -C "$SAVE_DIR" \
  results_b6_a3b_think_54.jsonl results_b6_q35plus_think_54.jsonl \
  summary_b6_a3b_think.txt summary_b6_q35plus_think.txt 2>/dev/null || true

echo "================ B6 THINKING HARNESS ALL DONE $(date '+%F %T') ================"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  sleep 90
  shutdown -h now
fi
