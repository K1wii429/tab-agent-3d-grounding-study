#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 实验 B5：双互补第一人称 + Heading-Up BEV + 双向排名 3D 空间表 + 结构化 CoT 排除
# 依次跑两个模型：
#   1) api:qwen3.5-35b-a3b （同模型直接对比 B2-v2 32.7% -> B3 40.4% -> B4 48.1%）
#   2) api:qwen3-vl-plus   （验证 3D Visual Harness 是否真正解锁更强 VLM）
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
export TAB_THINKING=0
export TAB_IMG_MAX_SIDE=800
export TAB_API_MAX_TOKENS=2048
export TAB_GEN_TEMPERATURE=0

SAVE_DIR="/root/autodl-tmp/b5_results"
mkdir -p "$SAVE_DIR"

echo "================ B5 UPGRADE START $(date '+%F %T') ================"
IDX_FAIL=$($PY -c "
import json
rows = [json.loads(l) for l in open('$RES250', encoding='utf-8') if l.strip()]
idxs = sorted(r['idx'] for r in rows if r.get('type')=='multiple' and float(r.get('iou',0))==0.0)
print(','.join(map(str, idxs)))
")

echo "=== 1) B5 with qwen3.5-35b-a3b $(date '+%T') ==="
RC_MODEL="api:qwen3.5-35b-a3b" \
B5_OUT="$SAVE_DIR/results_b5_a3b_54.jsonl" \
B5_IMGDIR="$SAVE_DIR/imgs_a3b" \
  $PY -u "$CLOUD_DIR/gt_b5_harness.py" "$IDX_FAIL" "$ANNO"
$PY -u "$CLOUD_DIR/analyze_b3.py" "/root/rb/results_full_v2_54.jsonl" "$SAVE_DIR/results_b5_a3b_54.jsonl" \
  | tee "$SAVE_DIR/summary_b5_a3b.txt"

echo "=== 2) B5 with qwen3-vl-plus $(date '+%T') ==="
RC_MODEL="api:qwen3-vl-plus" \
B5_OUT="$SAVE_DIR/results_b5_vlplus_54.jsonl" \
B5_IMGDIR="$SAVE_DIR/imgs_vlplus" \
  $PY -u "$CLOUD_DIR/gt_b5_harness.py" "$IDX_FAIL" "$ANNO"
$PY -u "$CLOUD_DIR/analyze_b3.py" "/root/rb/results_full_v2_54.jsonl" "$SAVE_DIR/results_b5_vlplus_54.jsonl" \
  | tee "$SAVE_DIR/summary_b5_vlplus.txt"

tar czf "$SAVE_DIR/b5_bundle.tgz" -C "$SAVE_DIR" \
  results_b5_a3b_54.jsonl results_b5_vlplus_54.jsonl \
  summary_b5_a3b.txt summary_b5_vlplus.txt imgs_a3b 2>/dev/null || true

echo "================ B5 UPGRADE ALL DONE $(date '+%F %T') ================"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  sleep 90
  shutdown -h now
fi
