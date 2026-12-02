#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 实验 B4 完整消融套件（无卡模式 CPU 即可跑，共 3 组消融约 12-15 分钟，总 API 费约 ¥4）
#   1) B4-heading_bev : 第一人称 + 相机朝上 Heading-Up BEV
#   2) B4-table_only  : 第一人称 + 显式 3D 空间与高度/地标关系表
#   3) B4-full        : 第一人称 + Heading-Up BEV + 显式 3D 空间关系表（完整后端 Harness）
# 跑完后自动输出全部消融对比 + McNemar 检验并打包存盘，等待 90 秒后自动关机
# ==============================================================================
PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
RES250="${RES250:-/root/autodl-tmp/results_full250/results.jsonl}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export SCENE_DIR="${SCENE_DIR:-/root/autodl-tmp/scannet-dataset}"
export FRAMES_DIR="${FRAMES_DIR:-/root/autodl-tmp/scannet-frames}"
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n ')"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export RC_MODEL="${RC_MODEL:-api:qwen3.5-35b-a3b}"
export TAB_THINKING=0
export TAB_IMG_MAX_SIDE=800
export TAB_API_MAX_TOKENS=1536
export TAB_GEN_TEMPERATURE=0

SAVE_DIR="/root/autodl-tmp/b4_results"
mkdir -p "$SAVE_DIR"

echo "================ B4 ABLATION START $(date '+%F %T') ================"
IDX_FAIL=$($PY -c "
import json
rows = [json.loads(l) for l in open('$RES250', encoding='utf-8') if l.strip()]
idxs = sorted(r['idx'] for r in rows if r.get('type')=='multiple' and float(r.get('iou',0))==0.0)
print(','.join(map(str, idxs)))
")

for MODE in full heading_bev table_only; do
  echo "=== Running B4_MODE=$MODE $(date '+%T') ==="
  B4_MODE="$MODE" \
  B4_OUT="$SAVE_DIR/results_b4_${MODE}_54.jsonl" \
  B4_IMGDIR="$SAVE_DIR/imgs_${MODE}" \
    $PY -u "$CLOUD_DIR/gt_b4_harness.py" "$IDX_FAIL" "$ANNO"
  echo "--- Summary vs B2-v2 ($MODE) ---"
  $PY -u "$CLOUD_DIR/analyze_b3.py" "/root/rb/results_full_v2_54.jsonl" "$SAVE_DIR/results_b4_${MODE}_54.jsonl" \
    | tee "$SAVE_DIR/summary_${MODE}.txt"
done

tar czf "$SAVE_DIR/b4_bundle.tgz" -C "$SAVE_DIR" \
  results_b4_full_54.jsonl results_b4_heading_bev_54.jsonl results_b4_table_only_54.jsonl \
  summary_full.txt summary_heading_bev.txt summary_table_only.txt \
  imgs_full 2>/dev/null || true

echo "================ B4 ABLATION ALL DONE $(date '+%F %T') ================"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "[b4] 90 秒后自动关机停计费..."
  sleep 90
  shutdown -h now
fi
