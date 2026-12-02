#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 实验 B3：EmbodiedBrain BEV 视觉 Harness 验证（无需 GPU，无卡模式开机即可跑，~5 分钟）
# 跑完后自动将结果与前 5 条双图样例持久化到 /root/autodl-tmp/b3_results 并可选自动关机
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
export TAB_API_MAX_TOKENS=1024
export TAB_GEN_TEMPERATURE=0

SAVE_DIR="/root/autodl-tmp/b3_results"
mkdir -p "$SAVE_DIR" /root/rb
export B3_OUT="$SAVE_DIR/results_b3_bev_54.jsonl"
export B3_IMGDIR="$SAVE_DIR/imgs"

echo "================ B3 BEV HARNESS START $(date '+%F %T') ================"
IDX_FAIL=$($PY -c "
import json
rows = [json.loads(l) for l in open('$RES250', encoding='utf-8') if l.strip()]
idxs = sorted(r['idx'] for r in rows if r.get('type')=='multiple' and float(r.get('iou',0))==0.0)
print(','.join(map(str, idxs)))
")

$PY -u "$CLOUD_DIR/gt_bev_pick.py" "$IDX_FAIL" "$ANNO"
echo "=== B3 vs B2-v2 配对检验 ==="
$PY -u "$CLOUD_DIR/analyze_b3.py" "/root/rb/results_full_v2_54.jsonl" "$B3_OUT" | tee "$SAVE_DIR/b3_summary.txt"

tar czf "$SAVE_DIR/b3_bundle.tgz" -C "$SAVE_DIR" results_b3_bev_54.jsonl b3_summary.txt imgs 2>/dev/null || true
echo "================ B3 BEV HARNESS DONE $(date '+%F %T') ================"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "[b3] 90 秒后自动关机停计费..."
  sleep 90
  shutdown -h now
fi
