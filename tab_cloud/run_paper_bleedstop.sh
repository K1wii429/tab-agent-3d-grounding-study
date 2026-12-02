#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# TAB-Agent 论文“止血”实验一键执行脚本（AutoDL 3090）
#   Step 1: 50 条成功 multiple 对照组帧统计（零 API 费，~5 分钟 GPU）
#   Step 2: 修正坐标系与标签后的 B2 全量 54 条（~¥15 API，~10 分钟）
#   Step 3: 修正坐标系后的 Hybrid 视频追踪（前 20 条零分样本，零 API 费，~15 分钟 GPU）
#   Step 4: 汇总统计检验并写入 /root/bleedstop_summary.txt
# ==============================================================================

PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
RES250="${RES250:-/root/autodl-tmp/results_full250/results.jsonl}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export SCENE_DIR="${SCENE_DIR:-/root/autodl-tmp/scannet-dataset}"
export FRAMES_DIR="${FRAMES_DIR:-/root/autodl-tmp/scannet-frames}"
export SAM_PATH="${SAM_PATH:-/root/autodl-tmp/models/sam3}"
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n ')"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export RC_MODEL="${RC_MODEL:-api:qwen3.5-35b-a3b}"
export TAB_THINKING=0
export TAB_IMG_MAX_SIDE=800
export TAB_API_MAX_TOKENS=256
export TAB_GEN_TEMPERATURE=0

echo "================ BLEEDSTOP START $(date '+%F %T') ================"

IDX_FAIL=$($PY -c "
import json
rows = [json.loads(l) for l in open('$RES250', encoding='utf-8') if l.strip()]
idxs = sorted(r['idx'] for r in rows if r.get('type')=='multiple' and float(r.get('iou',0))==0.0)
print(','.join(map(str, idxs)))
")
IDX_SUCC50=$($PY -c "
import json, random
rows = [json.loads(l) for l in open('$RES250', encoding='utf-8') if l.strip()]
idxs = sorted(r['idx'] for r in rows if r.get('type')=='multiple' and float(r.get('iou',0))>0.0)
random.Random(42).shuffle(idxs)
print(','.join(map(str, sorted(idxs[:50]))))
")
IDX_HY20=$($PY -c "
idxs = [int(x) for x in '$IDX_FAIL'.split(',') if x]
print(','.join(map(str, idxs[:20])))
")

echo "[bleedstop] FAIL count: $(echo "$IDX_FAIL" | tr ',' '\n' | wc -l)"
echo "[bleedstop] SUCC50 count: $(echo "$IDX_SUCC50" | tr ',' '\n' | wc -l)"
echo "[bleedstop] HY20 count: $(echo "$IDX_HY20" | tr ',' '\n' | wc -l)"

echo "=== Step 1: 50 条成功 multiple 对照组（零 API 费） $(date '+%T') ==="
FE_OUT="/root/fe/frames_success50.jsonl" \
  $PY -u "$CLOUD_DIR/frame_stats.py" "$IDX_SUCC50"

echo "=== Step 2: 修正版 B2 全量 54 条（GT 实例 + 整帧标注） $(date '+%T') ==="
RC_OUT="/root/rb/results_full_v2_54.jsonl" \
RC_IMGDIR="/root/rb/full_v2" \
  $PY -u "$CLOUD_DIR/gt_fullframe_pick.py" "$IDX_FAIL" "$ANNO"

echo "=== Step 3: 修正坐标系后的 Hybrid 视频追踪（前 20 条零分样本，零 API 费） $(date '+%T') ==="
HY_OUTDIR="/root/hy_v2" \
  $PY -u "$CLOUD_DIR/hybrid_track.py" "$IDX_HY20"

echo "=== Step 4: 统计检验汇总 $(date '+%T') ==="
$PY -u "$CLOUD_DIR/analyze_bleedstop.py" "/root" | tee "/root/bleedstop_summary.txt"

echo "================ BLEEDSTOP ALL DONE $(date '+%F %T') ================"
