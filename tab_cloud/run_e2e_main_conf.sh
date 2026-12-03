#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 主会端到端无 GT 评测一键脚本（AutoDL RTX 3090）
# 前端：SAM3 24帧 + 视角共识 3D 实例聚类 + 纯 RGB-D 点云融合（零 GT 网格、零 GT 类别）
# 后端：Heading-Up BEV + 双向 3D 空间与开放地标表 + 思考模式 VLM（B6）
#
# 用法：
#   STAGE=54  bash /root/run_e2e_main_conf.sh   # 阶段 1：54 条零分难例端到端救回测试（~15 分钟）
#   STAGE=250 bash /root/run_e2e_main_conf.sh   # 阶段 2：ScanRefer 250 全量端到端主表（支持断点续跑）
# ==============================================================================
PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
RES250="${RES250:-/root/autodl-tmp/results_full250/results.jsonl}"
STAGE="${STAGE:-54}"
TAG="${TAG:-v2}"
MAX_CLUSTERS="${MAX_CLUSTERS:-14}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n ')"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=1
export TAB_IMG_MAX_SIDE=800
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0

SAVE_DIR="/root/autodl-tmp/e2e_results"
mkdir -p "$SAVE_DIR"

echo "================ E2E MAIN CONF START (STAGE=$STAGE MODEL=$MODEL) $(date '+%F %T') ================"

if [ "$STAGE" = "54" ]; then
  IDX_ARG=$($PY -c "
import json
rows = [json.loads(l) for l in open('$RES250', encoding='utf-8') if l.strip()]
idxs = sorted(r['idx'] for r in rows if r.get('type')=='multiple' and float(r.get('iou',0))==0.0)
print(','.join(map(str, idxs)))
")
  OUT_FILE="$SAVE_DIR/results_e2e_fail54_${TAG}.jsonl"
else
  IDX_ARG=""
  OUT_FILE="$SAVE_DIR/results_e2e_full250_${TAG}.jsonl"
fi

$PY -u "$CLOUD_DIR/e2e_harness_eval.py" \
  --anno "$ANNO" \
  --scene_dir "/root/autodl-tmp/scannet-dataset" \
  --frames_dir "/root/autodl-tmp/scannet-frames" \
  --sam_path "/root/autodl-tmp/models/sam3" \
  --model "$MODEL" \
  --only_idx "$IDX_ARG" \
  --out "$OUT_FILE" \
  --img_dir "$SAVE_DIR/imgs_${STAGE}_${TAG}" \
  --k_frames 24 \
  --thresh 0.45 \
  --tau_vc 0.55 \
  --max_clusters "$MAX_CLUSTERS"

echo "=== E2E 汇总指标 ($OUT_FILE) ==="
$PY - "$OUT_FILE" <<'PYEOF' | tee "$SAVE_DIR/summary_e2e_${STAGE}.txt"
import json, sys, numpy as np
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
n = len(rows)
if n == 0:
    print("无数据"); raise SystemExit
p_iou = [float(r.get('pred_iou', 0.0)) for r in rows]
o_iou = [float(r.get('oracle_iou', 0.0)) for r in rows]
print(f"样本数={n}")
print(f"端到端预测 : 平均IoU={np.mean(p_iou):.4f} | acc@0.25={sum(x>=0.25 for x in p_iou)/n*100:.1f}% | acc@0.5={sum(x>=0.5 for x in p_iou)/n*100:.1f}% ({sum(x>=0.5 for x in p_iou)}/{n})")
print(f"前端聚类神谕: 平均IoU={np.mean(o_iou):.4f} | acc@0.25={sum(x>=0.25 for x in o_iou)/n*100:.1f}% | acc@0.5={sum(x>=0.5 for x in o_iou)/n*100:.1f}% ({sum(x>=0.5 for x in o_iou)}/{n})")
for t in ('unique', 'multiple'):
    sub = [r for r in rows if r.get('type') == t]
    if sub:
        pi = [float(r.get('pred_iou', 0.0)) for r in sub]
        print(f"  [{t:8s} n={len(sub):3d}] IoU={np.mean(pi):.4f} | acc@0.25={sum(x>=0.25 for x in pi)/len(sub)*100:.1f}% | acc@0.5={sum(x>=0.5 for x in pi)/len(sub)*100:.1f}%")
PYEOF

tar czf "$SAVE_DIR/e2e_bundle_${STAGE}.tgz" -C "$SAVE_DIR" "$(basename "$OUT_FILE")" "summary_e2e_${STAGE}.txt" "imgs_${STAGE}" 2>/dev/null || true
echo "================ E2E MAIN CONF DONE $(date '+%F %T') ================"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "[e2e] 90 秒后自动关机停计费..."
  sleep 90
  shutdown -h now
fi
