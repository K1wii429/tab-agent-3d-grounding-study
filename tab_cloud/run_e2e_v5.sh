#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 独立免训练端到端框架 v5.0 云端评测脚本（AutoDL RTX 3090，彻底脱离 TAB-Agent）
# 三大架构级突破：
#   Pillar 1: 3D 核心反投影全场景像素锁定高密度补全 + 局部 RGB-D 地面物理接地
#   Pillar 2: 后端真实匹配质量自检 + 16 宫格主动视觉救援
#   Pillar 3: 少样本语法主语锚定解析 + 强制多候选二轮 2 视角高清终审
#
# 用法：
#   STAGE=gate_a_core   bash /root/run_e2e_v5.sh   # 零 API 72 条隔离验证 Pillar 1 (~6 分钟)
#   STAGE=gate_b_rescue bash /root/run_e2e_v5.sh   # 15 条前端漏检隔离验证 Pillar 2 (~7 分钟)
#   STAGE=val50         bash /root/run_e2e_v5.sh   # 50 条无偏完整端到端 v5.0 验证
#   STAGE=250           bash /root/run_e2e_v5.sh   # ScanRefer 250 全量单挑评测（支持断点续跑）
# ==============================================================================
PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
V43_RES="${V43_RES:-/root/autodl-tmp/e2e_results/results_e2e_full250_v43.jsonl}"
V21_RES="${V21_RES:-/root/autodl-tmp/e2e_results/results_e2e_full250_v21.jsonl}"
TAB_RES="${TAB_RES:-/root/autodl-tmp/results_full250/results.jsonl}"
STAGE="${STAGE:-val50}"
TAG="${TAG:-v5}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

K_FRAMES="${K_FRAMES:-24}"
BASE_KEEP="${BASE_KEEP:-10}"
MAX_CLUSTERS="${MAX_CLUSTERS:-14}"
CORE_VIEWS="${CORE_VIEWS:-32}"
REFINE_THRESH="${REFINE_THRESH:-0.45}"
CACHED_PARSE="${CACHED_PARSE:-}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(tr -d '\r\n ' < /root/relay_key)"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=1
export TAB_IMG_MAX_SIDE=800
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0

SAVE_DIR="/root/autodl-tmp/e2e_results"
mkdir -p "$SAVE_DIR"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  trap 'rc=$?; echo "[v5] EXIT(rc=$rc) $(date "+%F %T") — 240 秒后自动关机停计费..."; sleep 240; shutdown -h now' EXIT
fi

echo "================ E2E v5.0 START (STAGE=$STAGE MODEL=$MODEL) $(date '+%F %T') ================"

if [ "$STAGE" = "gate_a_core" ]; then
  OUT_FILE="$SAVE_DIR/results_gate_a_core_${TAG}.jsonl"
  $PY -u "$CLOUD_DIR/eval_stage3_v5.py" \
    --v43 "$V43_RES" \
    --anno "$ANNO" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --frames_dir "/root/autodl-tmp/scannet-frames" \
    --sam_path "/root/autodl-tmp/models/sam3" \
    --out "$OUT_FILE" \
    --k_views "$CORE_VIEWS" \
    --thresh "$REFINE_THRESH" | tee "$SAVE_DIR/summary_gate_a_core_${TAG}.txt"
  echo "================ GATE A CORE DONE $(date '+%F %T') ================"
  exit 0
fi

if [ "$STAGE" = "gate_b_rescue" ]; then
  OUT_FILE="$SAVE_DIR/results_gate_b_rescue_${TAG}.jsonl"
  $PY -u "$CLOUD_DIR/eval_rescue_v5.py" \
    --v43 "$V43_RES" \
    --anno "$ANNO" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --frames_dir "/root/autodl-tmp/scannet-frames" \
    --sam_path "/root/autodl-tmp/models/sam3" \
    --model "$MODEL" \
    --out "$OUT_FILE" \
    --img_dir "$SAVE_DIR/imgs_gate_b_${TAG}" \
    --k_views "$CORE_VIEWS" | tee "$SAVE_DIR/summary_gate_b_rescue_${TAG}.txt"
  echo "================ GATE B RESCUE DONE $(date '+%F %T') ================"
  exit 0
fi

EXTRA_ARGS=()
if [ -n "$CACHED_PARSE" ]; then
  EXTRA_ARGS+=(--cached_parse "$CACHED_PARSE")
fi

if [ "$STAGE" = "val50" ]; then
  IDX_ARG=$($PY -c "print(','.join(map(str, range(0, 250, 5))))")
  OUT_FILE="$SAVE_DIR/results_e2e_val50_${TAG}.jsonl"
elif [ "$STAGE" = "custom" ]; then
  IDX_ARG="${ONLY_IDX:-}"
  OUT_FILE="$SAVE_DIR/results_e2e_custom_${TAG}.jsonl"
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
  --k_frames "$K_FRAMES" \
  --thresh 0.45 \
  --tau_vc 0.55 \
  --base_keep "$BASE_KEEP" \
  --max_clusters "$MAX_CLUSTERS" \
  --coarse_frames 0 \
  --fallback_coarse_frames 64 \
  --bbox_q_low 0.0 \
  --bbox_q_high 100.0 \
  --bbox_tail_jump 0.0 \
  --erode_mask_px 0 \
  --landmark_weight 0.75 \
  --anchor_frames 16 \
  --refine_views 12 \
  --refine_thresh "$REFINE_THRESH" \
  --core_views "$CORE_VIEWS" \
  --core_max_orig_frames "${CORE_MAX_ORIG_FRAMES:-5}" \
  --no_floor_ground \
  "${EXTRA_ARGS[@]}"

echo "=== E2E v5.0 汇总指标 ($OUT_FILE) ==="
$PY - "$OUT_FILE" "$V43_RES" "$V21_RES" "$TAB_RES" <<'PYEOF' | tee "$SAVE_DIR/summary_e2e_${STAGE}_${TAG}.txt"
import json, os, sys, numpy as np
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
v43_path, v21_path, tab_path = sys.argv[2], sys.argv[3], sys.argv[4]
n = len(rows)
if n == 0:
    print("无数据"); raise SystemExit

p_iou = [float(r.get('pred_iou', 0.0)) for r in rows]
pre_iou = [float(r.get('pred_iou_pre_refine', r.get('pred_iou', 0.0))) for r in rows]
core_iou = [float(r.get('pred_iou_core_only', r.get('pred_iou', 0.0))) for r in rows]
o_iou = [float(r.get('oracle_iou', 0.0)) for r in rows]
ro_iou = [float(r.get('raw_oracle_iou', r.get('oracle_iou', 0.0))) for r in rows]
print(f"样本数={n} | 平均耗时={np.mean([float(r.get('elapsed_s', 0.0)) for r in rows]):.1f}s")
print(f"精修前预测    : mIoU={np.mean(pre_iou):.4f} | @0.25={sum(x>=0.25 for x in pre_iou)/n*100:.1f}% ({sum(x>=0.25 for x in pre_iou)}/{n}) | @0.5={sum(x>=0.5 for x in pre_iou)/n*100:.1f}% ({sum(x>=0.5 for x in pre_iou)}/{n})")
print(f"核心补全(接前): mIoU={np.mean(core_iou):.4f} | @0.25={sum(x>=0.25 for x in core_iou)/n*100:.1f}% ({sum(x>=0.25 for x in core_iou)}/{n}) | @0.5={sum(x>=0.5 for x in core_iou)/n*100:.1f}% ({sum(x>=0.5 for x in core_iou)}/{n})")
print(f"最终端到端预测: mIoU={np.mean(p_iou):.4f} | @0.25={sum(x>=0.25 for x in p_iou)/n*100:.1f}% ({sum(x>=0.25 for x in p_iou)}/{n}) | @0.5={sum(x>=0.5 for x in p_iou)/n*100:.1f}% ({sum(x>=0.5 for x in p_iou)}/{n})")
print(f"前端排序神谕  : mIoU={np.mean(o_iou):.4f} | @0.25={sum(x>=0.25 for x in o_iou)/n*100:.1f}% ({sum(x>=0.25 for x in o_iou)}/{n}) | @0.5={sum(x>=0.5 for x in o_iou)/n*100:.1f}% ({sum(x>=0.5 for x in o_iou)}/{n})")
print(f"截断前原始神谕: mIoU={np.mean(ro_iou):.4f} | @0.25={sum(x>=0.25 for x in ro_iou)/n*100:.1f}% ({sum(x>=0.25 for x in ro_iou)}/{n}) | @0.5={sum(x>=0.5 for x in ro_iou)/n*100:.1f}% ({sum(x>=0.5 for x in ro_iou)}/{n})")

or_ok = [r for r in rows if float(r.get('oracle_iou', 0.0)) >= 0.5]
be_pre = sum(float(r.get('pred_iou_pre_refine', r.get('pred_iou', 0.0))) >= 0.5 for r in or_ok)
be_post = sum(float(r.get('pred_iou', 0.0)) >= 0.5 for r in or_ok)
print(f"后端条件准确率(Oracle>=0.5): 选对={be_pre}/{len(or_ok)} ({be_pre/max(len(or_ok),1)*100:.1f}%) | 后处理后={be_post}/{len(or_ok)} ({be_post/max(len(or_ok),1)*100:.1f}%)")
print(f"Pass2={sum(bool(r.get('two_pass_used')) for r in rows)}/{n} | TieBreak={sum(bool(r.get('tiebreak_used')) for r in rows)}/{n} | CoreRefine={sum(bool(r.get('core_refined')) for r in rows)}/{n} | FloorGround={sum(bool(r.get('floor_grounded')) for r in rows)}/{n} | Rescue={sum(bool(r.get('rescue_succeeded')) for r in rows)}/{sum(bool(r.get('rescue_triggered')) for r in rows)}")

for t in ('unique', 'multiple'):
    sub = [r for r in rows if r.get('type') == t]
    if sub:
        pi = [float(r.get('pred_iou', 0.0)) for r in sub]
        oi = [float(r.get('oracle_iou', 0.0)) for r in sub]
        print(f"  [{t:8s} n={len(sub):3d}] pred@0.5={sum(x>=0.5 for x in pi)/len(sub)*100:.1f}% | oracle@0.5={sum(x>=0.5 for x in oi)/len(sub)*100:.1f}%")

for tag_n, p_ref in (('v4.3', v43_path), ('v2.1', v21_path)):
    if os.path.exists(p_ref):
        rmap = {int(r['idx']): r for r in (json.loads(l) for l in open(p_ref, encoding='utf-8') if l.strip())}
        paired = [(rmap[int(r['idx'])], r) for r in rows if int(r['idx']) in rmap]
        if paired:
            ap = sum(float(a['pred_iou']) >= 0.5 for a, _ in paired)
            bp = sum(float(b['pred_iou']) >= 0.5 for _, b in paired)
            w = sum(float(a['pred_iou']) < 0.5 and float(b['pred_iou']) >= 0.5 for a, b in paired)
            lo = sum(float(a['pred_iou']) >= 0.5 and float(b['pred_iou']) < 0.5 for a, b in paired)
            print(f"配对对比 {tag_n} (n={len(paired)}): Pred@0.5 {ap}->{bp} ({(bp-ap)/len(paired)*100:+.1f}pt, +{w}/-{lo})")

if os.path.exists(tab_path):
    tmap = {int(r['idx']): r for r in (json.loads(l) for l in open(tab_path, encoding='utf-8') if l.strip())}
    pt = [(tmap[int(r['idx'])], r) for r in rows if int(r['idx']) in tmap]
    if pt:
        tp = sum(float(a.get('iou', 0.0)) >= 0.5 for a, _ in pt)
        bp = sum(float(b['pred_iou']) >= 0.5 for _, b in pt)
        wt = sum(float(a.get('iou', 0.0)) < 0.5 and float(b['pred_iou']) >= 0.5 for a, b in pt)
        lt = sum(float(a.get('iou', 0.0)) >= 0.5 and float(b['pred_iou']) < 0.5 for a, b in pt)
        print(f"正面单挑对比 TAB-Base (n={len(pt)}): TAB {tp} ({tp/len(pt)*100:.1f}%) vs v5.0 {bp} ({bp/len(pt)*100:.1f}%) (+{wt}/-{lt})")
PYEOF

tar czf "$SAVE_DIR/e2e_bundle_${STAGE}_${TAG}.tgz" -C "$SAVE_DIR" "$(basename "$OUT_FILE")" "summary_e2e_${STAGE}_${TAG}.txt" "imgs_${STAGE}_${TAG}" 2>/dev/null || true
echo "================ E2E v5.0 DONE $(date '+%F %T') ================"
