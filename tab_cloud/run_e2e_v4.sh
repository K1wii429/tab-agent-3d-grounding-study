#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 独立免训练端到端框架 v4.0 云端评测脚本（AutoDL RTX 3090，彻底脱离 TAB-Agent）
# 三阶段联合架构：
#   Stage 1: 单调零回退前端（24 全局骨架 + 11..14 近显式地标扩展槽 + 条件式兜底补扫）
#   Stage 2: 两轮聚焦高清后端（初筛前 3 决赛候选 -> 2.2x 广角原色特写 + 聚焦 BEV + 两两差值表终审）
#   Stage 3: 目标锁定全视角方位分散多视角 SAM3 3D 几何精修（专攻 0.25..0.50 几何欠佳样本）
#
# 用法：
#   STAGE=stage3_val bash /root/run_e2e_v4.sh   # 零 API 隔离验证 Stage 3 精修收益（~3-4 分钟）
#   STAGE=stage1_u63 bash /root/run_e2e_v4.sh   # 零 API 63 条无偏验证 Stage 1 单调前端神谕
#   STAGE=val50      bash /root/run_e2e_v4.sh   # 50 条无偏完整端到端 v4.0 验证（每 5 条抽 1 条）
#   STAGE=250        bash /root/run_e2e_v4.sh   # ScanRefer 250 全量单挑评测（支持断点续跑）
# ==============================================================================
PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
ANNO="${ANNO:-/root/anno_250_with_gt.json}"
V21_RES="${V21_RES:-/root/autodl-tmp/e2e_results/results_e2e_full250_v21.jsonl}"
TAB_RES="${TAB_RES:-/root/autodl-tmp/results_full250/results.jsonl}"
STAGE="${STAGE:-val50}"
TAG="${TAG:-v4}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

K_FRAMES="${K_FRAMES:-24}"
BASE_KEEP="${BASE_KEEP:-10}"
MAX_CLUSTERS="${MAX_CLUSTERS:-14}"
COARSE_FRAMES="${COARSE_FRAMES:-0}"
FALLBACK_COARSE="${FALLBACK_COARSE:-64}"
BBOX_Q_LOW="${BBOX_Q_LOW:-0.0}"
BBOX_Q_HIGH="${BBOX_Q_HIGH:-100.0}"
BBOX_TAIL_JUMP="${BBOX_TAIL_JUMP:-0.0}"
REFINE_VIEWS="${REFINE_VIEWS:-12}"
REFINE_THRESH="${REFINE_THRESH:-0.45}"
CACHED_PARSE="${CACHED_PARSE:-}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n ')"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=1
export TAB_IMG_MAX_SIDE=800
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0

SAVE_DIR="/root/autodl-tmp/e2e_results"
mkdir -p "$SAVE_DIR"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  trap 'rc=$?; echo "[v4] EXIT(rc=$rc) $(date "+%F %T") — 240 秒后自动关机停计费..."; sleep 240; shutdown -h now' EXIT
fi

echo "================ E2E v4.0 START (STAGE=$STAGE MODEL=$MODEL) $(date '+%F %T') ================"

if [ "$STAGE" = "stage3_val" ]; then
  OUT_FILE="$SAVE_DIR/results_stage3_val48_${TAG}.jsonl"
  $PY -u "$CLOUD_DIR/eval_stage3_refine.py" \
    --v21 "$V21_RES" \
    --anno "$ANNO" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --frames_dir "/root/autodl-tmp/scannet-frames" \
    --sam_path "/root/autodl-tmp/models/sam3" \
    --out "$OUT_FILE" \
    --k_views "$REFINE_VIEWS" \
    --thresh "$REFINE_THRESH" | tee "$SAVE_DIR/summary_stage3_${TAG}.txt"
  echo "================ STAGE 3 VAL DONE $(date '+%F %T') ================"
  if [ "$AUTO_SHUTDOWN" = "1" ]; then
    echo "[v4] 90 秒后自动关机停计费..."
    sleep 90
    shutdown -h now
  fi
  exit 0
fi

EXTRA_ARGS=()
if [ -n "$CACHED_PARSE" ]; then
  EXTRA_ARGS+=(--cached_parse "$CACHED_PARSE")
fi

if [ "$STAGE" = "stage1_u63" ]; then
  IDX_ARG=$($PY -c "print(','.join(map(str, range(0, 250, 4))))")
  OUT_FILE="$SAVE_DIR/results_stage1_u63_${TAG}.jsonl"
  EXTRA_ARGS+=(--oracle_only)
  if [ -z "$CACHED_PARSE" ] && [ -f "$V21_RES" ]; then
    EXTRA_ARGS+=(--cached_parse "$V21_RES")
  fi
elif [ "$STAGE" = "val50_oracle" ]; then
  IDX_ARG=$($PY -c "print(','.join(map(str, range(0, 250, 5))))")
  OUT_FILE="$SAVE_DIR/results_e2e_val50_oracle_${TAG}.jsonl"
  EXTRA_ARGS+=(--oracle_only)
  if [ -z "$CACHED_PARSE" ] && [ -f "$V21_RES" ]; then
    EXTRA_ARGS+=(--cached_parse "$V21_RES")
  fi
elif [ "$STAGE" = "val50" ]; then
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
  --coarse_frames "$COARSE_FRAMES" \
  --fallback_coarse_frames "$FALLBACK_COARSE" \
  --bbox_q_low "$BBOX_Q_LOW" \
  --bbox_q_high "$BBOX_Q_HIGH" \
  --bbox_tail_jump "$BBOX_TAIL_JUMP" \
  --erode_mask_px 0 \
  --landmark_weight 0.75 \
  --anchor_frames 16 \
  --refine_views "$REFINE_VIEWS" \
  --refine_thresh "$REFINE_THRESH" \
  "${EXTRA_ARGS[@]}"

echo "=== E2E v4.0 汇总指标 ($OUT_FILE) ==="
$PY - "$OUT_FILE" "$V21_RES" "$TAB_RES" <<'PYEOF' | tee "$SAVE_DIR/summary_e2e_${STAGE}_${TAG}.txt"
import json, os, sys, numpy as np
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
v21_path, tab_path = sys.argv[2], sys.argv[3]
n = len(rows)
if n == 0:
    print("无数据"); raise SystemExit

p_iou = [float(r.get('pred_iou', 0.0)) for r in rows]
pre_iou = [float(r.get('pred_iou_pre_refine', r.get('pred_iou', 0.0))) for r in rows]
o_iou = [float(r.get('oracle_iou', 0.0)) for r in rows]
ro_iou = [float(r.get('raw_oracle_iou', r.get('oracle_iou', 0.0))) for r in rows]
print(f"样本数={n} | 平均耗时={np.mean([float(r.get('elapsed_s', 0.0)) for r in rows]):.1f}s")
print(f"精修前预测    : mIoU={np.mean(pre_iou):.4f} | @0.25={sum(x>=0.25 for x in pre_iou)/n*100:.1f}% ({sum(x>=0.25 for x in pre_iou)}/{n}) | @0.5={sum(x>=0.5 for x in pre_iou)/n*100:.1f}% ({sum(x>=0.5 for x in pre_iou)}/{n})")
print(f"最终端到端预测: mIoU={np.mean(p_iou):.4f} | @0.25={sum(x>=0.25 for x in p_iou)/n*100:.1f}% ({sum(x>=0.25 for x in p_iou)}/{n}) | @0.5={sum(x>=0.5 for x in p_iou)/n*100:.1f}% ({sum(x>=0.5 for x in p_iou)}/{n})")
print(f"前端排序神谕  : mIoU={np.mean(o_iou):.4f} | @0.25={sum(x>=0.25 for x in o_iou)/n*100:.1f}% ({sum(x>=0.25 for x in o_iou)}/{n}) | @0.5={sum(x>=0.5 for x in o_iou)/n*100:.1f}% ({sum(x>=0.5 for x in o_iou)}/{n})")
print(f"截断前原始神谕: mIoU={np.mean(ro_iou):.4f} | @0.25={sum(x>=0.25 for x in ro_iou)/n*100:.1f}% ({sum(x>=0.25 for x in ro_iou)}/{n}) | @0.5={sum(x>=0.5 for x in ro_iou)/n*100:.1f}% ({sum(x>=0.5 for x in ro_iou)}/{n})")

or_ok = [r for r in rows if float(r.get('oracle_iou', 0.0)) >= 0.5]
be_pre = sum(float(r.get('pred_iou_pre_refine', r.get('pred_iou', 0.0))) >= 0.5 for r in or_ok)
be_post = sum(float(r.get('pred_iou', 0.0)) >= 0.5 for r in or_ok)
print(f"后端条件准确率(Oracle>=0.5): 选对={be_pre}/{len(or_ok)} ({be_pre/max(len(or_ok),1)*100:.1f}%) | 精修后={be_post}/{len(or_ok)} ({be_post/max(len(or_ok),1)*100:.1f}%)")
print(f"Pass2 触发次数={sum(bool(r.get('two_pass_used')) for r in rows)}/{n} | Stage3 精修生效={sum(bool(r.get('refine_applied')) for r in rows)}/{n}")

for t in ('unique', 'multiple'):
    sub = [r for r in rows if r.get('type') == t]
    if sub:
        pi = [float(r.get('pred_iou', 0.0)) for r in sub]
        oi = [float(r.get('oracle_iou', 0.0)) for r in sub]
        print(f"  [{t:8s} n={len(sub):3d}] pred@0.5={sum(x>=0.5 for x in pi)/len(sub)*100:.1f}% | oracle@0.5={sum(x>=0.5 for x in oi)/len(sub)*100:.1f}%")

if os.path.exists(v21_path):
    v21_map = {int(r['idx']): r for r in (json.loads(l) for l in open(v21_path, encoding='utf-8') if l.strip())}
    paired = [(v21_map[int(r['idx'])], r) for r in rows if int(r['idx']) in v21_map]
    if paired:
        v21_o = sum(float(a['oracle_iou']) >= 0.5 for a, _ in paired)
        v4_o = sum(float(b['oracle_iou']) >= 0.5 for _, b in paired)
        v21_p = sum(float(a['pred_iou']) >= 0.5 for a, _ in paired)
        v4_p = sum(float(b['pred_iou']) >= 0.5 for _, b in paired)
        wins = sum(float(a['pred_iou']) < 0.5 and float(b['pred_iou']) >= 0.5 for a, b in paired)
        losses = sum(float(a['pred_iou']) >= 0.5 and float(b['pred_iou']) < 0.5 for a, b in paired)
        print(f"配对对比 v2.1 (n={len(paired)}): Oracle@0.5 {v21_o}->{v4_o} ({(v4_o-v21_o)/len(paired)*100:+.1f}pt) | Pred@0.5 {v21_p}->{v4_p} ({(v4_p-v21_p)/len(paired)*100:+.1f}pt, +{wins}/-{losses})")

if os.path.exists(tab_path):
    tab_map = {int(r['idx']): r for r in (json.loads(l) for l in open(tab_path, encoding='utf-8') if l.strip())}
    paired_t = [(tab_map[int(r['idx'])], r) for r in rows if int(r['idx']) in tab_map]
    if paired_t:
        t_p = sum(float(a.get('iou', 0.0)) >= 0.5 for a, _ in paired_t)
        v4_p = sum(float(b['pred_iou']) >= 0.5 for _, b in paired_t)
        wins_t = sum(float(a.get('iou', 0.0)) < 0.5 and float(b['pred_iou']) >= 0.5 for a, b in paired_t)
        losses_t = sum(float(a.get('iou', 0.0)) >= 0.5 and float(b['pred_iou']) < 0.5 for a, b in paired_t)
        print(f"正面单挑对比 TAB-Base (n={len(paired_t)}): TAB {t_p} ({t_p/len(paired_t)*100:.1f}%) vs v4.0 {v4_p} ({v4_p/len(paired_t)*100:.1f}%) (+{wins_t}/-{losses_t})")
PYEOF

tar czf "$SAVE_DIR/e2e_bundle_${STAGE}_${TAG}.tgz" -C "$SAVE_DIR" "$(basename "$OUT_FILE")" "summary_e2e_${STAGE}_${TAG}.txt" "imgs_${STAGE}_${TAG}" 2>/dev/null || true
echo "================ E2E v4.0 DONE $(date '+%F %T') ================"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "[v4] 任务正常完成，将由 EXIT trap 在 240 秒后自动关机停计费..."
fi
