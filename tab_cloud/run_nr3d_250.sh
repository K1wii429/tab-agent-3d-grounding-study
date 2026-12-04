#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 里程碑 3：NR3D (ReferIt3D) 250 条跨数据集零调参泛化验证（AutoDL RTX 3090）
# 严格复用 ScanRefer 上锁定的全部超参（tau_vc=0.55, max_clusters=10, 精修阈值 0.30/0.50 与 0.35）
#
# 用法：
#   STEP=all  AUTO_SHUTDOWN=1 bash /root/run_nr3d_250.sh   # 全流程：准备GT -> 基线 -> E2E -> 双口径汇总
#   STEP=base AUTO_SHUTDOWN=0 bash /root/run_nr3d_250.sh   # 仅跑 TAB-Agent NR3D 基线（支持断点续跑）
#   STEP=e2e  AUTO_SHUTDOWN=0 bash /root/run_nr3d_250.sh   # 仅跑 View-Consensus E2E v2.1（支持断点续跑）
#   STEP=eval AUTO_SHUTDOWN=0 bash /root/run_nr3d_250.sh   # 仅跑双口径评测汇总
# ==============================================================================
PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
NR3D_RAW="${NR3D_RAW:-$CLOUD_DIR/data_nr3d/nr3d_val_250_refined.json}"
NR3D_GT="${NR3D_GT:-/root/nr3d_250_with_gt.json}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/nr3d_results}"
STEP="${STEP:-all}"
MODEL="${MODEL:-api:qwen3.5-35b-a3b}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n ')"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_MASK_CACHE_DIR="/root/autodl-tmp/mask_cache"
export TAB_IMG_MAX_SIDE=800
export TAB_GEN_TEMPERATURE=0

mkdir -p "$OUT_DIR" "$TAB_MASK_CACHE_DIR"

echo "================ NR3D 250 CROSS-DATASET EVAL START (STEP=$STEP MODEL=$MODEL) $(date '+%F %T') ================"

# Step 0: 生成带 GT 3D 包围盒的标准标注（仅用于评估，E2E 推理零读取）
if [ ! -f "$NR3D_GT" ]; then
  $PY -u "$CLOUD_DIR/prepare_nr3d_gt.py" \
    --nr3d_json "$NR3D_RAW" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --out "$NR3D_GT"
fi

# Step 1: 原版 TAB-Agent Baseline（NR3D 250，关闭思考与原版复现对齐）
if [ "$STEP" = "all" ] || [ "$STEP" = "base" ]; then
  echo "--- [NR3D Step 1] Running TAB-Agent Baseline ---"
  TAB_THINKING=0 TAB_API_MAX_TOKENS=2048 $PY -u "$CLOUD_DIR/run_benchmark.py" \
    --anno "$NR3D_GT" \
    --scannet_video_path "/root/autodl-tmp/scannet-frames" \
    --scannet_info_path "/root/autodl-tmp/scannet-dataset" \
    --sam_path "/root/autodl-tmp/models/sam3" \
    --client_id "$MODEL" \
    --device "cuda:0" \
    --cache_dir "/root/autodl-tmp/eval_workspace_nr3d" \
    --out_dir "$OUT_DIR/base"
fi

# Step 2: 视角共识多视角前端 + B6 后端 E2E v2.1（严格零调参，与 ScanRefer 完全一致）
if [ "$STEP" = "all" ] || [ "$STEP" = "e2e" ]; then
  echo "--- [NR3D Step 2] Running View-Consensus E2E v2.1 (zero-tuning) ---"
  TAB_THINKING=1 TAB_API_MAX_TOKENS=4096 $PY -u "$CLOUD_DIR/e2e_harness_eval.py" \
    --anno "$NR3D_GT" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    --frames_dir "/root/autodl-tmp/scannet-frames" \
    --sam_path "/root/autodl-tmp/models/sam3" \
    --model "$MODEL" \
    --out "$OUT_DIR/results_nr3d_e2e_v21.jsonl" \
    --img_dir "$OUT_DIR/imgs_e2e_v21" \
    --k_frames 24 \
    --thresh 0.45 \
    --tau_vc 0.55 \
    --max_clusters 10
fi

# Step 3: 双口径官方评测汇总（IoU + ReferIt3D Official Match + McNemar）
if [ "$STEP" = "all" ] || [ "$STEP" = "eval" ]; then
  echo "--- [NR3D Step 3] Evaluating Official NR3D & 3D IoU Metrics ---"
  $PY -u "$CLOUD_DIR/eval_nr3d_official.py" \
    --nr3d_gt "$NR3D_GT" \
    --base_jsonl "$OUT_DIR/base/results.jsonl" \
    --e2e_jsonl "$OUT_DIR/results_nr3d_e2e_v21.jsonl" \
    --scene_dir "/root/autodl-tmp/scannet-dataset" \
    | tee "$OUT_DIR/summary_nr3d_250.txt"
fi

tar czf "$OUT_DIR/nr3d_bundle_250.tgz" -C "$OUT_DIR" "base/results.jsonl" "results_nr3d_e2e_v21.jsonl" "summary_nr3d_250.txt" 2>/dev/null || true
echo "================ NR3D 250 CROSS-DATASET EVAL DONE $(date '+%F %T') ================"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "[nr3d] 90 秒后自动关机停计费..."
  sleep 90
  shutdown -h now
fi
