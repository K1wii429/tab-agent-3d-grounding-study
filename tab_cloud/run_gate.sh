#!/bin/bash
# ============================================================================
# 门禁实验（Gate Experiment）：30 条样本 × 两臂（disambig off / on）
#   全自动：环境自检 -> 单测 -> 小试 1 条 -> 两臂各 30 条 -> 配对对比 -> 打包
#   结束后等待 /root/gate/SHUTDOWN_NOW 哨兵（最多 30 分钟）然后关机
# ============================================================================
set -u
GATE=/root/gate
MARK_DONE=$GATE/DONE
MARK_FAIL=$GATE/FAILED
SENTINEL=$GATE/SHUTDOWN_NOW
LOG=$GATE/gate.log
mkdir -p "$GATE"

exec > >(tee -a "$LOG") 2>&1
echo "================ GATE START $(date '+%F %T') ================"

# ------------------------------------------------------------------ 0. 路径探测
detect_dir() {
  for d in "$@"; do [ -d "$d" ] && { echo "$d"; return 0; }; done
  return 1
}
TAB=$(detect_dir /root/autodl-tmp/tab-agent /root/tab-agent /workspace/tab-agent) || true
CLOUD=$(detect_dir /root/autodl-tmp/tab_cloud /root/tab_cloud) || true
PY=$(for p in /root/autodl-tmp/tabenv/bin/python /root/tabenv/bin/python; do [ -x "$p" ] && { echo "$p"; break; }; done)

echo "TAB=$TAB"
echo "CLOUD=$CLOUD"
echo "PY=$PY"

fail() { echo "❌ $*"; echo "$*" > "$MARK_FAIL"; touch "$MARK_DONE"; maybe_shutdown; exit 1; }

# 关机流程（提前定义，fail 里会用到）
maybe_shutdown() {
  echo "等待被取回（哨兵 $SENTINEL，最多 30 分钟）..."
  for i in $(seq 1 180); do
    [ -f "$SENTINEL" ] && break
    sleep 10
  done
  echo "关机 $(date '+%F %T')"
  sync
  shutdown -h now
}

[ -n "${TAB:-}" ]   || fail "找不到 tab-agent 目录"
[ -n "${CLOUD:-}" ] || fail "找不到 tab_cloud 目录"
[ -n "${PY:-}" ]    || fail "找不到 python 环境"

ANNO="$CLOUD/data/scanref/scanrefer_val_250_refined.json"
FRAMES=$(detect_dir /root/autodl-tmp/scannet-frames /root/scannet-frames) || true
SCENE=$(detect_dir /root/autodl-tmp/scannet-dataset /root/scannet-dataset) || true
SAM=$(detect_dir /root/autodl-tmp/models/sam3 /root/models/sam3) || true

[ -f "$ANNO" ] || fail "找不到标注文件 $ANNO"
[ -n "${FRAMES:-}" ] || fail "找不到 scannet-frames"
[ -n "${SCENE:-}" ]  || fail "找不到 scannet-dataset"
[ -n "${SAM:-}" ]    || fail "找不到 SAM3 权重"

# ------------------------------------------------------------------ 1. API Key
KEY=""
if [ -f /root/relay_key ]; then
  KEY=$(cat /root/relay_key | tr -d '\r\n ')
  BASE_DEFAULT="https://tokendance.space/gateway/v1"
  echo "使用 /root/relay_key"
elif [ -n "${DASHSCOPE_API_KEY:-}" ]; then
  KEY="$DASHSCOPE_API_KEY"
  BASE_DEFAULT="${DASHSCOPE_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
  echo "使用环境变量 DASHSCOPE_API_KEY"
else
  fail "没有可用的 API Key（既无 /root/relay_key，也无 DASHSCOPE_API_KEY）"
fi

export DASHSCOPE_API_KEY="$KEY"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-$BASE_DEFAULT}"
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=1024
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache TAB_COARSE_RES=0
export TAB_SAM_BATCH=1 TAB_SAM_WORKERS=1 TAB_SAM_DTYPE=fp16 TAB_SAM_INT8=0
export TAB_DISAMBIG_VOTES=1
MODEL="${GATE_MODEL:-api:qwen3.5-35b-a3b}"
echo "模型: $MODEL   BASE: $DASHSCOPE_BASE_URL"

echo "--- GPU / 磁盘 ---"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || echo "(nvidia-smi 不可用)"
df -h /root/autodl-tmp 2>/dev/null | tail -1 || df -h / | tail -1

# ------------------------------------------------------------------ 2. 打补丁 + 语法 + 单测
echo "--- 打补丁（幂等，自动备份）---"
export TAB_DIR="$TAB" CLOUD_DIR="$CLOUD"
"$PY" /root/patch_disambig.py || fail "补丁失败（见上面输出）"

echo "--- 语法检查 ---"
"$PY" -m py_compile "$TAB/agent/tools/disambiguation.py" || fail "disambiguation.py 语法错误"
"$PY" -m py_compile "$TAB/agent/tools/grounding.py"       || fail "grounding.py 语法错误"
"$PY" -m py_compile "$CLOUD/run_benchmark.py"             || fail "run_benchmark.py 语法错误"
echo "语法 OK"

echo "--- 单元测试（纯函数）---"
if [ -f /root/test_disambiguation_cloud.py ]; then
  if "$PY" /root/test_disambiguation_cloud.py; then echo "单测通过"; else fail "单元测试未通过"; fi
else
  echo "⚠️ 未找到单测脚本，跳过"
fi

# ------------------------------------------------------------------ 3. 样本清单
IDX_ORD="9,17,31,70,80,88,93,116,121,122,127,130,149,165,187,224,235,242,247"
IDX_OTHER="10,25,34,48,72,99,105,120,132,158,186"
IDX="$IDX_ORD,$IDX_OTHER"
N=$(echo "$IDX" | tr ',' '\n' | wc -l)
echo "样本 $N 条：19 序数 + 11 非序数失败"

# ------------------------------------------------------------------ 4. 清理与目录
ARMS_OFF=/root/autodl-tmp/gate_off
ARMS_ON=/root/autodl-tmp/gate_on
WS_OFF=/root/autodl-tmp/ws_gate_off
WS_ON=/root/autodl-tmp/ws_gate_on
rm -rf "$ARMS_OFF" "$ARMS_ON" "$WS_OFF" "$WS_ON"
mkdir -p "$ARMS_OFF" "$ARMS_ON" "$WS_OFF" "$WS_ON"

# 工作区守护：某条 res 出现后立即删掉它的 workspace，避免磁盘被撑爆
janitor() {
  while true; do
    for pair in "$WS_OFF:$ARMS_OFF" "$WS_ON:$ARMS_ON"; do
      ws="${pair%%:*}"; out="${pair##*:}"
      for d in "$ws"/q*; do
        [ -d "$d" ] || continue
        b=$(basename "$d")
        [ -f "$out/res_${b}.json" ] && rm -rf "$d"
      done
    done
    # 磁盘告急时清掩码缓存
    use=$(df --output=pcent /root/autodl-tmp 2>/dev/null | tail -1 | tr -dc '0-9')
    if [ -n "${use:-}" ] && [ "$use" -ge 85 ]; then rm -rf /root/autodl-tmp/mask_cache/* 2>/dev/null; fi
    sleep 60
  done
}
janitor & JAN=$!
trap 'kill $JAN 2>/dev/null' EXIT

run_arm() {  # $1=名称 $2=out $3=ws $4=TAB_DISAMBIG
  local name=$1 out=$2 ws=$3 flag=$4
  echo ""
  echo "================ ARM $name (TAB_DISAMBIG=$flag) $(date '+%F %T') ================"
  export TAB_DISAMBIG=$flag
  cd "$TAB" || return 1
  "$PY" -u "$CLOUD/run_benchmark.py" \
    --client_id "$MODEL" --device cuda:0 \
    --cache_dir "$ws" --out_dir "$out" \
    --anno "$ANNO" --scannet_video_path "$FRAMES" --scannet_info_path "$SCENE" --sam_path "$SAM" \
    --start 0 --limit 0 --only_idx "$IDX"
  echo "ARM $name 退出码 $?  完成 $(ls "$out"/res_q*.json 2>/dev/null | wc -l) / $N 条"
}

# ------------------------------------------------------------------ 5. 小试 1 条（只在 on 臂）
echo "================ 小试（idx 9, disambig ON）================"
export TAB_DISAMBIG=1
cd "$TAB" || fail "cd 失败"
timeout 1800 "$PY" -u "$CLOUD/run_benchmark.py" \
  --client_id "$MODEL" --device cuda:0 \
  --cache_dir "$WS_ON" --out_dir "$ARMS_ON" \
  --anno "$ANNO" --scannet_video_path "$FRAMES" --scannet_info_path "$SCENE" --sam_path "$SAM" \
  --start 0 --limit 0 --only_idx "9"
if [ -f "$ARMS_ON/res_q009.json" ]; then
  echo "✅ 小试通过: $(cat "$ARMS_ON/res_q009.json" | head -c 300)"
else
  echo "⚠️ 小试未产出结果文件，检查日志后继续（不中断，避免浪费）"
fi

# ------------------------------------------------------------------ 6. 两臂
run_arm "OFF" "$ARMS_OFF" "$WS_OFF" 0
run_arm "ON"  "$ARMS_ON"  "$WS_ON"  1

# ------------------------------------------------------------------ 7. 对比
echo ""
echo "================ 对比 ================"
"$PY" /root/compare_gate.py "$ARMS_OFF" "$ARMS_ON" "$IDX" /root/autodl-tmp/results_full250 || echo "对比脚本出错"

# ------------------------------------------------------------------ 8. 打包
echo ""
echo "================ 打包 ================"
TAR=$GATE/gate_results.tgz
rm -f "$TAR"
tar czf "$TAR" \
  -C /root autodl-tmp/gate_off autodl-tmp/gate_on \
  --exclude='*.pth' --exclude='*.ply' --exclude='*.png' --exclude='*.jpg' \
  gate/compare_result.md gate/gate.log 2>/dev/null
ls -lh "$TAR" || echo "⚠️ 打包异常"

# 单独存一份 disambig 报告（诊断用）
find /root/autodl-tmp/gate_on -name 'disambig_*.json' | head -100 | tar czf "$GATE/disambig_reports.tgz" -T - 2>/dev/null
ls -lh "$GATE/disambig_reports.tgz" 2>/dev/null

echo "GATE_DONE $(date '+%F %T')"
touch "$MARK_DONE"

# ------------------------------------------------------------------ 9. 等待下载后关机
maybe_shutdown
