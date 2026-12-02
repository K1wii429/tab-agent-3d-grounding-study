#!/bin/bash
# ============================================================================
# 门禁复验（Round 2）：temperature=0 + 只用几何序数（TAB_DISAMBIG_MODE=geo）
#   30 条 × 两臂（off / geo），配对比较
#   全自动：自检 -> 单测 -> 小试 -> 两臂 -> 对比 -> 打包 -> 等哨兵 -> 关机
# ============================================================================
set -u
GATE=/root/gate2
MARK_DONE=$GATE/DONE
MARK_FAIL=$GATE/FAILED
SENTINEL=$GATE/SHUTDOWN_NOW
LOG=$GATE/gate2.log
mkdir -p "$GATE" "$GATE/reports"

exec > >(tee -a "$LOG") 2>&1
echo "================ GATE2 START $(date '+%F %T') ================"

detect_dir() { for d in "$@"; do [ -d "$d" ] && { echo "$d"; return 0; }; done; return 1; }

TAB=$(detect_dir /root/autodl-tmp/tab-agent /root/tab-agent /workspace/tab-agent) || true
CLOUD=$(detect_dir /root/autodl-tmp/tab_cloud /root/tab_cloud) || true
PY=$(for p in /root/autodl-tmp/tabenv/bin/python /root/tabenv/bin/python; do [ -x "$p" ] && { echo "$p"; break; }; done)

echo "TAB=$TAB  CLOUD=$CLOUD  PY=$PY"

maybe_shutdown() {
  echo "等待被取回（哨兵 $SENTINEL，最多 30 分钟）..."
  for i in $(seq 1 180); do [ -f "$SENTINEL" ] && break; sleep 10; done
  echo "关机 $(date '+%F %T')"; sync; shutdown -h now
}
fail() { echo "❌ $*"; echo "$*" > "$MARK_FAIL"; touch "$MARK_DONE"; maybe_shutdown; exit 1; }

[ -n "${TAB:-}" ]   || fail "找不到 tab-agent"
[ -n "${CLOUD:-}" ] || fail "找不到 tab_cloud"
[ -n "${PY:-}" ]    || fail "找不到 python"

ANNO="$CLOUD/data/scanref/scanrefer_val_250_refined.json"
FRAMES=$(detect_dir /root/autodl-tmp/scannet-frames /root/scannet-frames) || true
SCENE=$(detect_dir /root/autodl-tmp/scannet-dataset /root/scannet-dataset) || true
SAM=$(detect_dir /root/autodl-tmp/models/sam3 /root/models/sam3) || true
[ -f "$ANNO" ] || fail "缺标注 $ANNO"
[ -n "${FRAMES:-}" ] || fail "缺 scannet-frames"
[ -n "${SCENE:-}" ]  || fail "缺 scannet-dataset"
[ -n "${SAM:-}" ]    || fail "缺 SAM3"

# ---------------- API ----------------
if [ -f /root/relay_key ]; then
  KEY=$(cat /root/relay_key | tr -d '\r\n ')
  BASE_DEFAULT="https://tokendance.space/gateway/v1"
  echo "使用 /root/relay_key"
elif [ -n "${DASHSCOPE_API_KEY:-}" ]; then
  KEY="$DASHSCOPE_API_KEY"; BASE_DEFAULT="${DASHSCOPE_BASE_URL:-}"
  echo "使用环境变量 DASHSCOPE_API_KEY"
else
  fail "没有 API Key"
fi

export DASHSCOPE_API_KEY="$KEY"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-$BASE_DEFAULT}"
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=1024
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache TAB_COARSE_RES=0
export TAB_SAM_BATCH=1 TAB_SAM_WORKERS=1 TAB_SAM_DTYPE=fp16 TAB_SAM_INT8=0
export TAB_DISAMBIG_VOTES=1
export TAB_GEN_TEMPERATURE=0                 # ★ 关键：消除跑间抖动
export TAB_DISAMBIG_MODE=geo                 # ★ 关键：只用几何序数，不用清单校验
export TAB_DISAMBIG_LOG_DIR=/root/gate2/reports
MODEL="${GATE_MODEL:-api:qwen3.5-35b-a3b}"
echo "模型=$MODEL  temperature=$TAB_GEN_TEMPERATURE  disambig_mode=$TAB_DISAMBIG_MODE"
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader || true
df -h /root/autodl-tmp | tail -1

# ---------------- 补丁 ----------------
export TAB_DIR="$TAB" CLOUD_DIR="$CLOUD"
echo "--- 补丁 1：消歧钩子 ---"
"$PY" /root/patch_disambig.py || fail "消歧补丁失败"
echo "--- 补丁 2：温度开关 ---"
"$PY" /root/patch_temp.py || fail "温度补丁失败"

echo "--- 语法检查 ---"
"$PY" -m py_compile "$TAB/agent/tools/disambiguation.py" || fail "disambiguation 语法错"
"$PY" -m py_compile "$TAB/agent/tools/grounding.py" || fail "grounding 语法错"
"$PY" -m py_compile "$TAB/agent/client.py" || fail "client 语法错"
"$PY" -m py_compile "$CLOUD/run_benchmark.py" || fail "run_benchmark 语法错"
echo "语法 OK"

echo "--- 单元测试 ---"
if [ -f /root/test_disambiguation_cloud.py ]; then
  env -u TAB_DISAMBIG -u TAB_DISAMBIG_MODE "$PY" /root/test_disambiguation_cloud.py || fail "单测未通过"
else
  echo "⚠️ 无单测脚本"
fi

# ---------------- 样本 ----------------
IDX="9,17,31,70,80,88,93,116,121,122,127,130,149,165,187,224,235,242,247,10,25,34,48,72,99,105,120,132,158,186"
N=30
echo "样本 $N 条（与 Round 1 完全相同，便于三方对比）"

OFF=/root/autodl-tmp/gate2_off
ON=/root/autodl-tmp/gate2_on
WS_OFF=/root/autodl-tmp/ws_gate2_off
WS_ON=/root/autodl-tmp/ws_gate2_on
rm -rf "$OFF" "$ON" "$WS_OFF" "$WS_ON"
mkdir -p "$OFF" "$ON" "$WS_OFF" "$WS_ON"

janitor() {
  while true; do
    for pair in "$WS_OFF:$OFF" "$WS_ON:$ON"; do
      ws="${pair%%:*}"; out="${pair##*:}"
      for d in "$ws"/q*; do
        [ -d "$d" ] || continue
        b=$(basename "$d")
        [ -f "$out/res_${b}.json" ] && rm -rf "$d"
      done
    done
    use=$(df --output=pcent /root/autodl-tmp 2>/dev/null | tail -1 | tr -dc '0-9')
    if [ -n "${use:-}" ] && [ "$use" -ge 85 ]; then rm -rf /root/autodl-tmp/mask_cache/* 2>/dev/null; fi
    sleep 60
  done
}
janitor & JAN=$!
trap 'kill $JAN 2>/dev/null' EXIT

run_arm() {
  local name=$1 out=$2 ws=$3 flag=$4
  echo ""
  echo "================ ARM $name (DISAMBIG=$flag) $(date '+%F %T') ================"
  export TAB_DISAMBIG=$flag
  cd "$TAB" || return 1
  "$PY" -u "$CLOUD/run_benchmark.py" \
    --client_id "$MODEL" --device cuda:0 \
    --cache_dir "$ws" --out_dir "$out" \
    --anno "$ANNO" --scannet_video_path "$FRAMES" --scannet_info_path "$SCENE" --sam_path "$SAM" \
    --start 0 --limit 0 --only_idx "$IDX"
  echo "ARM $name 退出码 $?  完成 $(ls "$out"/res_q*.json 2>/dev/null | wc -l) / $N"
}

# ---------------- 小试（idx 235，最干净的序数案例）----------------
echo "================ 小试 idx 235（geo 模式）================"
export TAB_DISAMBIG=1
cd "$TAB" || fail "cd 失败"
timeout 1800 "$PY" -u "$CLOUD/run_benchmark.py" \
  --client_id "$MODEL" --device cuda:0 \
  --cache_dir "$WS_ON" --out_dir "$ON" \
  --anno "$ANNO" --scannet_video_path "$FRAMES" --scannet_info_path "$SCENE" --sam_path "$SAM" \
  --start 0 --limit 0 --only_idx "235"
[ -f "$ON/res_q235.json" ] && echo "✅ 小试通过" || echo "⚠️ 小试无结果，继续"

run_arm "OFF" "$OFF" "$WS_OFF" 0
run_arm "GEO" "$ON"  "$WS_ON"  1

# ---------------- 对比 ----------------
echo ""
echo "================ 对比 ================"
"$PY" /root/compare_gate.py "$OFF" "$ON" "$IDX" /root/autodl-tmp/results_full250 || echo "对比出错"

# ---------------- 打包 ----------------
TAR=$GATE/gate2_results.tgz
rm -f "$TAR"
tar czf "$TAR" -C /root autodl-tmp/gate2_off autodl-tmp/gate2_on \
  gate2/compare_result.md gate2/gate2.log \
  --exclude='*.pth' --exclude='*.ply' --exclude='*.png' --exclude='*.jpg' 2>/dev/null
ls -lh "$TAR" || echo "⚠️ 打包异常"
tar czf "$GATE/gate2_reports.tgz" -C /root/gate2 reports 2>/dev/null
ls -lh "$GATE/gate2_reports.tgz" 2>/dev/null

echo "GATE2_DONE $(date '+%F %T')"
touch "$MARK_DONE"
maybe_shutdown
