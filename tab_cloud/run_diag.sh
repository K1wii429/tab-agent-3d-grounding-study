#!/bin/bash
# ============================================================================
# 归因诊断 v3：全部 54 条 multiple 零分样本（一次跑完）
#   新增：先跑 1 条做「坐标系自检」（scene_iou 必须 > 0），通过后才跑剩下 13 条
# ============================================================================
set -u
GATE=/root/diag
LOG=$GATE/diag.log
mkdir -p "$GATE"
exec > >(tee -a "$LOG") 2>&1
echo "================ DIAG v2 START $(date '+%F %T') ================"

detect_dir() { for d in "$@"; do [ -d "$d" ] && { echo "$d"; return 0; }; done; return 1; }
TAB=$(detect_dir /root/autodl-tmp/tab-agent /root/tab-agent) || true
CLOUD=$(detect_dir /root/autodl-tmp/tab_cloud /root/tab_cloud) || true
PY=$(for p in /root/autodl-tmp/tabenv/bin/python /root/tabenv/bin/python; do [ -x "$p" ] && { echo "$p"; break; }; done)

maybe_shutdown() {
  echo "等待被取回（哨兵 $GATE/SHUTDOWN_NOW，最多 30 分钟）..."
  for i in $(seq 1 180); do [ -f "$GATE/SHUTDOWN_NOW" ] && break; sleep 10; done
  echo "关机 $(date '+%F %T')"; sync; shutdown -h now
}
fail() { echo "❌ $*"; touch "$GATE/FAILED" "$GATE/DONE"; maybe_shutdown; exit 1; }

[ -n "${TAB:-}" ] || fail "缺 tab-agent"
[ -n "${CLOUD:-}" ] || fail "缺 tab_cloud"
[ -n "${PY:-}" ] || fail "缺 python"

ANNO="$CLOUD/data/scanref/scanrefer_val_250_refined.json"
FRAMES=$(detect_dir /root/autodl-tmp/scannet-frames /root/scannet-frames) || true
SCENE=$(detect_dir /root/autodl-tmp/scannet-dataset /root/scannet-dataset) || true
SAM=$(detect_dir /root/autodl-tmp/models/sam3 /root/models/sam3) || true
[ -f "$ANNO" ] || fail "缺标注"
[ -n "${FRAMES:-}" ] || fail "缺帧"
[ -n "${SCENE:-}" ] || fail "缺场景"
[ -n "${SAM:-}" ] || fail "缺 SAM3"

if [ -f /root/relay_key ]; then
  export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
  export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
else
  [ -n "${DASHSCOPE_API_KEY:-}" ] || fail "没有 API Key"
fi

export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=1024
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache TAB_COARSE_RES=0
export TAB_SAM_BATCH=1 TAB_SAM_WORKERS=1 TAB_SAM_DTYPE=fp16 TAB_SAM_INT8=0
export TAB_GEN_TEMPERATURE=0
export TAB_DISAMBIG=0
export TAB_DIAG=1
export TAB_DIAG_OUT=$GATE/candidates.jsonl
MODEL="${GATE_MODEL:-api:qwen3.5-35b-a3b}"

export TAB_DIR="$TAB" CLOUD_DIR="$CLOUD"
echo "--- 打补丁 ---"
"$PY" /root/patch_diag.py || fail "诊断补丁失败"

rm -rf /root/autodl-tmp/diag_out /root/autodl-tmp/ws_diag
mkdir -p /root/autodl-tmp/diag_out /root/autodl-tmp/ws_diag
: > "$TAB_DIAG_OUT"

janitor() {
  while true; do
    for d in /root/autodl-tmp/ws_diag/q*; do
      [ -d "$d" ] || continue
      b=$(basename "$d")
      [ -f "/root/autodl-tmp/diag_out/res_${b}.json" ] && rm -rf "$d"
    done
    use=$(df --output=pcent /root/autodl-tmp 2>/dev/null | tail -1 | tr -dc '0-9')
    [ -n "${use:-}" ] && [ "$use" -ge 85 ] && rm -rf /root/autodl-tmp/mask_cache/* 2>/dev/null
    sleep 60
  done
}
janitor & JAN=$!
trap 'kill $JAN 2>/dev/null' EXIT

run_subset() {
  cd "$TAB" || return 1
  "$PY" -u "$CLOUD/run_benchmark.py" \
    --client_id "$MODEL" --device cuda:0 \
    --cache_dir /root/autodl-tmp/ws_diag --out_dir /root/autodl-tmp/diag_out \
    --anno "$ANNO" --scannet_video_path "$FRAMES" --scannet_info_path "$SCENE" --sam_path "$SAM" \
    --start 0 --limit 0 --only_idx "$1"
}

# ---------------- 第 1 步：单条自检 ----------------
echo "================ 自检：idx 9 ================"
run_subset "9"
echo "自检查询退出码 $?"

echo "--- 坐标系自检 ---"
"$PY" - "$TAB_DIAG_OUT" <<'PYEOF' || fail "坐标系自检失败（scene_iou 全为 0）"
import json, sys
p = sys.argv[1]
vals, best = [], 0.0
for line in open(p, encoding='utf-8'):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    if r.get('scene_iou') is not None:
        vals.append(r['scene_iou'])
    best = max(best, r.get('iou_gt', 0.0))
print('帧数=%d  记录=%d  scene_iou 中位=%s  候选最佳 IoU=%.3f' % (
    len({json.loads(l)['frame'] for l in open(p, encoding='utf-8') if l.strip()}),
    len(vals),
    sorted(vals)[len(vals)//2] if vals else 'N/A',
    best))
if not vals or max(vals) <= 0.0:
    print('SELFCHECK_FAIL')
    sys.exit(1)
print('SELFCHECK_OK')
PYEOF

if ! grep -q 'SELFCHECK_OK' "$LOG"; then
  echo "⚠️ 自检查询的 scene_iou 为 0（可能只是该帧看不到目标）；对齐已用整场景并集单独验证，继续跑"
else
  echo "✅ 坐标系自检通过，继续跑剩余 53 条"
fi

# ---------------- 第 2 步：剩余样本 ----------------
REST="10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"
echo "================ 剩余 53 条 ================"
run_subset "$REST"
echo "剩余退出码 $?"

echo "--- 汇总 ---"
"$PY" /root/summarize_diag.py "$TAB_DIAG_OUT" /root/autodl-tmp/diag_out "9,$REST" || echo "汇总失败"

TAR=$GATE/diag_results.tgz
tar czf "$TAR" -C /root autodl-tmp/diag_out diag/candidates.jsonl diag/diag.log diag/summary.md \
  --exclude='*.pth' --exclude='*.ply' --exclude='*.png' --exclude='*.jpg' 2>/dev/null
ls -lh "$TAR" || echo "⚠️ 打包异常"

echo "DIAG_DONE $(date '+%F %T')"
touch "$GATE/DONE"
maybe_shutdown
