#!/bin/bash
# 杠杆①验证：给 D 组 21 条样本各扫 25 帧，只跑 SAM3（不调 VLM、不花 API）
set -u
D=/root/scan
mkdir -p "$D"
LOG=$D/scan.log
exec > >(tee -a "$LOG") 2>&1
echo "================ SCAN START $(date '+%F %T') ================"

detect_dir() { for x in "$@"; do [ -d "$x" ] && { echo "$x"; return 0; }; done; return 1; }
TAB=$(detect_dir /root/autodl-tmp/tab-agent /root/tab-agent) || true
PY=$(for p in /root/autodl-tmp/tabenv/bin/python /root/tabenv/bin/python; do [ -x "$p" ] && { echo "$p"; break; }; done)
DATA=$(detect_dir /root/autodl-tmp/scannet-dataset /root/scannet-dataset) || true
FRAMES=$(detect_dir /root/autodl-tmp/scannet-frames /root/scannet-frames) || true
SAM=$(detect_dir /root/autodl-tmp/models/sam3 /root/models/sam3) || true

maybe_shutdown() {
  echo "等待被取回（哨兵 $D/SHUTDOWN_NOW，最多 30 分钟）..."
  for i in $(seq 1 180); do [ -f "$D/SHUTDOWN_NOW" ] && break; sleep 10; done
  echo "关机 $(date '+%F %T')"; sync; shutdown -h now
}
fail() { echo "❌ $*"; touch "$D/FAILED" "$D/DONE"; maybe_shutdown; exit 1; }

[ -n "${TAB:-}" ] || fail "缺 tab-agent"
[ -n "${PY:-}" ] || fail "缺 python"
[ -n "${DATA:-}" ] || fail "缺 scannet-dataset"
[ -n "${FRAMES:-}" ] || fail "缺 scannet-frames"
[ -n "${SAM:-}" ] || fail "缺 SAM3"

export TAB_DIR="$TAB" SCENE_DIR="$DATA" FRAMES_DIR="$FRAMES" SAM_PATH="$SAM"
export SCAN_OUT="$D/results.jsonl" SCAN_FRAMES="${SCAN_FRAMES:-25}" SCAN_THRESH="${SCAN_THRESH:-0.5}"

IDX="17,25,54,57,63,72,105,107,120,122,125,153,158,177,186,187,213,224,234,240,242"
echo "样本 $IDX（D 组 21 条）  每条扫 $SCAN_FRAMES 帧"

"$PY" -u /root/scan_frames_coverage.py "$IDX" /root/anno_250_with_gt.json
echo "扫描退出码 $?"

echo "--- 汇总 ---"
"$PY" - "$SCAN_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
print('| idx | 类别 | 帧 | 候选 | 最佳 IoU | 判定 |')
print('|---|---|---|---|---|---|')
for r in rows:
    b = r['best_iou']
    v = '✅ 可达 0.5+' if b >= 0.5 else ('🟡 0.25-0.5' if b >= 0.25 else '❌ 仍 <0.25')
    print(f"| {r['idx']} | {r['class']} | {r['n_frames']} | {r['n_masks']} | **{b:.3f}** | {v} |")
b = [r['best_iou'] for r in rows]
print()
print(f'样本 {len(rows)} 条；最佳 IoU 中位 {statistics.median(b):.3f}，均值 {statistics.mean(b):.3f}')
print(f'≥0.5: {sum(1 for x in b if x>=0.5)} 条 | 0.25-0.5: {sum(1 for x in b if 0.25<=x<0.5)} 条 | <0.25: {sum(1 for x in b if x<0.25)} 条')
print()
print('对照：同样这 21 条，在原来只看 2 帧时最佳 IoU 全部 <0.1')
PYEOF

tar czf "$D/scan_results.tgz" -C /root scan/results.jsonl scan/scan.log 2>/dev/null
ls -lh "$D/scan_results.tgz" 2>/dev/null
echo "SCAN_DONE $(date '+%F %T')"
touch "$D/DONE"
maybe_shutdown
