#!/bin/bash
# 提示词消融：10 条「25 帧仍切不出」的硬样本，比较 3 种提示的召回
set -u
D=/root/prompt_ab
mkdir -p "$D"
LOG=$D/pa.log
exec > >(tee -a "$LOG") 2>&1
echo "================ PROMPT-AB START $(date '+%F %T') ================"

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
[ -n "${DATA:-}" ] || fail "缺 dataset"
[ -n "${FRAMES:-}" ] || fail "缺 frames"
[ -n "${SAM:-}" ] || fail "缺 SAM3"

export TAB_DIR="$TAB" SCENE_DIR="$DATA" FRAMES_DIR="$FRAMES" SAM_PATH="$SAM"
export PA_OUT="$D/results.jsonl" PA_FRAMES="${PA_FRAMES:-25}" PA_THRESH="${PA_THRESH:-0.5}"

# 25 帧扫描后仍 <0.25 的 10 条硬样本
IDX="17,25,54,57,120,153,177,187,213,224"
echo "样本 $IDX （10 条硬样本）  每条 ${PA_FRAMES} 帧 × 3 种提示"

"$PY" -u /root/prompt_ablation.py "$IDX" /root/anno_250_with_gt.json
echo "消融退出码 $?"

echo "--- 汇总 ---"
"$PY" - "$PA_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
print('| idx | 类别 | P1 | P2 | P3 | 最佳提示 |')
print('|---|---|---|---|---|---|')
win = [0, 0, 0]
for r in rows:
    b = r['best']
    k = max(range(3), key=lambda i: b[i])
    win[k] += 1
    print(f"| {r['idx']} | {r['class']} | {b[0]:.3f} <sub>{r['prompts'][0]}</sub> | "
          f"{b[1]:.3f} <sub>{r['prompts'][1]}</sub> | {b[2]:.3f} <sub>{r['prompts'][2]}</sub> | P{k+1} |")
print()
if rows:
    for i in range(3):
        vals = [r['best'][i] for r in rows]
        print(f"P{i+1}: 平均 {statistics.mean(vals):.3f} 中位 {statistics.median(vals):.3f} "
              f"≥0.25 的 {sum(1 for v in vals if v>=0.25)} 条 ≥0.5 的 {sum(1 for v in vals if v>=0.5)} 条")
    print()
    print('各自最优次数:', {f'P{i+1}': win[i] for i in range(3)})
PYEOF

tar czf "$D/pa_results.tgz" -C /root prompt_ab/results.jsonl prompt_ab/pa.log 2>/dev/null
ls -lh "$D/pa_results.tgz" 2>/dev/null
echo "PROMPT_AB_DONE $(date '+%F %T')"
touch "$D/DONE"
maybe_shutdown
