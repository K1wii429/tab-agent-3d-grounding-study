#!/bin/bash
# M1+M2：多帧候选池化 + 3D 投票，离线评估（不跑 agent，不花 API）
set -u
D=/root/pool
mkdir -p "$D"
LOG=$D/pool.log
exec > >(tee -a "$LOG") 2>&1
echo "================ POOL M2 START $(date '+%F %T') ================"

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
export POOL_OUT="$D/results.jsonl" POOL_K="${POOL_K:-16}" POOL_TAU="${POOL_TAU:-0.25}"
export POOL_TRIM="${POOL_TRIM:-0.01}" POOL_MINSUP="${POOL_MINSUP:-2}" POOL_MAXCAND="${POOL_MAXCAND:-20}"

# 样本：54 条零分 + 20 条基线成功（检查会不会弄坏原本对的）
ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"
GOOD="2,16,19,21,27,52,71,74,78,101,103,110,113,128,129,142,146,150,151,175"
IDX="$ZEROS,$GOOD"
echo "样本：54 条零分 + 20 条成功 = 74 条；K=$POOL_K"

"$PY" -u /root/pool_offline_eval.py "$IDX" /root/anno_250_with_gt.json
echo "主流程退出码 $?"

echo "--- 汇总 ---"
"$PY" - "$POOL_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
zero_ids = set(int(x) for x in "9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242".split(','))
Z = [r for r in rows if r['idx'] in zero_ids]
G = [r for r in rows if r['idx'] not in zero_ids]
def rep(name, rs):
    if not rs:
        print(f'{name}: 无数据'); return
    print(f'\n### {name}（n={len(rs)}）')
    print('| 口径 | 平均 IoU | acc@0.25 | acc@0.5 |')
    print('|---|---|---|---|')
    for key, lab in (('base','基线（agent 实际）'), ('v1','池化 V1（中位数融合）'), ('v2','池化 V2（点并集）')):
        vals = [r[key] for r in rs if r.get(key) is not None]
        if not vals: continue
        print(f'| {lab} | {statistics.mean(vals):.3f} | {100*sum(1 for v in vals if v>=.25)/len(vals):.1f}% | {100*sum(1 for v in vals if v>=.5)/len(vals):.1f}% |')
    up = sum(1 for r in rs if r.get('base') is not None and r.get('v2',0) > r['base']+0.05)
    dn = sum(1 for r in rs if r.get('base') is not None and r.get('v2',0) < r['base']-0.05)
    print(f'\nV2 vs 基线：变好 {up} 条，变差 {dn} 条')
rep('零分样本（54）', Z)
rep('原本成功样本（20）', G)
PYEOF

tar czf "$D/pool_results.tgz" -C /root pool/results.jsonl pool/pool.log 2>/dev/null
ls -lh "$D/pool_results.tgz" 2>/dev/null
echo "POOL_DONE $(date '+%F %T')"
touch "$D/DONE"
maybe_shutdown
