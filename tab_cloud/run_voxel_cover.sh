#!/bin/bash
# 体素覆盖选帧 + GPE-lite 的离线验证（免训练、不花 API）
set -u
D=/root/vc
mkdir -p "$D"
LOG=$D/vc.log
exec > >(tee -a "$LOG") 2>&1
echo "================ VOXEL-COVER START $(date '+%F %T') ================"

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
export VC_OUT="$D/results.jsonl" VC_K="${VC_K:-24}" VC_VOXEL="${VC_VOXEL:-0.08}"
export VC_MAXCAND="${VC_MAXCAND:-15}" VC_MAXPTS="${VC_MAXPTS:-1500}" VC_OVERLAP="${VC_OVERLAP:-0.3}"

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"
GOOD="2,16,19,21,27,52,71,74,78,101,103,110,113,128,129,142,146,150,151,175"

echo "先跑 6 条冒烟（3 零分 + 3 成功）..."
"$PY" -u /root/voxel_cover.py "234,158,107,2,16,19" /root/anno_250_with_gt.json
echo "冒烟退出码 $?"

echo ""
echo "冒烟结果（若 v_union 明显高于 base，则继续全量；否则先看日志）"
tail -8 "$D/vc.log" | tr -d '\r'

# 冒烟通过则继续全量（由外部决定；这里默认继续）
echo ""
echo "================ 全量：54 零分 + 20 成功 ================"
"$PY" -u /root/voxel_cover.py "$ZEROS,$GOOD" /root/anno_250_with_gt.json
echo "全量退出码 $?"

echo "--- 汇总 ---"
"$PY" - "$VC_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
zero_ids = set(int(x) for x in "9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242".split(','))
def rep(name, rs):
    if not rs: return
    print(f'\n### {name}（n={len(rs)}）')
    print('| 口径 | 平均 IoU | acc@0.25 | acc@0.5 |')
    print('|---|---|---|---|')
    for key, lab in (('base','基线（agent 实际）'), ('oracle','神谕（全帧最佳候选）'), ('v_single','体素覆盖+打分（单框）'), ('v_union','体素覆盖+打分（体素并集）')):
        vals = [r[key] for r in rs if r.get(key) is not None]
        if not vals: continue
        print(f'| {lab} | {statistics.mean(vals):.3f} | {100*sum(1 for v in vals if v>=.25)/len(vals):.1f}% | {100*sum(1 for v in vals if v>=.5)/len(vals):.1f}% |')
    if rs and rs[0].get('base') is not None:
        up = sum(1 for r in rs if r.get('v_union',0) > (r.get('base') or 0)+0.05)
        dn = sum(1 for r in rs if r.get('v_union',0) < (r.get('base') or 0)-0.05)
        print(f'\n体素并集 vs 基线：变好 {up}，变差 {dn}')
a = [r for r in rows if r['idx'] in zero_ids]
b = [r for r in rows if r['idx'] not in zero_ids]
rep('零分样本', a); rep('原本成功样本', b)
if rows:
    rk = [r['pick_rank_by_iou'] for r in rows if 'pick_rank_by_iou' in r]
    if rk:
        print(f"\n选中候选的真实排名（0=最佳）：中位 {statistics.median(rk):.0f}，"
              f"由好到差排名≤2 的占 {100*sum(1 for x in rk if x<=2)/len(rk):.0f}%")
PYEOF

tar czf "$D/vc_results.tgz" -C /root vc/results.jsonl vc/vc.log 2>/dev/null
ls -lh "$D/vc_results.tgz" 2>/dev/null
echo "VC_DONE $(date '+%F %T')"
touch "$D/DONE"
maybe_shutdown
