#!/bin/bash
# Idea 2 诊断：三维序数排序是否成立
set -u
D=/root/or
mkdir -p "$D"
LOG=$D/or.log
exec > >(tee -a "$LOG") 2>&1
echo "================ ORDINAL PROBE START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export OR_OUT=$D/results.jsonl
export OR_K="${1:-12}"

IDX="9,17,31,70,80,88,121,122,130,165"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/ordinal_probe.py "$IDX" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$OR_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip() and 'axes' in json.loads(l)]
if not rows: print('无数据'); raise SystemExit
print(f'有效 {len(rows)} 条\n')
names = ['cam_right', 'cam_right_neg', 'room_x', 'room_z']
print('| 参考系 | 选中 GT 的条数 | 平均选中 IoU | GT 排名中位数 |')
print('|---|---|---|---|')
for nm in names:
    vals = [r['axes'][nm] for r in rows if nm in r['axes'] and r['axes'][nm]['rank'] > 0]
    if not vals: continue
    hit = sum(1 for v in vals if v['hit'])
    iou = statistics.mean([v['iou'] for v in vals])
    rk = statistics.median([v['rank'] for v in vals])
    print(f'| {nm} | **{hit}/{len(vals)}** | {iou:.3f} | {rk:.0f} |')
orc = [r['oracle'] for r in rows]
print(f'| 帧内神谕（排序再好也超不过） | — | **{statistics.mean(orc):.3f}** | — |')
print('\n逐条明细：')
for r in rows:
    ax = ' '.join(f"{nm}:R{r['axes'][nm]['rank']}{'✅' if r['axes'][nm]['hit'] else ''}"
                  for nm in names if nm in r['axes'])
    print(f"  idx={r['idx']:>3} k={r['k']} n={r['n_cand']:>2} oracle={r['oracle']:.3f} {ax}")
PYEOF

tar czf "$D/or.tgz" -C /root or/results.jsonl or/or.log 2>/dev/null
echo "OR_DONE $(date '+%F %T')"
