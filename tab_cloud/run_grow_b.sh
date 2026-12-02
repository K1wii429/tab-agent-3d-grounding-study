#!/bin/bash
# Idea 1 变体 B：保守生长（与 v1 对比）
set -u
D=/root/gr
mkdir -p "$D"
LOG=$D/gb.log
exec > >(tee -a "$LOG") 2>&1
echo "================ GROW-B START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export GB_OUT=$D/results_b.jsonl
export GB_K="${1:-24}"

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/grow_derisk2.py "$ZEROS" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$GB_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip() and 'best_orig' in json.loads(l)]
if not rows: print('无数据'); raise SystemExit
o=[r['best_orig'] for r in rows]; g=[r['best_grown'] for r in rows]
ro=[r['real_orig'] for r in rows]; rg=[r['real_grown'] for r in rows]
print(f'有效 {len(rows)} 条\n')
print('| 口径 | 平均 IoU | acc@0.25 | acc@0.5 |')
print('|---|---|---|---|')
for lab,v in (('生长前（最佳候选）',o),('保守生长后',g),('生长前（SAM top1）',ro),('保守生长后（现实）',rg)):
    print(f'| {lab} | {statistics.mean(v):.3f} | {100*sum(1 for x in v if x>=.25)/len(v):.1f}% | {100*sum(1 for x in v if x>=.5)/len(v):.1f}% |')
print(f'\n神谕 >=0.5：生长前 {sum(1 for x in o if x>=.5)} -> 生长后 {sum(1 for x in g if x>=.5)}')
print(f'变差(>0.05)：{sum(1 for r in rows if r["best_grown"]<r["best_orig"]-0.05)} 条；变好：{sum(1 for r in rows if r["best_grown"]>r["best_orig"]+0.05)} 条')
band=[r for r in rows if 0.25<=r['best_orig']<0.5]
print(f'\n0.25-0.5 档 {len(band)} 条，跨过 0.5 的 {sum(1 for r in band if r["best_grown"]>=.5)} 条')
for r in band:
    print(f"   idx={r['idx']:>3} {r['best_orig']:.3f} -> {r['best_grown']:.3f} (吸{r['absorbed']})")
PYEOF

tar czf "$D/gb.tgz" -C /root gr/results_b.jsonl gr/gb.log 2>/dev/null
echo "GB_DONE $(date '+%F %T')"
