#!/bin/bash
# 组件 ①：多帧掩码整合成实例，测天花板是否保住
set -u
D=/root/mg
mkdir -p "$D"
LOG=$D/mg.log
exec > >(tee -a "$LOG") 2>&1
echo "================ MASK CONSOLIDATE START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export MG_OUT=$D/results.jsonl
export MG_K="${1:-24}"

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/mask_consolidate.py "$ZEROS" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$MG_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip() and 'results' in json.loads(l)]
if not rows: print('无数据'); raise SystemExit
n = len(rows)
print(f'有效 {n} 条\n')
sb = [r['single_best'] for r in rows]
print(f"基线（不做整合，全部掩码里的最佳）：acc@0.5 = {100*sum(1 for x in sb if x>=.5)/n:.1f}%  ({sum(1 for x in sb if x>=.5)}/{n})")
print(f"参考：跨帧神谕 27.8% (15/54)；单帧 5.9%\n")
print('| τ | 融合规则 | 平均最佳簇 IoU | acc@0.5 | 条数 |')
print('|---|---|---|---|---|')
for tau in ('0.15', '0.25', '0.35'):
    for rule in ('union', 'median', 'topsam'):
        v = [r['results'][tau][rule] for r in rows]
        c = sum(1 for x in v if x >= .5)
        print(f"| {tau} | {rule} | {statistics.mean(v):.3f} | {100*c/n:.1f}% | {c}/{n} |")
print()
cl = [statistics.mean([r['results'][t]['n_clusters'] for r in rows]) for t in ('0.15','0.25','0.35')]
nm = statistics.mean([r['n_mask'] for r in rows])
print(f"平均掩码数 {nm:.0f}；平均簇数：τ0.15={cl[0]:.0f}  τ0.25={cl[1]:.0f}  τ0.35={cl[2]:.0f}")
print('\n判据：任一组合的 acc@0.5 >= 12 条（接近 15 条神谕）=> 整合没丢天花板')
PYEOF

tar czf "$D/mg.tgz" -C /root mg/results.jsonl mg/mg.log 2>/dev/null
echo "MG_DONE $(date '+%F %T')"
