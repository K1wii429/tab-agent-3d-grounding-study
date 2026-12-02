#!/bin/bash
# 全量：54 零分 + 20 成功，K=24 体素覆盖，统计神谕上界与 SAM 排名
set -u
D=/root/vc
mkdir -p "$D"
LOG=$D/vc_full.log
exec > >(tee -a "$LOG") 2>&1
echo "================ VC FULL START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export VC_OUT=$D/results.jsonl
export VC_K="${VC_K:-24}"

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"
GOOD="2,16,19,21,27,52,71,74,78,101,103,110,113,128,129,142,146,150,151,175"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/voxel_cover.py "$ZEROS,$GOOD" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$VC_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
ZERO = set(int(x) for x in "9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242".split(','))
def rep(name, rs):
    if not rs:
        return
    print(f'\n### {name}（n={len(rs)}）')
    print('| 口径 | 平均 IoU | acc@0.25 | acc@0.5 |')
    print('|---|---|---|---|')
    for key, lab in (('base','基线（agent 实际）'), ('oracle','神谕：全帧最佳候选')):
        vals = [r[key] for r in rs if r.get(key) is not None]
        if not vals: continue
        print(f'| {lab} | {statistics.mean(vals):.3f} | {100*sum(1 for v in vals if v>=.25)/len(vals):.1f}% | {100*sum(1 for v in vals if v>=.5)/len(vals):.1f}% |')
    rk = [r['rank_of_best_by_sam'] for r in rs if r.get('rank_of_best_by_sam') is not None]
    if rk:
        for k in (3, 5, 10, 15):
            print(f'- 最佳候选落在 SAM 前 {k} 名内：{sum(1 for x in rk if x<k)}/{len(rk)} 条')
rep('零分样本', [r for r in rows if r['idx'] in ZERO])
rep('原本成功样本', [r for r in rows if r['idx'] not in ZERO])
PYEOF

tar czf "$D/vc_full.tgz" -C /root vc/results.jsonl vc/vc_full.log 2>/dev/null
ls -lh "$D/vc_full.tgz" 2>/dev/null
echo "VC_FULL_DONE $(date '+%F %T')"
echo "VC_FULL_DONE"
