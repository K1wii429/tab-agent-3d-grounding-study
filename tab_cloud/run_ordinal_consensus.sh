#!/bin/bash
# Idea 2 完整机制：每帧序数求解 + 跨帧 3D 共识
set -u
D=/root/or
mkdir -p "$D"
LOG=$D/oc.log
exec > >(tee -a "$LOG") 2>&1
echo "================ ORDINAL CONSENSUS START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export OC_OUT=$D/results_consensus.jsonl
export OC_K="${1:-24}"

IDX="9,17,31,70,80,88,121,122,130,165"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/ordinal_consensus.py "$IDX" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$OC_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip() and 'consensus_iou' in json.loads(l)]
if not rows: print('无数据'); raise SystemExit
print(f'有效 {len(rows)} 条\n')
print('| 口径 | 平均 IoU | acc@0.25 | acc@0.5 |')
print('|---|---|---|---|')
for k, lab in (('oracle','帧内神谕（上界）'), ('best_single_iou','单帧第k个·最佳'),
               ('consensus_iou','跨帧共识（本方法）')):
    v = [r[k] for r in rows]
    print(f'| {lab} | {statistics.mean(v):.3f} | {100*sum(1 for x in v if x>=.25)/len(v):.1f}% | {100*sum(1 for x in v if x>=.5)/len(v):.1f}% |')
print()
for r in rows:
    print(f"  idx={r['idx']:>3} k={r['k']:>2} 帧={r['n_frames_ok']:>2} 簇={r['n_groups']:>2} 票={r['votes']:>2} "
          f"共识={r['consensus_iou']:.3f} 单帧最佳={r['best_single_iou']:.3f} 神谕={r['oracle']:.3f}")
PYEOF

tar czf "$D/oc.tgz" -C /root or/results_consensus.jsonl or/oc.log 2>/dev/null
echo "OC_DONE $(date '+%F %T')"
