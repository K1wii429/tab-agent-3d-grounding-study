#!/bin/bash
# 关系过滤器：冒烟 / 全量
set -u
D=/root/rr
mkdir -p "$D"
export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export RR_OUT=$D/results.jsonl
export RR_K="${1:-20}"

IDX="${2:-9,17,25,63,72,107,122,130,158,186,232,234,240,242,10,11,31,34,48,55}"
cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/relation_filter.py "$IDX" /root/anno_250_with_gt.json 2>&1 | grep -aE '\[rr\]|Traceback|Error' | tail -25
echo "--- 结果 ---"
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json, statistics
rows = [json.loads(l) for l in open('/root/rr/results.jsonl', encoding='utf-8') if l.strip() and 'oracle' in json.loads(l)]
if not rows:
    print('无数据'); raise SystemExit
print(f"{'idx':>4} {'锚点':<18} {'关系':<22} {'oracle':>7} {'sam1':>6} {'rel':>6}")
for r in rows:
    print(f"{r['idx']:>4} {str(r['anchors']):<18} {str(r['rels'])[:22]:<22} "
          f"{r['oracle']:>7.3f} {r['sam1_iou']:>6.3f} {r['rel_iou']:>6.3f}")
print()
for k, lab in (('oracle','神谕'), ('sam1_iou','SAM top1'), ('rel_iou','关系过滤')):
    v = [r[k] for r in rows]
    print(f'{lab:<10} 平均 {statistics.mean(v):.3f}  acc@0.25 {100*sum(1 for x in v if x>=.25)/len(v):.1f}%  acc@0.5 {100*sum(1 for x in v if x>=.5)/len(v):.1f}%')
print(f"\n解析出锚点的 {sum(1 for r in rows if r['anchors'])}/{len(rows)}；关系真正起作用 {sum(1 for r in rows if r['used'])}/{len(rows)}")
PY
