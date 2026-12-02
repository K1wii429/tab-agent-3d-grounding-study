#!/bin/bash
# 实验 F：跨帧候选投影到同一画布 + VLM 选择
set -u
D=/root/cf
mkdir -p "$D/imgs"
LOG=$D/cf.log
exec > >(tee -a "$LOG") 2>&1
echo "================ CROSSFRAME CANVAS START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export CF_OUT=$D/results.jsonl
export CF_IMGDIR=$D/imgs
export CF_K="${1:-20}"
export CF_MODEL="${2:-api:qwen3.5-35b-a3b}"
export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=0 TAB_IMG_MAX_SIDE=800 TAB_API_MAX_TOKENS=256 TAB_GEN_TEMPERATURE=0
export TAB_USAGE_LOG=$D/usage.jsonl

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/crossframe_canvas.py "$ZEROS" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$CF_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip() and 'pick_iou' in json.loads(l)]
if not rows: print('无数据'); raise SystemExit
n = len(rows)
pi = [r['pick_iou'] for r in rows]; vo = [r['vis_oracle'] for r in rows]
print(f'有效 {n} 条\n')
print('| 口径 | 平均 IoU | acc@0.25 | acc@0.5 |')
print('|---|---|---|---|')
print(f"| 跨帧画布 + VLM 选择 | {statistics.mean(pi):.3f} | {100*sum(1 for x in pi if x>=.25)/n:.1f}% | {100*sum(1 for x in pi if x>=.5)/n:.1f}% |")
print(f"| 可见候选池上界 | {statistics.mean(vo):.3f} | {100*sum(1 for x in vo if x>=.25)/n:.1f}% | {100*sum(1 for x in vo if x>=.5)/n:.1f}% |")
print()
print('对照：单帧 SAM3 5.9% | 现有 pipeline 3.7% | GT实例+VLM 37.5% | 24帧神谕 27.8%')
PYEOF

tar czf "$D/cf.tgz" -C /root cf/results.jsonl cf/cf.log 2>/dev/null
echo "CF_DONE $(date '+%F %T')"
