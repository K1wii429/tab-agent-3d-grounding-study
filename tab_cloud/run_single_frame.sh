#!/bin/bash
# 实验 D：单帧 SAM3 候选（整帧标注）+ VLM 选择
set -u
D=/root/sd
mkdir -p "$D/imgs"
LOG=$D/sd.log
exec > >(tee -a "$LOG") 2>&1
echo "================ SINGLE-FRAME PICK START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export SD_OUT=$D/results.jsonl
export SD_IMGDIR=$D/imgs
export SD_K="${1:-16}"
export SD_MODEL="${2:-api:qwen3.5-35b-a3b}"
export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=0 TAB_IMG_MAX_SIDE=800 TAB_API_MAX_TOKENS=256 TAB_GEN_TEMPERATURE=0

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/single_frame_pick.py "$ZEROS" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$SD_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip() and 'pick_iou' in json.loads(l)]
if not rows: print('无数据'); raise SystemExit
n = len(rows)
pi = [r['pick_iou'] for r in rows]; bi = [r['best_iou'] for r in rows]
print(f'有效 {n} 条\n')
print('| 口径 | 平均 IoU | acc@0.25 | acc@0.5 |')
print('|---|---|---|---|')
print(f"| 单帧 SAM3 + VLM 选择（本实验） | {statistics.mean(pi):.3f} | {100*sum(1 for x in pi if x>=.25)/n:.1f}% | {100*sum(1 for x in pi if x>=.5)/n:.1f}% |")
print(f"| 同帧内最佳掩码（上界） | {statistics.mean(bi):.3f} | {100*sum(1 for x in bi if x>=.25)/n:.1f}% | {100*sum(1 for x in bi if x>=.5)/n:.1f}% |")
print()
print('对照：')
print('  现有 pipeline（逐帧、只看2帧）  acc@0.5 = 3.7%')
print('  B2（GT 实例 + 整帧标注）        acc@0.5 = 37.5%')
print()
print('判读：')
a = 100*sum(1 for x in pi if x>=.5)/n
print(f'  本次 acc@0.5 = {a:.1f}%')
print('  >=25% -> 差距主要来自"帧数/呈现"，改动小；<10% -> 差距来自掩码质量，需多帧整合')
PYEOF

tar czf "$D/sd.tgz" -C /root sd/results.jsonl sd/sd.log 2>/dev/null
echo "SD_DONE $(date '+%F %T')"
