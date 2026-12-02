#!/bin/bash
# 实验 E：逐帧掩码统计（用于寻找"视角质量"的免费信号）
set -u
D=/root/fe
mkdir -p "$D"
LOG=$D/fe.log
exec > >(tee -a "$LOG") 2>&1
echo "================ FRAME STATS START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export FE_OUT=$D/frames.jsonl
export FE_K="${1:-24}"

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/frame_stats.py "$ZEROS" /root/anno_250_with_gt.json
echo "退出码 $?"
echo "FE_DONE $(date '+%F %T')"
