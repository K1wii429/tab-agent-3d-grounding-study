#!/bin/bash
# 视频追踪探针：先自省 API，再尝试追踪 2 个场景
set -u
D=/root/vt
mkdir -p "$D"
LOG=$D/probe.log
exec > >(tee -a "$LOG") 2>&1
echo "================ VIDEO TRACK PROBE START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export VT_OUT=$D
export VT_N="${2:-24}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

IDX="${1:-107,158}"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/video_track_probe.py "$IDX" /root/anno_250_with_gt.json
echo "退出码 $?"
echo "PROBE_DONE $(date '+%F %T')"
