#!/bin/bash
# 每帧 VLM 选 ID + 跨帧 3D 投票：冒烟 / 全量
set -u
D=/root/vp
mkdir -p "$D/frames"
export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export FV_OUT=$D/frame_vote.jsonl
export FV_IMGDIR=$D/frames
export FV_K="${1:-24}"
export FV_F="${2:-8}"
export FV_MODEL="${3:-api:qwen3.5-35b-a3b}"
export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=256
export TAB_GEN_TEMPERATURE=0

IDX="${4:-234,232,199,107,158}"
cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/vlm_frame_vote.py "$IDX" /root/anno_250_with_gt.json 2>&1 | grep -aE '\[fv\]|HTTP|Traceback' | tail -12
echo "--- 结果 ---"
cat "$FV_OUT" 2>/dev/null | tail -6
