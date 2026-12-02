#!/bin/bash
# VLM 选候选：小规模冒烟（默认 2 条 × top5）
set -u
D=/root/vp
mkdir -p "$D/imgs"
export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export VP_OUT=$D/smoke.jsonl
export VP_IMGDIR=$D/imgs
export VP_K="${1:-12}"
export VP_TOPN="${2:-5}"
export VP_MODEL="${3:-api:qwen3.5-35b-a3b}"
export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=256
export TAB_GEN_TEMPERATURE=0

IDX="${4:-234,158}"
cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/vlm_pick_test.py "$IDX" /root/anno_250_with_gt.json 2>&1 | grep -aE '\[vp\]|HTTP|Traceback' | tail -12
echo "--- 结果 ---"
cat "$VP_OUT" 2>/dev/null | tail -5
