#!/bin/bash
# 网格对比选候选：小规模冒烟 / 全量
set -u
D=/root/vp
mkdir -p "$D/grids"
export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export GP_OUT=$D/grid_results.jsonl
export GP_IMGDIR=$D/grids
export GP_K="${1:-24}"
export GP_TOPN="${2:-10}"
export GP_MODEL="${3:-api:qwen3.5-35b-a3b}"
export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=256
export TAB_GEN_TEMPERATURE=0

IDX="${4:-234,158,107,232,199}"
cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/vlm_grid_pick.py "$IDX" /root/anno_250_with_gt.json 2>&1 | grep -aE '\[gp\]|HTTP|Traceback' | tail -12
echo "--- 结果 ---"
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json
for l in open('/root/vp/grid_results.jsonl', encoding='utf-8'):
    if not l.strip():
        continue
    r = json.loads(l)
    if 'oracle' not in r:
        print(r); continue
    print("idx=%3d n=%3d oracle=%.3f pick=%s iou=%.3f 对错=%s top=%s" % (
        r['idx'], r['n'], r['oracle'], r['pick'], r['pick_iou'], r['pick_ok'], r['top_ious']))
    if r.get('why'):
        print("     理由:", r['why'])
PY
