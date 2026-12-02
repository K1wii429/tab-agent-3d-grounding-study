#!/bin/bash
# 全量 54 条：plus 在"每帧 VLM 选 ID + 跨帧投票"下的救回率
set -u
D=/root/vp
mkdir -p "$D/frames"
export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export FV_OUT=$D/frame_vote_full.jsonl
export FV_IMGDIR=$D/frames
export FV_K=24
export FV_F=8
export FV_MODEL=api:qwen3-vl-plus
export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=256
export TAB_GEN_TEMPERATURE=0
export TAB_USAGE_LOG=$D/usage_plus.jsonl

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/vlm_frame_vote.py "$ZEROS" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$FV_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip() and 'oracle' in json.loads(l)]
if not rows:
    print('无数据'); raise SystemExit
o = [r['oracle'] for r in rows]; v = [r['vote_iou'] for r in rows]
print(f'有效样本 {len(rows)} 条')
print('| 口径 | 平均 IoU | acc@0.25 | acc@0.5 |')
print('|---|---|---|---|')
for lab, x in (('神谕：全帧最佳候选', o), ('plus 投票结果', v)):
    print(f'| {lab} | {statistics.mean(x):.3f} | {100*sum(1 for t in x if t>=.25)/len(x):.1f}% | {100*sum(1 for t in x if t>=.5)/len(x):.1f}% |')
n5 = sum(1 for t in v if t >= .5)
print()
print(f'救回（IoU>=0.5）：{n5} 条 / {len(rows)}')
print(f'若这 {n5} 条补进 multiple(158)：acc@0.5 约 {31.6 + n5/158*100:.1f}%')
print(f'平均每条的帧投票分布：选帧数中位 {statistics.median([r["n_pick"] for r in rows]):.0f}')
PYEOF

tar czf "$D/fv_full.tgz" -C /root vp/frame_vote_full.jsonl vp/usage_plus.jsonl 2>/dev/null
ls -lh "$D/fv_full.tgz"
echo "FV_FULL_DONE $(date '+%F %T')"
