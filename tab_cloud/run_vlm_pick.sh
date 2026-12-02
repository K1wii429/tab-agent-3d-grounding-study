#!/bin/bash
# 离线验证：VLM 在 SAM 前 10 候选里选对的概率（54 条零分样本）
set -u
D=/root/vp
mkdir -p "$D" "$D/imgs"
LOG=$D/vp.log
exec > >(tee -a "$LOG") 2>&1
echo "================ VLM-PICK START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export VP_OUT=$D/results.jsonl
export VP_IMGDIR=$D/imgs
export VP_K="${VP_K:-24}"
export VP_TOPN="${VP_TOPN:-10}"
export VP_MODEL="${VP_MODEL:-api:qwen3.5-35b-a3b}"
# API
if [ -f /root/relay_key ]; then
  export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
  export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
fi
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=256
export TAB_GEN_TEMPERATURE=0

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/vlm_pick_test.py "$ZEROS" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$VP_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip() and 'oracle_top10' in json.loads(l)]
if not rows:
    print('无有效数据'); raise SystemExit
print(f'有效样本 {len(rows)} 条')
print('| 口径 | 平均 IoU | acc@0.25 | acc@0.5 |')
print('|---|---|---|---|')
for k, lab in (('oracle_top10','神谕：前10内最佳'), ('vlm_pick_iou','VLM 实际选中')):
    v = [r[k] for r in rows]
    print(f'| {lab} | {statistics.mean(v):.3f} | {100*sum(1 for x in v if x>=.25)/len(v):.1f}% | {100*sum(1 for x in v if x>=.5)/len(v):.1f}% |')
rk = [r['rank_of_best_by_vlm'] for r in rows]
print()
print('最佳候选在 VLM 排名里的位置：')
for k in (0, 1, 2, 3, 5):
    print(f'  第 {k+1} 位以内：{sum(1 for x in rk if x<=k)}/{len(rk)}')
print()
n_best_ok = sum(1 for r in rows if r['vlm_pick_iou'] >= .5)
print(f'VLM 选中且 IoU>=0.5 的：{n_best_ok} 条')
print(f'若把这 {n_best_ok} 条补进 multiple(158)：acc@0.5 约 {31.6 + n_best_ok/158*100:.1f}%')
PYEOF

tar czf "$D/vp.tgz" -C /root vp/results.jsonl vp/vp.log 2>/dev/null
ls -lh "$D/vp.tgz"
echo "VP_DONE $(date '+%F %T')"
