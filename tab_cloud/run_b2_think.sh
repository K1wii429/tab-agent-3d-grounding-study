#!/usr/bin/env bash
set -euo pipefail

PY=/root/autodl-tmp/tabenv/bin/python
CLOUD_DIR=/root/autodl-tmp/tab_cloud
RES250=/root/autodl-tmp/results_full250/results.jsonl
export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n ')"
export DASHSCOPE_BASE_URL=https://tokendance.space/gateway/v1
export RC_MODEL=api:qwen3.5-35b-a3b
export TAB_THINKING=1
export TAB_IMG_MAX_SIDE=800
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0
export RC_OUT=/root/autodl-tmp/b6_results/results_b2_a3b_think_54.jsonl
export RC_IMGDIR=/root/autodl-tmp/b6_results/imgs_b2_think

echo "=== B2-THINK START $(date '+%F %T') ==="
IDX=$($PY -c "import json; rows=[json.loads(l) for l in open('$RES250') if l.strip()]; print(','.join(str(r['idx']) for r in sorted(rows, key=lambda x:x['idx']) if r.get('type')=='multiple' and float(r.get('iou',0))==0.0))")
$PY -u "$CLOUD_DIR/gt_fullframe_pick.py" "$IDX" /root/anno_250_with_gt.json
$PY -u "$CLOUD_DIR/analyze_b3.py" /root/rb/results_full_v2_54.jsonl "$RC_OUT" | tee /root/autodl-tmp/b6_results/summary_b2_a3b_think.txt
echo "=== B2-THINK DONE $(date '+%F %T') ==="
