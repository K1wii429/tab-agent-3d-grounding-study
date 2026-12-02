#!/bin/bash
cd /root/autodl-tmp/tab-agent || exit 1
export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export VC_OUT=/root/vc/smoke2.jsonl
export VC_K=${1:-24}
/root/autodl-tmp/tabenv/bin/python -u /root/voxel_cover.py "234,158,107,16,19" /root/anno_250_with_gt.json 2>&1 | grep -a '\[vc\]' | tail -8

echo "--- 排名诊断 ---"
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json
for l in open('/root/vc/smoke2.jsonl', encoding='utf-8'):
    if not l.strip():
        continue
    r = json.loads(l)
    print("idx=%3d n=%3d oracle=%.3f top3img=%.3f | 最佳候选排名: 我们的score=%s SAM=%s | base=%s" % (
        r['idx'], r['n'], r['oracle'], r.get('oracle_top3_mean', 0),
        r.get('rank_of_best_by_score'), r.get('rank_of_best_by_sam'),
        round(r['base'], 3) if r.get('base') is not None else None))
PY
