#!/bin/bash
# 小规模调试：跑几条，打印每簇的 support/cohesion/score 与真实 IoU
set -u
IDX="${1:-9,234,107,158}"
K="${2:-12}"
export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export POOL_OUT=/root/pool/smoke.jsonl
export POOL_K=$K
mkdir -p /root/pool
cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/pool_offline_eval.py "$IDX" /root/anno_250_with_gt.json
echo "=== 每簇诊断（score 降序，前 8 个）==="
/root/autodl-tmp/tabenv/bin/python - "$POOL_OUT" <<'PYEOF'
import json, sys
for line in open(sys.argv[1], encoding='utf-8'):
    if not line.strip():
        continue
    r = json.loads(line)
    print(f"idx={r['idx']:>3} cls={r['class']:<12} 候选={r['n_cand']:>3} 簇={r['n_clusters']:>2} "
          f"选中V2={r['v2']:.3f} base={r.get('base')}")
    for c in r.get('clusters', []):
        print(f"     sup={c['sup']:>2} coh={c['coh']:.2f} score={c['score']:>6.2f} "
              f"真IoU={c['iou']:.3f} 成员={c['n']}")
PYEOF
