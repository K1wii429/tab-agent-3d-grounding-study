#!/bin/bash
A=/root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json
ls -l "$A"
/root/autodl-tmp/tabenv/bin/python - "$A" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("anno entries:", len(d))
print("keys:", list(d[0].keys())[:8])
PY
echo "--- sam3 ---"
ls /root/autodl-tmp/models/sam3 | head -6
echo "--- 旧结果目录 ---"
ls /root/autodl-tmp/results_full250 | wc -l
