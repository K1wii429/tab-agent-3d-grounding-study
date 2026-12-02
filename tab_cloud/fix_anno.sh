#!/bin/bash
rm -rf '/root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json'
mkdir -p /root/autodl-tmp/tab_cloud/data/scanref
mv -f /root/anno_250.json /root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json
ls -la /root/autodl-tmp/tab_cloud/data/scanref/
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json
p = '/root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json'
d = json.load(open(p))
print('anno ok: 条数=%d 场景=%d' % (len(d), len({x['scene_id'] for x in d})))
print('sample:', d[0])
PY
ls -la /root/autodl-tmp/tab_cloud/download_scenes_bulk.py
