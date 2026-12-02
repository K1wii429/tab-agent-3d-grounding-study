#!/bin/bash
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json, os

anno = json.load(open('/root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json'))
scenes = sorted({a['scene_id'] for a in anno})
FR = '/root/autodl-tmp/scannet-frames'
DS = '/root/autodl-tmp/scannet-dataset'

bad = []
tot_frames = 0
for s in scenes:
    fd = os.path.join(FR, s)
    dd = os.path.join(DS, s)
    nf = len([f for f in os.listdir(fd) if f.endswith('.jpg')]) if os.path.isdir(fd) else 0
    tot_frames += nf
    files = os.listdir(dd) if os.path.isdir(dd) else []
    has = {
        'ply': any(f.endswith('.ply') for f in files),
        'txt': any(f.endswith('.txt') for f in files),
        'segs': any('segs.json' in f for f in files),
        'agg': any('aggregation.json' in f for f in files),
    }
    if nf < 50 or not all(has.values()):
        bad.append((s, nf, has, len(files)))

print('场景总数 %d，帧总数 %d' % (len(scenes), tot_frames))
if bad:
    print('!! 数据不全的场景 %d 个:' % len(bad))
    for b in bad[:15]:
        print('   ', b)
else:
    print('全部场景数据齐全 ✓')

# 每条查询的目标 instance 是否在 segs.json 里
missing_inst = []
for a in anno:
    segs_path = None
    dd = os.path.join(DS, a['scene_id'])
    for f in os.listdir(dd):
        if f.endswith('.segs.json'):
            segs_path = os.path.join(dd, f)
    if not segs_path:
        continue
    segs = json.load(open(segs_path))
    ids = {str(g['instanceId']) for g in segs.get('segGroups', [])}
    if str(a['object_id']) not in ids:
        missing_inst.append((a['scene_id'], a['object_id']))
print('instance 缺失的查询条数: %d' % len(missing_inst))
for m in missing_inst[:10]:
    print('   ', m)
PY
