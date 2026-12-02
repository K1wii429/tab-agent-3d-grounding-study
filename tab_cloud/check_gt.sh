#!/bin/bash
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json, os

anno = json.load(open('/root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json'))
DS = '/root/autodl-tmp/scannet-dataset'

# 论文代码的取 gt 方式：aggregation.json 的 segGroups 按位置索引 object_id
bad = []
for a in anno:
    dd = os.path.join(DS, a['scene_id'])
    agg_p = None
    for f in os.listdir(dd):
        if f.endswith('.aggregation.json'):
            agg_p = os.path.join(dd, f)
    if not agg_p:
        bad.append((a['scene_id'], a['object_id'], 'no aggregation.json'))
        continue
    agg = json.load(open(agg_p))
    groups = agg.get('segGroups', [])
    oid = int(a['object_id'])
    if oid >= len(groups):
        bad.append((a['scene_id'], a['object_id'], 'out of range %d' % len(groups)))
        continue
    # 该位置对应的 objectId 是否就是它（论文假设位置==objectId）
    if int(groups[oid].get('objectId', -1)) != oid:
        bad.append((a['scene_id'], a['object_id'], 'pos mismatch -> %s' % groups[oid].get('objectId')))

print('标注 %d 条，gt 可解析 %d 条，异常 %d 条' % (len(anno), len(anno) - len(bad), len(bad)))
for b in bad[:15]:
    print('   ', b)
PY
