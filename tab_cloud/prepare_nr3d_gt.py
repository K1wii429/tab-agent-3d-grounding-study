# -*- coding: utf-8 -*-
"""根据官方 nr3d_val_250_refined.json 与 ScanNet 场景生成带 gt_bbox 的标准评测文件，
与 ScanRefer 的 anno_250_with_gt.json 字段 100% 同构，直接复用 e2e_harness_eval.py。
"""
import argparse
import json
import os
import sys

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
sys.path.insert(0, TAB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nr3d_json', default='/root/autodl-tmp/tab_cloud/data_nr3d/nr3d_val_250_refined.json')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--out', default='/root/nr3d_250_with_gt.json')
    args = ap.parse_args()

    from datasets.nr3d import load_bboxes, read_axis_alignment

    raw = json.load(open(args.nr3d_json, encoding='utf-8'))
    scene_cache = {}
    out_list = []
    missing_scenes = set()

    for idx, item in enumerate(raw):
        sc = item['scene_id']
        sc_path = os.path.join(args.scene_dir, sc)
        if not os.path.isdir(sc_path):
            missing_scenes.add(sc)
            continue
        if sc not in scene_cache:
            ply_p = os.path.join(sc_path, f'{sc}_vh_clean_2.ply')
            seg_p = os.path.join(sc_path, f'{sc}_vh_clean_2.0.010000.segs.json')
            agg_p = os.path.join(sc_path, f'{sc}.aggregation.json')
            txt_p = os.path.join(sc_path, f'{sc}.txt')
            axis = read_axis_alignment(txt_p)
            labels, bboxes = load_bboxes(ply_p, seg_p, agg_p, axis)
            scene_cache[sc] = (labels, bboxes)

        labels, bboxes = scene_cache[sc]
        oid = int(item['object_id'])
        oname = item['object_name'].replace('_', ' ')
        cnt = labels.count(oname)
        gt_bbox = [round(float(x), 5) for x in bboxes[oid].tolist()]

        out_list.append({
            'idx': len(out_list),
            'orig_idx': idx,
            'scene_id': sc,
            'object_id': oid,
            'object_name': oname,
            'description': item['description'].strip(),
            'type': 'multiple' if cnt > 1 else 'unique',
            'easy_or_hard': item.get('easy_or_hard', 'unknown'),
            'dep_or_indep': item.get('dep_or_indep', 'unknown'),
            'gt_bbox': gt_bbox,
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out_list, f, ensure_ascii=False, indent=2)
    print(f"[prepare_nr3d] 输出 {len(out_list)}/{len(raw)} 条至 {args.out}，缺失场景={len(missing_scenes)}")
    if missing_scenes:
        print("  缺失场景:", sorted(missing_scenes)[:10])


if __name__ == '__main__':
    main()
