# -*- coding: utf-8 -*-
"""Suite B：构建与当前 115 个 ScanRefer 开发场景严格不相交的 ScanRefer Holdout 验证集。

核心硬约束：
  1. dev_scenes = {x['scene_id'] for x in dev_anno}，要求 len(holdout_scenes & dev_scenes) == 0；
  2. 按 unique / multiple 比例分层抽样（seed=2026），并跨所有剩余 ScanNet val 场景轮询均匀铺开；
  3. 同步输出：
     - scanrefer_holdout_250.json（字段与 anno_250_with_gt.json 兼容）
     - scenes_holdout_250.txt（供 download_scenes_bulk.py 下载对应 ScanNet val 场景）
     - scanrefer_holdout_250.json.manifest.json（零重叠证明与 SHA-256 校验）
  4. 支持 --attach_gt_only 模式，在 AutoDL 下载完场景后用 datasets.scanref.load_bboxes 挂载精确 gt_bbox。
"""
import argparse
import hashlib
import json
import os
import random
import sys

TAB = os.environ.get('TAB_DIR', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'TAB-Agent')))
if TAB not in sys.path:
    sys.path.insert(0, TAB)

PUBLIC_SCANREFER_URLS = [
    'https://raw.githubusercontent.com/daveredrum/ScanRefer/master/data/scanrefer/ScanRefer_filtered_val.json',
    'https://huggingface.co/datasets/WHB139426/Scannet/resolve/main/scanref/ScanRefer_filtered_val.json',
    'https://hf-mirror.com/datasets/WHB139426/Scannet/resolve/main/scanref/ScanRefer_filtered_val.json',
]


def _try_download_scanrefer_val(dest_path):
    import requests
    for url in PUBLIC_SCANREFER_URLS:
        try:
            print(f'[holdout] Trying download: {url}', flush=True)
            r = requests.get(url, timeout=60, allow_redirects=True)
            if r.status_code == 200 and len(r.content) > 10000:
                data = r.json()
                if isinstance(data, list) and len(data) > 1000:
                    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
                    with open(dest_path, 'wb') as f:
                        f.write(r.content)
                    print(f'[holdout] Downloaded {len(data)} entries -> {dest_path}', flush=True)
                    return True
        except Exception as e:
            print(f'[holdout] Download attempt failed ({url}): {e}', flush=True)
    return False


def _infer_split_types(rows):
    """Estimate unique/multiple from distinct object_ids per (scene_id, object_name) when mesh is absent."""
    by_sc_cls = {}
    for x in rows:
        sc = str(x['scene_id'])
        oname = str(x.get('object_name', 'object')).replace('_', ' ').strip().lower()
        oid = str(x['object_id'])
        by_sc_cls.setdefault((sc, oname), set()).add(oid)
    out = []
    for x in rows:
        t = x.get('type') or x.get('eval_type')
        if t not in ('unique', 'multiple'):
            sc = str(x['scene_id'])
            oname = str(x.get('object_name', 'object')).replace('_', ' ').strip().lower()
            t = 'multiple' if len(by_sc_cls.get((sc, oname), set())) > 1 else 'unique'
        out.append(t)
    return out


def build_holdout_split(dev_anno, raw_val_rows, n=250, seed=2026, nr3d_scenes=None):
    """Build deterministic scene-disjoint stratified holdout split from raw ScanRefer val rows."""
    dev_scenes = {str(x['scene_id']) for x in dev_anno}
    nr3d_set = set(str(s) for s in (nr3d_scenes or []))

    # Only rows strictly outside dev_scenes
    pool = [dict(x) for x in raw_val_rows if str(x['scene_id']) not in dev_scenes]
    if len(pool) < int(n):
        raise ValueError(f'Not enough scene-disjoint rows ({len(pool)}) to sample n={n}')

    inferred_types = _infer_split_types(pool)
    for row, tp in zip(pool, inferred_types):
        row['_inferred_type'] = tp

    # Compute target unique/multiple ratio from pool (matches ScanRefer val distribution)
    pool_unique_ratio = sum(1 for tp in inferred_types if tp == 'unique') / float(len(pool))
    target_unique = min(
        sum(1 for tp in inferred_types if tp == 'unique'),
        int(round(int(n) * pool_unique_ratio)),
    )
    target_multiple = int(n) - target_unique
    avail_mult = sum(1 for tp in inferred_types if tp == 'multiple')
    if target_multiple > avail_mult:
        target_multiple = avail_mult
        target_unique = int(n) - target_multiple

    rng = random.Random(int(seed))

    def _round_robin_pick(items, quota):
        if quota <= 0:
            return []
        by_scene = {}
        for it in items:
            by_scene.setdefault(str(it['scene_id']), []).append(it)
        scenes = sorted(by_scene.keys())
        rng.shuffle(scenes)
        for sc in scenes:
            by_scene[sc].sort(key=lambda r: (str(r['object_id']), str(r.get('ann_id', '')), str(r.get('description', ''))))
            rng.shuffle(by_scene[sc])
        picked = []
        idx_per_sc = {sc: 0 for sc in scenes}
        while len(picked) < quota:
            progressed = False
            for sc in scenes:
                if len(picked) >= quota:
                    break
                pos = idx_per_sc[sc]
                if pos < len(by_scene[sc]):
                    picked.append(by_scene[sc][pos])
                    idx_per_sc[sc] = pos + 1
                    progressed = True
            if not progressed:
                break
        return picked

    unique_items = [r for r in pool if r['_inferred_type'] == 'unique']
    mult_items = [r for r in pool if r['_inferred_type'] == 'multiple']
    selected = _round_robin_pick(unique_items, target_unique) + _round_robin_pick(mult_items, target_multiple)
    selected.sort(key=lambda x: (str(x['scene_id']), int(x['object_id']), str(x.get('description', ''))))

    out_list = []
    for i, r in enumerate(selected):
        sc = str(r['scene_id'])
        oname = str(r.get('object_name', 'object')).replace('_', ' ').strip()
        desc = str(r.get('description', '')).strip()
        rec = {
            'idx': i,
            'scene_id': sc,
            'object_id': str(r['object_id']),
            'object_name': oname,
            'description': desc,
            'type': r['_inferred_type'],
            'in_nr3d_scenes': sc in nr3d_set,
        }
        if 'ann_id' in r:
            rec['ann_id'] = str(r['ann_id'])
        if 'gt_bbox' in r and r['gt_bbox'] is not None:
            rec['gt_bbox'] = r['gt_bbox']
        out_list.append(rec)

    holdout_scenes = sorted({r['scene_id'] for r in out_list})
    overlap = sorted(set(holdout_scenes) & dev_scenes)
    assert len(overlap) == 0, f'Scene overlap violation: {overlap}'

    manifest = {
        'dev_scenes_count': len(dev_scenes),
        'holdout_scenes_count': len(holdout_scenes),
        'overlap_count': len(overlap),
        'n_queries': len(out_list),
        'unique_count': sum(1 for r in out_list if r['type'] == 'unique'),
        'multiple_count': sum(1 for r in out_list if r['type'] == 'multiple'),
        'seed': int(seed),
        'sha256': hashlib.sha256(json.dumps(out_list, sort_keys=True).encode('utf-8')).hexdigest(),
    }
    return out_list, holdout_scenes, manifest


def attach_gt_bboxes(anno_list, scene_dir, dev_anno=None):
    """Attach exact axis-aligned ScanNet GT 3D bboxes via datasets.scanref.load_bboxes."""
    from datasets.scanref import load_bboxes, read_axis_alignment

    if dev_anno is not None:
        dev_scenes = {str(x['scene_id']) for x in dev_anno}
        ho_scenes = {str(x['scene_id']) for x in anno_list}
        overlap = sorted(dev_scenes & ho_scenes)
        assert len(overlap) == 0, f'Refusing to attach GT with scene overlap: {overlap}'

    scene_cache = {}
    out = []
    missing_scenes = sorted({str(x['scene_id']) for x in anno_list if not os.path.isdir(os.path.join(scene_dir, str(x['scene_id'])))})
    if missing_scenes:
        raise FileNotFoundError(f'Missing {len(missing_scenes)} holdout scenes under {scene_dir}: {missing_scenes[:8]}')

    for x in anno_list:
        sc = str(x['scene_id'])
        if sc not in scene_cache:
            sc_p = os.path.join(scene_dir, sc)
            axis = read_axis_alignment(os.path.join(sc_p, f'{sc}.txt'))
            labels, bboxes = load_bboxes(
                os.path.join(sc_p, f'{sc}_vh_clean_2.ply'),
                os.path.join(sc_p, f'{sc}_vh_clean_2.0.010000.segs.json'),
                os.path.join(sc_p, f'{sc}.aggregation.json'),
                axis,
            )
            scene_cache[sc] = (labels, bboxes)
        labels, bboxes = scene_cache[sc]
        oid = int(x['object_id'])
        oname = str(x['object_name']).replace('_', ' ')
        cnt = labels.count(oname)
        rec = dict(x)
        rec['gt_bbox'] = [round(float(v), 5) for v in bboxes[oid].tolist()]
        rec['type'] = 'multiple' if cnt > 1 else 'unique'
        out.append(rec)
    return out


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev_anno', default=os.path.join(base_dir, 'anno_250_with_gt.json'))
    ap.add_argument('--scanrefer_val', default=os.path.join(base_dir, 'holdout_data', 'ScanRefer_filtered_val.json'))
    ap.add_argument('--nr3d_anno', default=os.path.join(base_dir, 'data_nr3d', 'nr3d_val_250_refined.json'))
    ap.add_argument('--scene_dir', default='')
    ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--out_anno', default=os.path.join(base_dir, 'holdout_data', 'scanrefer_holdout_250.json'))
    ap.add_argument('--out_scenes', default=os.path.join(base_dir, 'holdout_data', 'scenes_holdout_250.txt'))
    ap.add_argument('--download', action='store_true')
    ap.add_argument('--attach_gt_only', action='store_true')
    args = ap.parse_args()

    dev_anno = json.load(open(args.dev_anno, encoding='utf-8'))

    if args.attach_gt_only:
        if not args.scene_dir:
            raise ValueError('--attach_gt_only requires --scene_dir')
        existing = json.load(open(args.out_anno, encoding='utf-8'))
        updated = attach_gt_bboxes(existing, args.scene_dir, dev_anno=dev_anno)
        with open(args.out_anno, 'w', encoding='utf-8') as f:
            json.dump(updated, f, ensure_ascii=False, indent=2)
        print(f'[holdout] Attached exact gt_bbox to {len(updated)} rows -> {args.out_anno}', flush=True)
        return

    if not os.path.exists(args.scanrefer_val):
        downloaded = _try_download_scanrefer_val(args.scanrefer_val) if args.download else False
        if not downloaded:
            print(
                f'[holdout] ERROR: ScanRefer_filtered_val.json not found at {args.scanrefer_val}.\n'
                f'Please download ScanRefer_filtered_val.json from ScanRefer official repo or HF mirror and place it at:\n'
                f'  {args.scanrefer_val}\n'
                f'Or re-run with --download on a networked host.',
                file=sys.stderr,
            )
            sys.exit(2)

    raw_val = json.load(open(args.scanrefer_val, encoding='utf-8'))
    nr3d_scenes = set()
    if args.nr3d_anno and os.path.exists(args.nr3d_anno):
        nr3d_raw = json.load(open(args.nr3d_anno, encoding='utf-8'))
        nr3d_scenes = {str(x['scene_id']) for x in nr3d_raw}

    out_list, holdout_scenes, manifest = build_holdout_split(
        dev_anno, raw_val, n=args.n, seed=args.seed, nr3d_scenes=nr3d_scenes,
    )
    if args.scene_dir and os.path.isdir(args.scene_dir):
        out_list = attach_gt_bboxes(out_list, args.scene_dir, dev_anno=dev_anno)
        manifest['gt_attached'] = True
        manifest['unique_count'] = sum(1 for r in out_list if r['type'] == 'unique')
        manifest['multiple_count'] = sum(1 for r in out_list if r['type'] == 'multiple')
        manifest['sha256'] = hashlib.sha256(json.dumps(out_list, sort_keys=True).encode('utf-8')).hexdigest()
    else:
        manifest['gt_attached'] = False

    os.makedirs(os.path.dirname(os.path.abspath(args.out_anno)), exist_ok=True)
    with open(args.out_anno, 'w', encoding='utf-8') as f:
        json.dump(out_list, f, ensure_ascii=False, indent=2)
    with open(args.out_anno + '.manifest.json', 'w', encoding='utf-8') as fm:
        json.dump(manifest, fm, ensure_ascii=False, indent=2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_scenes)), exist_ok=True)
    with open(args.out_scenes, 'w', encoding='utf-8', newline='\n') as fs:
        fs.write('\n'.join(holdout_scenes) + '\n')

    print(
        f"[holdout] Built n={len(out_list)} queries across {len(holdout_scenes)} holdout scenes "
        f"(dev={manifest['dev_scenes_count']}, overlap={manifest['overlap_count']}, "
        f"unique={manifest['unique_count']}, multiple={manifest['multiple_count']}) -> {args.out_anno}",
        flush=True,
    )


if __name__ == '__main__':
    main()
