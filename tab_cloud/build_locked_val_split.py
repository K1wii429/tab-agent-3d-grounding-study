# -*- coding: utf-8 -*-
"""SPARF-3D Split-V: Build deterministic zero-object-overlap Locked-Val-300 split.

Anti-overfitting hard invariants:
  1. Infer unique/multiple on the FULL unfiltered ScanRefer_filtered_val.json BEFORE
     excluding Dev-250 and Holdout-250 objects (prevents 100/516 multiple->unique drift).
  2. Strict zero object overlap: NO (scene_id, int(object_id)) may appear in either
     Dev-250 (anno_250_with_gt.json) or Holdout-250 (scanrefer_holdout_250.json).
  3. max_per_object = 1 by default (300 distinct target objects):
     - Stratum 1 (scene_disjoint_from_dev): up to 114 distinct objects across non-Dev
       scenes (scene-disjoint from Dev-250 AND object-disjoint from Holdout-250).
     - Stratum 2 (hard_object_disjoint): fills remaining quota up to N=300 from
       object-disjoint multi-distractor / directional / ordinal queries across Dev scenes
       using round-robin scene balancing (capping per-scene count to keep ICC low).
  4. Exports locked JSON, SHA-256 manifest (.manifest.json), and scene list (.txt).
  5. Supports --attach_gt_only on cloud/local ScanNet meshes using object-disjoint
     validation (NOT scene-disjoint) and refreshes manifest sha256 + gt_attached flag.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

TAB = os.environ.get(
    'TAB_DIR',
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'TAB-Agent')),
)
if TAB not in sys.path:
    sys.path.insert(0, TAB)

HARD_REL_RE = re.compile(
    r'\b(?:left|right|front|behind|between|middle|center|closest|nearest|farthest|furthest|'
    r'second|third|fourth|2nd|3rd|4th|corner|door|doorway|enter|entering|entrance)\b',
    re.I,
)


def infer_types_unfiltered(raw_val_rows):
    """Infer unique/multiple from distinct object_ids per (scene_id, object_name) on FULL val set."""
    by_sc_cls = {}
    for x in raw_val_rows:
        sc = str(x['scene_id'])
        oname = str(x.get('object_name', 'object')).replace('_', ' ').strip().lower()
        oid = str(int(x['object_id']))
        by_sc_cls.setdefault((sc, oname), set()).add(oid)
    out = []
    for x in raw_val_rows:
        t = x.get('type') or x.get('eval_type')
        if t not in ('unique', 'multiple'):
            sc = str(x['scene_id'])
            oname = str(x.get('object_name', 'object')).replace('_', ' ').strip().lower()
            t = 'multiple' if len(by_sc_cls.get((sc, oname), set())) > 1 else 'unique'
        out.append(t)
    return out


def _obj_key(row):
    return (str(row['scene_id']), int(row['object_id']))


def _query_key(row):
    return (str(row['scene_id']), int(row['object_id']), str(row.get('ann_id', '')), str(row.get('description', '')).strip())


def _round_robin_pick_distinct_objects(items, quota, rng, max_per_object=1, max_per_scene=None, used_obj_counts=None):
    """Pick up to quota items across scenes round-robin while enforcing per-object and per-scene caps."""
    if quota <= 0 or not items:
        return []
    obj_counts = dict(used_obj_counts or {})
    scene_counts = {}
    by_scene = {}
    for it in items:
        by_scene.setdefault(str(it['scene_id']), []).append(it)

    scenes = sorted(by_scene.keys())
    rng.shuffle(scenes)
    for sc in scenes:
        by_scene[sc].sort(key=lambda r: (
            0 if HARD_REL_RE.search(str(r.get('description', ''))) else 1,
            0 if r.get('_inferred_type') == 'multiple' else 1,
            int(r['object_id']),
            str(r.get('ann_id', '')),
            str(r.get('description', '')),
        ))
        # Deterministic shuffle within priority buckets so we do not bias toward low object_ids
        buckets = {}
        for r in by_scene[sc]:
            bkey = (
                0 if HARD_REL_RE.search(str(r.get('description', ''))) else 1,
                0 if r.get('_inferred_type') == 'multiple' else 1,
            )
            buckets.setdefault(bkey, []).append(r)
        ordered = []
        for bk in sorted(buckets.keys()):
            grp = buckets[bk]
            rng.shuffle(grp)
            ordered.extend(grp)
        by_scene[sc] = ordered

    picked = []
    pos_per_sc = {sc: 0 for sc in scenes}
    while len(picked) < quota:
        progressed = False
        for sc in scenes:
            if len(picked) >= quota:
                break
            if max_per_scene is not None and scene_counts.get(sc, 0) >= int(max_per_scene):
                continue
            lst = by_scene[sc]
            pos = pos_per_sc[sc]
            chosen = None
            while pos < len(lst):
                cand = lst[pos]
                pos += 1
                ok = _obj_key(cand)
                if obj_counts.get(ok, 0) < int(max_per_object):
                    chosen = cand
                    obj_counts[ok] = obj_counts.get(ok, 0) + 1
                    scene_counts[sc] = scene_counts.get(sc, 0) + 1
                    break
            pos_per_sc[sc] = pos
            if chosen is not None:
                picked.append(chosen)
                progressed = True
        if not progressed:
            break
    return picked


def build_locked_val_split(
    dev_anno,
    holdout_anno,
    raw_val_rows,
    n=300,
    seed=20261225,
    max_per_object=1,
    scene_disjoint_target=150,
    nr3d_scenes=None,
):
    """Build deterministic Locked-Val split strictly object-disjoint from Dev-250 and Holdout-250."""
    dev_scenes = {str(x['scene_id']) for x in dev_anno}
    dev_objs = {_obj_key(x) for x in dev_anno}
    holdout_objs = {_obj_key(x) for x in holdout_anno}
    forbidden_objs = dev_objs | holdout_objs
    forbidden_qkeys = {_query_key(x) for x in dev_anno} | {_query_key(x) for x in holdout_anno}
    nr3d_set = {str(s) for s in (nr3d_scenes or [])}

    # Step 1: Infer unique/multiple on FULL unfiltered val rows FIRST!
    inferred_all = infer_types_unfiltered(raw_val_rows)
    clean_rows = []
    for row, tp in zip(raw_val_rows, inferred_all):
        if _obj_key(row) in forbidden_objs or _query_key(row) in forbidden_qkeys:
            continue
        r = dict(row)
        r['_inferred_type'] = tp
        clean_rows.append(r)

    if len(clean_rows) < int(n):
        raise ValueError(f'Not enough clean object-disjoint rows ({len(clean_rows)}) for n={n}')

    non_dev_clean = [r for r in clean_rows if str(r['scene_id']) not in dev_scenes]
    dev_sc_clean = [r for r in clean_rows if str(r['scene_id']) in dev_scenes]

    rng = random.Random(int(seed))

    # Stratum 1: Scene-disjoint from Dev-250 (AND object-disjoint from Holdout-250)
    s1_quota = min(int(scene_disjoint_target), int(n))
    s1_picked = _round_robin_pick_distinct_objects(
        non_dev_clean,
        quota=s1_quota,
        rng=rng,
        max_per_object=int(max_per_object),
        max_per_scene=None,
    )
    for r in s1_picked:
        r['_stratum'] = 'scene_disjoint_from_dev'

    # Stratum 2: Hard object-disjoint pool from Dev scenes to reach total n
    s2_quota = int(n) - len(s1_picked)
    # Balance unique/multiple in Stratum 2 favoring hard multiple (~70% multiple, ~30% unique)
    s2_mult = [r for r in dev_sc_clean if r['_inferred_type'] == 'multiple']
    s2_uniq = [r for r in dev_sc_clean if r['_inferred_type'] == 'unique']
    target_s2_mult = min(len(s2_mult), int(round(s2_quota * 0.70)))
    target_s2_uniq = s2_quota - target_s2_mult

    s2_picked_m = _round_robin_pick_distinct_objects(
        s2_mult,
        quota=target_s2_mult,
        rng=rng,
        max_per_object=int(max_per_object),
        max_per_scene=3,
    )
    used_s2_objs = {_obj_key(r): 1 for r in s2_picked_m}
    s2_picked_u = _round_robin_pick_distinct_objects(
        s2_uniq,
        quota=target_s2_uniq,
        rng=rng,
        max_per_object=int(max_per_object),
        max_per_scene=2,
        used_obj_counts=used_s2_objs,
    )
    s2_picked = s2_picked_m + s2_picked_u
    if len(s2_picked) < s2_quota:
        # Top-up from remaining clean dev_sc rows if quota not yet met
        used_all_s2 = {_obj_key(r): 1 for r in s2_picked}
        extra = _round_robin_pick_distinct_objects(
            dev_sc_clean,
            quota=s2_quota - len(s2_picked),
            rng=rng,
            max_per_object=int(max_per_object),
            max_per_scene=None,
            used_obj_counts=used_all_s2,
        )
        s2_picked.extend(extra)
    for r in s2_picked:
        r['_stratum'] = 'hard_object_disjoint'

    selected = s1_picked + s2_picked
    if len(selected) != int(n):
        raise ValueError(f'Could not sample exact n={n} distinct-object rows (got {len(selected)})')

    selected.sort(key=lambda x: (x['_stratum'], str(x['scene_id']), int(x['object_id']), str(x.get('ann_id', '')), str(x.get('description', ''))))

    out_list = []
    for i, r in enumerate(selected):
        sc = str(r['scene_id'])
        oname = str(r.get('object_name', 'object')).replace('_', ' ').strip()
        desc = str(r.get('description', '')).strip()
        rec = {
            'idx': i,
            'scene_id': sc,
            'object_id': str(int(r['object_id'])),
            'object_name': oname,
            'description': desc,
            'type': r['_inferred_type'],
            'stratum': r['_stratum'],
            'in_dev_scenes': sc in dev_scenes,
            'in_nr3d_scenes': sc in nr3d_set,
        }
        if 'ann_id' in r:
            rec['ann_id'] = str(r['ann_id'])
        if 'gt_bbox' in r and r['gt_bbox'] is not None:
            rec['gt_bbox'] = r['gt_bbox']
        out_list.append(rec)

    # Hard zero-leakage assertions
    sel_objs = {_obj_key(r) for r in out_list}
    dev_obj_ov = sorted(sel_objs & dev_objs)
    holdout_obj_ov = sorted(sel_objs & holdout_objs)
    assert len(dev_obj_ov) == 0, f'Dev object overlap violation: {dev_obj_ov[:5]}'
    assert len(holdout_obj_ov) == 0, f'Holdout object overlap violation: {holdout_obj_ov[:5]}'

    s1_rows = [r for r in out_list if r['stratum'] == 'scene_disjoint_from_dev']
    s2_rows = [r for r in out_list if r['stratum'] == 'hard_object_disjoint']
    s1_scenes = sorted({r['scene_id'] for r in s1_rows})
    assert len(set(s1_scenes) & dev_scenes) == 0, 'Stratum 1 must be strictly scene-disjoint from Dev-250'

    manifest = _make_manifest(
        out_list=out_list,
        dev_objs=dev_objs,
        holdout_objs=holdout_objs,
        dev_scenes=dev_scenes,
        seed=int(seed),
        max_per_object=int(max_per_object),
        scene_disjoint_target=int(scene_disjoint_target),
        avail_non_dev_clean=len(non_dev_clean),
        avail_non_dev_distinct_objs=len({_obj_key(r) for r in non_dev_clean}),
    )
    return out_list, manifest


def _make_manifest(
    out_list,
    dev_objs,
    holdout_objs,
    dev_scenes,
    seed,
    max_per_object,
    scene_disjoint_target,
    avail_non_dev_clean=None,
    avail_non_dev_distinct_objs=None,
):
    sel_objs = {_obj_key(r) for r in out_list}
    all_scenes = sorted({str(r['scene_id']) for r in out_list})
    s1_rows = [r for r in out_list if r.get('stratum') == 'scene_disjoint_from_dev']
    s2_rows = [r for r in out_list if r.get('stratum') == 'hard_object_disjoint']
    s1_scenes = sorted({str(r['scene_id']) for r in s1_rows})
    payload = json.dumps(out_list, ensure_ascii=False, sort_keys=True).encode('utf-8')
    gt_count = sum(1 for r in out_list if r.get('gt_bbox') is not None)
    return {
        'split_name': 'SPARF_Split_V_Locked_Val',
        'n_queries': len(out_list),
        'distinct_objects_count': len(sel_objs),
        'total_scenes_count': len(all_scenes),
        'stratum_scene_disjoint_count': len(s1_rows),
        'stratum_scene_disjoint_scenes_count': len(s1_scenes),
        'stratum_hard_object_disjoint_count': len(s2_rows),
        'dev_obj_overlap': len(sel_objs & dev_objs),
        'holdout_obj_overlap': len(sel_objs & holdout_objs),
        'stratum1_dev_scene_overlap': len(set(s1_scenes) & dev_scenes),
        'unique_count': sum(1 for r in out_list if r.get('type') == 'unique'),
        'multiple_count': sum(1 for r in out_list if r.get('type') == 'multiple'),
        'hard_rel_query_count': sum(1 for r in out_list if HARD_REL_RE.search(str(r.get('description', '')))),
        'gt_attached': gt_count == len(out_list),
        'gt_attached_count': gt_count,
        'seed': int(seed),
        'max_per_object': int(max_per_object),
        'scene_disjoint_target': int(scene_disjoint_target),
        'avail_non_dev_clean': avail_non_dev_clean,
        'avail_non_dev_distinct_objs': avail_non_dev_distinct_objs,
        'sha256': hashlib.sha256(payload).hexdigest(),
        'scenes': all_scenes,
    }


def attach_gt_bboxes_object_disjoint(split_rows, scene_dir, dev_anno, holdout_anno, loader_fn=None):
    """Attach exact GT 3D bboxes from ScanNet meshes while enforcing object-disjoint invariants."""
    dev_objs = {_obj_key(x) for x in dev_anno}
    holdout_objs = {_obj_key(x) for x in holdout_anno}
    sel_objs = {_obj_key(x) for x in split_rows}
    if sel_objs & dev_objs:
        raise AssertionError(f'Dev object overlap violation during GT attach: {sorted(sel_objs & dev_objs)[:5]}')
    if sel_objs & holdout_objs:
        raise AssertionError(f'Holdout object overlap violation during GT attach: {sorted(sel_objs & holdout_objs)[:5]}')

    if loader_fn is None:
        from datasets.scanref import load_bboxes, read_axis_alignment

        def _default_loader(sc):
            sc_dir = os.path.join(scene_dir, sc)
            ply = os.path.join(sc_dir, f'{sc}_vh_clean_2.ply')
            segs = os.path.join(sc_dir, f'{sc}_vh_clean_2.0.010000.segs.json')
            agg = os.path.join(sc_dir, f'{sc}.aggregation.json')
            txt = os.path.join(sc_dir, f'{sc}.txt')
            for p in (ply, segs, agg, txt):
                if not os.path.exists(p):
                    raise FileNotFoundError(f'Missing ScanNet file for {sc}: {p}')
            axis = read_axis_alignment(txt)
            return load_bboxes(ply, segs, agg, axis)

        loader_fn = _default_loader

    cache = {}
    out = []
    for row in split_rows:
        sc = str(row['scene_id'])
        if sc not in cache:
            labels, bboxes = loader_fn(sc)
            cls_counts = {}
            for lb in labels:
                k = str(lb).replace('_', ' ').strip().lower()
                cls_counts[k] = cls_counts.get(k, 0) + 1
            cache[sc] = (labels, bboxes, cls_counts)
        labels, bboxes, cls_counts = cache[sc]
        oid = int(row['object_id'])
        if not (0 <= oid < len(bboxes)):
            raise IndexError(f'{sc} object_id={oid} out of range (len={len(bboxes)})')
        rec = dict(row)
        rec['gt_bbox'] = [round(float(v), 5) for v in bboxes[oid]]
        lbl = str(labels[oid]).replace('_', ' ').strip().lower()
        rec['mesh_type'] = 'multiple' if cls_counts.get(lbl, 0) > 1 else 'unique'
        out.append(rec)
    return out


def _write_lf(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description='Build SPARF-3D Locked-Val-300 split with zero object overlap.')
    ap.add_argument('--raw_val', default=os.path.join(base_dir, 'holdout_data', 'ScanRefer_filtered_val.json'))
    ap.add_argument('--dev_anno', default=os.path.join(base_dir, 'anno_250_with_gt.json'))
    ap.add_argument('--holdout_anno', default=os.path.join(base_dir, 'holdout_data', 'scanrefer_holdout_250.json'))
    ap.add_argument('--nr3d_anno', default=os.path.join(base_dir, 'data_nr3d', 'nr3d_250_with_gt.json'))
    ap.add_argument('--out', default=os.path.join(base_dir, 'holdout_data', 'scanrefer_locked_val_300.json'))
    ap.add_argument('--scenes_out', default=os.path.join(base_dir, 'holdout_data', 'scenes_locked_val_300.txt'))
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=20261225)
    ap.add_argument('--max_per_object', type=int, default=1)
    ap.add_argument('--scene_disjoint_target', type=int, default=150)
    ap.add_argument('--scene_dir', default='')
    ap.add_argument('--attach_gt_only', action='store_true')
    args = ap.parse_args()

    dev_anno = json.load(open(args.dev_anno, encoding='utf-8'))
    holdout_anno = json.load(open(args.holdout_anno, encoding='utf-8'))
    dev_scenes = {str(x['scene_id']) for x in dev_anno}
    dev_objs = {_obj_key(x) for x in dev_anno}
    holdout_objs = {_obj_key(x) for x in holdout_anno}
    manifest_path = args.out + '.manifest.json'

    if args.attach_gt_only:
        if not args.scene_dir:
            raise ValueError('--attach_gt_only requires --scene_dir')
        existing = json.load(open(args.out, encoding='utf-8'))
        old_mf = json.load(open(manifest_path, encoding='utf-8')) if os.path.exists(manifest_path) else {}
        updated = attach_gt_bboxes_object_disjoint(existing, args.scene_dir, dev_anno, holdout_anno)
        manifest = _make_manifest(
            out_list=updated,
            dev_objs=dev_objs,
            holdout_objs=holdout_objs,
            dev_scenes=dev_scenes,
            seed=old_mf.get('seed', args.seed),
            max_per_object=old_mf.get('max_per_object', args.max_per_object),
            scene_disjoint_target=old_mf.get('scene_disjoint_target', args.scene_disjoint_target),
            avail_non_dev_clean=old_mf.get('avail_non_dev_clean'),
            avail_non_dev_distinct_objs=old_mf.get('avail_non_dev_distinct_objs'),
        )
        _write_lf(args.out, json.dumps(updated, ensure_ascii=False, indent=2) + '\n')
        _write_lf(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        print(f'[locked_val] Attached GT to {len(updated)} rows -> {args.out} (sha256={manifest["sha256"][:12]})', flush=True)
        return

    raw_val_rows = json.load(open(args.raw_val, encoding='utf-8'))
    nr3d_scenes = []
    if args.nr3d_anno and os.path.exists(args.nr3d_anno):
        nr3d_scenes = [x['scene_id'] for x in json.load(open(args.nr3d_anno, encoding='utf-8'))]

    out_list, manifest = build_locked_val_split(
        dev_anno=dev_anno,
        holdout_anno=holdout_anno,
        raw_val_rows=raw_val_rows,
        n=args.n,
        seed=args.seed,
        max_per_object=args.max_per_object,
        scene_disjoint_target=args.scene_disjoint_target,
        nr3d_scenes=nr3d_scenes,
    )
    if args.scene_dir and os.path.isdir(args.scene_dir):
        out_list = attach_gt_bboxes_object_disjoint(out_list, args.scene_dir, dev_anno, holdout_anno)
        manifest = _make_manifest(
            out_list=out_list,
            dev_objs=dev_objs,
            holdout_objs=holdout_objs,
            dev_scenes=dev_scenes,
            seed=args.seed,
            max_per_object=args.max_per_object,
            scene_disjoint_target=args.scene_disjoint_target,
            avail_non_dev_clean=manifest['avail_non_dev_clean'],
            avail_non_dev_distinct_objs=manifest['avail_non_dev_distinct_objs'],
        )

    _write_lf(args.out, json.dumps(out_list, ensure_ascii=False, indent=2) + '\n')
    _write_lf(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    _write_lf(args.scenes_out, '\n'.join(manifest['scenes']) + '\n')
    print(
        f'[locked_val] Built {len(out_list)} queries ({manifest["distinct_objects_count"]} distinct objs, '
        f'{manifest["total_scenes_count"]} scenes; s1_scene_disjoint={manifest["stratum_scene_disjoint_count"]} '
        f'across {manifest["stratum_scene_disjoint_scenes_count"]} scenes, '
        f's2_hard_obj_disjoint={manifest["stratum_hard_object_disjoint_count"]}; '
        f'unique={manifest["unique_count"]}, multiple={manifest["multiple_count"]}; '
        f'dev_obj_ov={manifest["dev_obj_overlap"]}, holdout_obj_ov={manifest["holdout_obj_overlap"]}) '
        f'sha256={manifest["sha256"][:12]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
