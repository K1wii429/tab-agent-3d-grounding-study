"""Paired SAM3 frontend ablations. Targets come only from cache or annotations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ablate_clustering_frontend import (
    cluster_masks_aabb_baseline,
    cluster_masks_view_consensus,
    extract_mask_nodes_for_frames,
    iou_3d,
    is_valid_bbox,
)


VC_VARIANTS = {
    'vc_full': {},
    'vc_no_mutex': {'use_mutex': False},
    'vc_no_depth': {'use_depth_buffer': False},
    'vc_containment': {'consensus_mode': 'containment'},
}
BUDGETS = (5, 10, 14)


def uniform_frame_ids(n, k):
    """Zero-based positions in the sorted list of valid RGB-D triples."""
    if k < 1:
        raise ValueError('Frame budget must be positive')
    return np.rint(np.linspace(0, n - 1, min(n, k))).astype(int).tolist()


def _frame_ids(mode, jpgs, triples, k):
    if mode == 'k_scale':
        return uniform_frame_ids(len(triples), k)
    # Match v6.3's default stride over all JPEGs, then fill missing poses/depth.
    picked = set(jpgs[::max(1, len(jpgs) // k)][:k])
    base = [i for i, t in enumerate(triples) if t[0] in picked]
    if not base:
        return list(range(min(k, len(triples))))
    if len(base) < min(k, len(triples)):
        remaining = [i for i, t in enumerate(triples) if t[0] not in picked]
        base.extend(remaining[i] for i in uniform_frame_ids(len(remaining), k - len(base)))
    return sorted(base)


def oracle_metrics(boxes_by_variant, gt_bbox, frame_ids):
    """Use the original ranking, including for the common uncapped minimum."""
    min_c = min(map(len, boxes_by_variant.values()))
    has_gt = is_valid_bbox(gt_bbox)
    metrics = {}
    for name, boxes in boxes_by_variant.items():
        scores = [iou_3d(gt_bbox, b) for b in boxes[:max(14, min_c)]] if has_gt else []

        def oracle(k):
            return max(scores[:k], default=0.0) if has_gt else None

        at_k = {str(k): oracle(k) for k in BUDGETS}
        metrics[name] = {
            'frame_ids': frame_ids, 'n_clusters': len(boxes),
            'oracle_iou': at_k['14'], 'top14_bboxes': boxes[:14],
            'oracle_iou_at_k': at_k, 'oracle_iou_eq_min': oracle(min_c),
        }
    return min_c, metrics


def _cluster_variants(mode, nodes, frames, axis, info):
    baseline = cluster_masks_aabb_baseline(nodes, iou_thresh=0.25, max_clusters=None)
    boxes = {'aabb_union': [c['bbox'] for c in baseline]}
    for name, options in VC_VARIANTS.items():
        if mode == 'k_scale' and name != 'vc_full':
            continue
        clusters = cluster_masks_view_consensus(
            nodes, frames, axis, info, tau_vc=0.55, min_covis=2, **options,
        )
        # Match the multiview filter used inside the AABB baseline.
        if len(clusters) > 6:
            multi = [c for c in clusters if c['n_frames'] >= 2]
            if len(multi) >= 4:
                clusters = multi
        boxes[name] = [list(map(float, c['bbox'])) for c in clusters]
    return boxes


def _targets(annotations, cache_path):
    cache = {}
    if cache_path:
        with open(cache_path, encoding='utf-8') as src:
            for line in src:
                if not line.strip():
                    continue
                row = json.loads(line)
                idx = int(row['idx'])
                if idx in cache:
                    raise ValueError(f'Duplicate cached idx={idx}')
                cache[idx] = row
    targets = {}
    for a in annotations:
        idx = int(a['idx'])
        if cache_path:
            if idx not in cache:
                raise ValueError(f'Missing cached parse for idx={idx}')
            row = cache[idx]
            if 'description_sha256' in row:
                digest = hashlib.sha256(a['description'].encode('utf-8')).hexdigest()
                if row['description_sha256'] != digest:
                    raise ValueError(f'Cached description mismatch for idx={idx}')
            target = row.get('target_cls')
        else:
            target = a.get('object_name')
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f'Missing target class for idx={idx}')
        targets[idx] = target.strip().lower()
    return targets


def _resume(path, manifest):
    """Reject incompatible runs. Only repair an interrupted last JSONL write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = Path(str(path) + '.manifest.json')
    if sidecar.exists():
        if json.loads(sidecar.read_text(encoding='utf-8')) != manifest:
            raise RuntimeError(f'Manifest mismatch for {path}')
    elif path.exists() and path.stat().st_size:
        raise RuntimeError(f'Missing manifest for {path}')
    else:
        with sidecar.open('x', encoding='utf-8') as out:
            json.dump(manifest, out, ensure_ascii=False, indent=2)
    done = set()
    if not path.exists():
        return done

    planned = set(manifest['planned_ids'])
    with path.open('r+b') as src:
        while True:
            offset = src.tell()
            line = src.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line.endswith(b'\n'):
                    raise
                print(f'Removing interrupted last row from {path}', flush=True)
                src.truncate(offset)
                break
            idx = int(row['idx'])
            if row.get('run_id') != manifest['run_id'] or idx not in planned or idx in done:
                raise RuntimeError(f'Invalid resume row in {path} for idx={idx}')
            done.add(idx)
            if not line.endswith(b'\n'):
                src.write(b'\n')
                break
    return done


def _load_scene(args, scene, k):
    from agent.tools.diag_candidates import _load_info
    from agent.tools.sub_tools import load_extrinsics
    from datasets.scanref import read_axis_alignment

    txt = str(Path(args.scene_dir) / scene / (scene + '.txt'))
    info = _load_info(txt)
    axis = np.asarray(read_axis_alignment(txt), dtype=np.float64)
    jpgs = sorted(str(p) for p in (Path(args.frames_dir) / scene).glob('*.jpg'))
    triples = []
    for rgb in jpgs:
        ext = Path(rgb).with_suffix('.txt')
        depth = Path(rgb).with_suffix('.png')
        if ext.is_file() and depth.is_file():
            pose = load_extrinsics(str(ext))
            if hasattr(pose, 'cpu'):
                pose = pose.cpu().numpy()
            pose = np.asarray(pose, dtype=np.float64)
            if np.isfinite(pose).all():
                triples.append((rgb, str(depth), pose))
    if not triples:
        raise ValueError(f'No valid RGB-D frames for scene {scene}')
    ids = _frame_ids(args.mode, jpgs, triples, k)
    return info, axis, ids, [triples[i] for i in ids]


def _plan(args, annotations, targets, k):
    source = 'cached_parse' if args.cached_parse else 'oracle_only'
    root = Path(args.out_dir) / args.mode / source
    if args.only_idx:
        root /= 'smoke'
    path = root / f'{args.mode}_k{k}.jsonl'
    cfg = {
        'mode': args.mode, 'k_frames': k, 'target_source': source,
        'sampling': 'np.linspace' if args.mode == 'k_scale' else 'v6.3_stride_fill',
        'frame_ids': 'zero-based positions in sorted valid RGB-D triples',
        'sam_path': args.sam_path, 'frames_dir': args.frames_dir, 'scene_dir': args.scene_dir,
        'thresh': 0.45, 'tau_vc': 0.55, 'aabb_iou_thresh': 0.25,
        'budgets': list(BUDGETS), 'variants': ['aabb_union'] + (
            list(VC_VARIANTS) if args.mode == 'components' else ['vc_full']
        ),
    }
    ids = [int(a['idx']) for a in annotations]
    signature = json.dumps([cfg, annotations, targets], sort_keys=True, allow_nan=False)
    run_id = hashlib.sha256(signature.encode('utf-8')).hexdigest()[:16]
    manifest = {'run_id': run_id, 'planned_ids': ids, 'cfg': cfg}
    done = _resume(path, manifest)
    print(f'[R7] {path} run_id={run_id} completed={len(done)}/{len(ids)}', flush=True)
    return path, manifest, [a for a in annotations if int(a['idx']) not in done]


def _run(args, proc, model, targets, path, manifest, pending):
    cfg = manifest['cfg']
    last_scene = None
    with path.open('a', encoding='utf-8', newline='\n') as out:
        for a in pending:
            scene, idx = a['scene_id'], int(a['idx'])
            if scene != last_scene:
                info, axis, ids, triples = _load_scene(args, scene, cfg['k_frames'])
                data = {'fp_cache': {}, 'dep_cache': {}, 'img_cache': {}}
                by_target = {}
                last_scene = scene
            target = targets[idx]
            if target not in by_target:
                nodes, frames = extract_mask_nodes_for_frames(
                    proc, model, triples, info, axis, target, thresh=cfg['thresh'], sc_data=data,
                )
                boxes = _cluster_variants(args.mode, nodes, frames, axis, info)
                by_target[target] = len(nodes), boxes
                del nodes, frames
            count, boxes = by_target[target]
            min_c, variants = oracle_metrics(boxes, a.get('gt_bbox'), ids)
            row = {
                'run_id': manifest['run_id'], 'idx': idx, 'scene_id': scene,
                'type': a.get('type', 'unknown'), 'target_cls': target,
                'target_source': cfg['target_source'], 'mode': args.mode,
                'k_frames': cfg['k_frames'], 'sampling': cfg['sampling'], 'frame_ids': ids,
                'frame_files': [Path(t[0]).name for t in triples],
                'n_masks': count, 'min_c': min_c, 'variants': variants,
            }
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            out.flush()
            print(f"[R7] k={cfg['k_frames']} idx={idx} masks={count} min_c={min_c}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('components', 'k_scale'), required=True)
    ap.add_argument('--anno', default='/root/anno_250_with_gt.json')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--frames_dir', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--sam_path', default='/root/autodl-tmp/models/sam3')
    ap.add_argument('--out_dir', default='/root/autodl-tmp/e2e_results/r7_frontend_ablation')
    ap.add_argument('--only_idx', default='')
    ap.add_argument('--k_frames', type=int, default=24, choices=(24,))
    ap.add_argument('--k_frames_list', default='12,24,48')
    source = ap.add_mutually_exclusive_group()
    source.add_argument('--cached_parse')
    source.add_argument('--oracle_only', action='store_true', help='Use object_name (default without cache)')
    args = ap.parse_args()

    budgets = [args.k_frames] if args.mode == 'components' else [
        int(s) for s in args.k_frames_list.split(',')
    ]
    if min(budgets) <= 0 or len(set(budgets)) != len(budgets):
        ap.error('Frame counts must be positive and distinct')
    with open(args.anno, encoding='utf-8') as src:
        annotations = json.load(src)
    available = {int(a['idx']) for a in annotations}
    if len(available) != len(annotations):
        ap.error('Duplicate annotation idx')
    if args.only_idx:
        selected = {int(s) for s in args.only_idx.split(',') if s.strip()}
        if not selected or not selected <= available:
            ap.error('Invalid --only_idx')
        annotations = [a for a in annotations if int(a['idx']) in selected]
    annotations.sort(key=lambda a: (a['scene_id'], int(a['idx'])))
    targets = _targets(annotations, args.cached_parse)
    plans = [_plan(args, annotations, targets, k) for k in budgets]
    if not any(pending for _, _, pending in plans):
        return

    import torch
    from transformers import Sam3Model, Sam3Processor

    proc = Sam3Processor.from_pretrained(args.sam_path, local_files_only=True)
    model = Sam3Model.from_pretrained(
        args.sam_path, dtype=torch.float16, local_files_only=True,
    ).to('cuda:0').eval()
    for path, manifest, pending in plans:
        if pending:
            _run(args, proc, model, targets, path, manifest, pending)


if __name__ == '__main__':
    main()
