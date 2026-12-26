# -*- coding: utf-8 -*-
"""SPARF-3D Versioned Lossless Offline Replay Pool (sparf_pool_v2).

Fixes Blocking Flaw B2 by persisting a 100% CPU-replayable, scene-deduplicated RGB-D
asset store alongside exact inference geometry (no 80k/2k subsampling drift), complete
factor-graph / reference-frame state, and optional post-falsification rescue branch.

Directory layout under <pool_dir>:
  pool_manifest.json
  scenes/
    <scene_id>/
      scene_meta.json
      frames/
        f<frame_idx:06d>.jpg          (exact original RGB bytes)
        f<frame_idx:06d>_depth.png    (lossless uint16 mm depth PNG)
  queries/
    pool_q<idx:03d>.json
    pool_q<idx:03d>.npz
"""
import hashlib
import json
import os
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SCHEMA_VERSION = 'sparf_pool_v2'


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


def _write_json_lf(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(_json_safe(payload), f, ensure_ascii=False, indent=2)
        f.write('\n')


def _persist_scene_frames(
    pool_dir: str,
    scene: str,
    frame_indices: Sequence[int],
    all_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Copy raw RGB bytes and lossless uint16 PNG depth once per (scene, frame_idx)."""
    sc_dir = os.path.join(pool_dir, 'scenes', str(scene))
    fr_dir = os.path.join(sc_dir, 'frames')
    os.makedirs(fr_dir, exist_ok=True)
    meta_path = os.path.join(sc_dir, 'scene_meta.json')

    if os.path.exists(meta_path):
        scene_meta = json.load(open(meta_path, encoding='utf-8'))
    else:
        scene_meta = {
            'schema_version': SCHEMA_VERSION,
            'scene_id': str(scene),
            'info': _json_safe(info or {}),
            'axis': np.asarray(axis, dtype=np.float64).tolist(),
            'frames': {},
        }

    frames_map = scene_meta.setdefault('frames', {})
    dcache = dep_cache or {}
    dirty = not os.path.exists(meta_path)

    for raw_fi in sorted({int(i) for i in frame_indices}):
        f_key = str(raw_fi)
        existing = frames_map.get(f_key)
        if existing is not None:
            rgb_abs = os.path.join(sc_dir, existing['rgb_file'])
            dep_abs = os.path.join(sc_dir, existing['depth_file']) if existing.get('depth_file') else ''
            if os.path.isfile(rgb_abs) and (not dep_abs or os.path.isfile(dep_abs)):
                continue

        rgb_src, dep_src, T_d2w = all_triples[raw_fi]
        if not rgb_src or not os.path.isfile(rgb_src):
            raise FileNotFoundError(f'[sparf_pool_v2] Missing source RGB frame for {scene} f={raw_fi}: {rgb_src}')

        rgb_rel = os.path.join('frames', f'f{raw_fi:06d}.jpg').replace('\\', '/')
        rgb_dst = os.path.join(sc_dir, rgb_rel)
        shutil.copyfile(rgb_src, rgb_dst)

        # Probe actual RGB dimensions cleanly without re-encoding
        rgb_im = cv2.imread(rgb_dst, cv2.IMREAD_COLOR)
        rgb_size = [int(rgb_im.shape[1]), int(rgb_im.shape[0])] if rgb_im is not None else [0, 0]

        dep_rel = ''
        dep_size = [0, 0]
        dep_sha = ''
        dep_rel_cand = os.path.join('frames', f'f{raw_fi:06d}_depth.png').replace('\\', '/')
        dep_dst = os.path.join(sc_dir, dep_rel_cand)
        if dep_src and os.path.isfile(dep_src):
            shutil.copyfile(dep_src, dep_dst)
            dep_raw = cv2.imread(dep_dst, cv2.IMREAD_UNCHANGED)
            if dep_raw is not None:
                dep_size = [int(dep_raw.shape[1]), int(dep_raw.shape[0])]
            dep_rel = dep_rel_cand
            dep_sha = _sha256_file(dep_dst)
        elif rgb_src in dcache and dcache[rgb_src] is not None:
            dep_m = np.asarray(dcache[rgb_src], dtype=np.float32)
            dep_u16 = np.clip(np.round(np.nan_to_num(dep_m, nan=0.0) * 1000.0), 0.0, 65535.0).astype(np.uint16)
            cv2.imwrite(dep_dst, dep_u16)
            dep_size = [int(dep_u16.shape[1]), int(dep_u16.shape[0])]
            dep_rel = dep_rel_cand
            dep_sha = _sha256_file(dep_dst)

        frames_map[f_key] = {
            'frame_idx': raw_fi,
            'rgb_file': rgb_rel,
            'depth_file': dep_rel,
            'depth_scale_mm': 1000.0,
            'rgb_size': rgb_size,
            'depth_size': dep_size,
            'T_d2w': np.asarray(T_d2w, dtype=np.float64).tolist(),
            'rgb_sha256': _sha256_file(rgb_dst),
            'depth_sha256': dep_sha,
        }
        dirty = True

    if dirty:
        _write_json_lf(meta_path, scene_meta)
    return scene_meta


def _serialize_loci(loci: Sequence[Dict[str, Any]], npz_payload: Dict[str, Any], prefix: str) -> List[Dict[str, Any]]:
    clusters_meta = []
    for k, loc in enumerate(loci):
        cpts = np.asarray(loc.get('pts_aligned', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
        npz_payload[f'{prefix}c_{k}_pts'] = cpts
        clusters_meta.append({
            'cand_id': k + 1,
            'bbox': [float(x) for x in loc['bbox']],
            'n_frames': int(loc.get('n_frames', 1)),
            'mean_score': float(loc.get('mean_score', 0.5)),
            'seg_prompt': str(loc.get('seg_prompt', 'object')),
            'extents': _json_safe(loc.get('extents')),
        })
    return clusters_meta


def write_sparf_pool_v2_query(
    pool_dir: str,
    *,
    idx: int,
    scene: str,
    desc: str,
    sanitized_parse: Dict[str, Any],
    lex: Dict[str, Any],
    cues: Dict[str, Any],
    base_frame_indices: Sequence[int],
    zoom_frame_indices: Sequence[int],
    active_frame_indices: Sequence[int],
    all_triples: Sequence[Tuple[str, str, np.ndarray]],
    loci: Sequence[Dict[str, Any]],
    anchors_meta: Sequence[Dict[str, Any]],
    anchors_pts: Sequence[np.ndarray],
    pts_scene: np.ndarray,
    cols_scene: np.ndarray,
    info: Dict[str, Any],
    axis: np.ndarray,
    ref_frame: Optional[Dict[str, Any]],
    fg: Optional[Dict[str, Any]],
    zoom_triggered: bool,
    zoom_reason: str,
    synonym_fallback_used: bool,
    rescue_policy: str = 'frozen_pre_vlm',
    rescue_branch: Optional[Dict[str, Any]] = None,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    run_id: str = '',
    sparf_code_sha256: str = '',
) -> str:
    """Write one lossless sparf_pool_v2 query record + scene-deduplicated RGB-D frames."""
    all_needed_frames = list(active_frame_indices)
    if rescue_branch and rescue_branch.get('active_frame_indices'):
        all_needed_frames.extend(rescue_branch['active_frame_indices'])
    _persist_scene_frames(pool_dir, scene, all_needed_frames, all_triples, info, axis, dep_cache=dep_cache)

    q_dir = os.path.join(pool_dir, 'queries')
    os.makedirs(q_dir, exist_ok=True)

    # Lossless exact inference arrays (NO 80k / 2k downsampling!)
    npz_payload: Dict[str, Any] = {
        'axis': np.asarray(axis, dtype=np.float64),
        'pts_scene': np.asarray(pts_scene, dtype=np.float32),
        'cols_scene': np.asarray(cols_scene, dtype=np.uint8),
    }
    clusters_meta = _serialize_loci(loci, npz_payload, prefix='')
    for ai, a_pts in enumerate(anchors_pts):
        npz_payload[f'a_{ai}_pts'] = np.asarray(a_pts, dtype=np.float32)

    rescue_meta = None
    if rescue_branch is not None:
        r_loci = rescue_branch.get('loci') or []
        r_clusters_meta = _serialize_loci(r_loci, npz_payload, prefix='r_')
        rescue_meta = {
            'active_frame_indices': [int(i) for i in (rescue_branch.get('active_frame_indices') or [])],
            'clusters_meta': r_clusters_meta,
            'ref_frame': _json_safe(rescue_branch.get('ref_frame')),
            'fg': _json_safe(rescue_branch.get('fg')),
            'trigger_reason': str(rescue_branch.get('trigger_reason') or 'post_vlm_falsification'),
        }

    npz_name = f'pool_q{int(idx):03d}.npz'
    npz_path = os.path.join(q_dir, npz_name)
    np.savez_compressed(npz_path, **npz_payload)
    npz_sha = _sha256_file(npz_path)

    desc_sha = hashlib.sha256(str(desc).encode('utf-8')).hexdigest()
    meta = {
        'schema_version': SCHEMA_VERSION,
        'run_id': str(run_id or ''),
        'sparf_code_sha256': str(sparf_code_sha256 or ''),
        'rescue_policy': str(rescue_policy),
        'idx': int(idx),
        'scene_id': str(scene),
        'description': str(desc),
        'description_sha256': desc_sha,
        'sanitized_parse': _json_safe(sanitized_parse),
        'lex': _json_safe(lex),
        'cues': _json_safe(cues),
        'base_frame_indices': [int(i) for i in base_frame_indices],
        'zoom_frame_indices': [int(i) for i in zoom_frame_indices],
        'active_frame_indices': [int(i) for i in active_frame_indices],
        'clusters_meta': clusters_meta,
        'anchors_meta': _json_safe(list(anchors_meta)),
        'ref_frame': _json_safe(ref_frame),
        'fg': _json_safe(fg),
        'zoom_triggered': bool(zoom_triggered),
        'zoom_reason': str(zoom_reason or ''),
        'synonym_fallback_used': bool(synonym_fallback_used),
        'rescue_branch': rescue_meta,
        'npz_file': npz_name,
        'npz_sha256': npz_sha,
        'complete': True,
    }
    json_path = os.path.join(q_dir, f'pool_q{int(idx):03d}.json')
    _write_json_lf(json_path, meta)
    return json_path


def write_sparf_pool_v2_manifest(
    pool_dir: str,
    *,
    run_id: str,
    planned_ids: Sequence[int],
    cfg: Dict[str, Any],
    rescue_policy: str,
    sparf_code_sha256: str = '',
) -> str:
    mf_path = os.path.join(pool_dir, 'pool_manifest.json')
    payload = {
        'schema_version': SCHEMA_VERSION,
        'run_id': str(run_id),
        'sparf_code_sha256': str(sparf_code_sha256),
        'rescue_policy': str(rescue_policy),
        'n_planned': len(planned_ids),
        'planned_ids': [int(i) for i in planned_ids],
        'cfg': _json_safe(cfg),
    }
    _write_json_lf(mf_path, payload)
    return mf_path


def reconstruct_active_triples(
    pool_dir: str,
    scene: str,
    frame_indices: Sequence[int],
    verify_sha256: bool = True,
) -> Tuple[List[Tuple[str, str, np.ndarray]], Dict[str, Any], np.ndarray]:
    """Reconstruct (local_rgb_path, local_depth_path, T_d2w) strictly from <pool_dir>/scenes/<scene>/."""
    sc_dir = os.path.join(pool_dir, 'scenes', str(scene))
    meta_path = os.path.join(sc_dir, 'scene_meta.json')
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f'[sparf_pool_v2] Missing scene_meta.json: {meta_path}')
    scene_meta = json.load(open(meta_path, encoding='utf-8'))
    if scene_meta.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(f'[sparf_pool_v2] Unexpected scene schema: {scene_meta.get("schema_version")}')
    frames_map = scene_meta.get('frames') or {}
    info = scene_meta.get('info') or {}
    axis = np.asarray(scene_meta['axis'], dtype=np.float64)

    triples: List[Tuple[str, str, np.ndarray]] = []
    for fi in frame_indices:
        f_key = str(int(fi))
        if f_key not in frames_map:
            raise KeyError(f'[sparf_pool_v2] Missing frame_idx={fi} in {meta_path}')
        f_rec = frames_map[f_key]
        rgb_abs = os.path.join(sc_dir, f_rec['rgb_file'])
        if not os.path.isfile(rgb_abs):
            raise FileNotFoundError(f'[sparf_pool_v2] Missing RGB file: {rgb_abs}')
        if verify_sha256 and f_rec.get('rgb_sha256'):
            if _sha256_file(rgb_abs) != f_rec['rgb_sha256']:
                raise ValueError(f'[sparf_pool_v2] Corrupted RGB sha256: {rgb_abs}')

        dep_abs = ''
        if f_rec.get('depth_file'):
            dep_abs = os.path.join(sc_dir, f_rec['depth_file'])
            if not os.path.isfile(dep_abs):
                raise FileNotFoundError(f'[sparf_pool_v2] Missing depth file: {dep_abs}')
            if verify_sha256 and f_rec.get('depth_sha256'):
                if _sha256_file(dep_abs) != f_rec['depth_sha256']:
                    raise ValueError(f'[sparf_pool_v2] Corrupted depth sha256: {dep_abs}')

        T_d2w = np.asarray(f_rec['T_d2w'], dtype=np.float64)
        triples.append((rgb_abs, dep_abs, T_d2w))
    return triples, info, axis


def load_sparf_pool_v2_query(
    pool_dir: str,
    idx: int,
    verify_sha256: bool = True,
    use_rescue_branch: bool = False,
) -> Dict[str, Any]:
    """Load and validate one sparf_pool_v2 query strictly from local pool_dir (zero external paths)."""
    q_dir = os.path.join(pool_dir, 'queries')
    json_path = os.path.join(q_dir, f'pool_q{int(idx):03d}.json')
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f'[sparf_pool_v2] Missing query json: {json_path}')
    meta = json.load(open(json_path, encoding='utf-8'))
    if meta.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(f'[sparf_pool_v2] Unsupported schema {meta.get("schema_version")} in {json_path}')
    if not meta.get('complete'):
        raise ValueError(f'[sparf_pool_v2] Incomplete query record: {json_path}')

    npz_path = os.path.join(q_dir, meta['npz_file'])
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f'[sparf_pool_v2] Missing query npz: {npz_path}')
    if verify_sha256 and meta.get('npz_sha256'):
        if _sha256_file(npz_path) != meta['npz_sha256']:
            raise ValueError(f'[sparf_pool_v2] Corrupted npz sha256: {npz_path}')

    npz = np.load(npz_path)
    pts_scene = np.asarray(npz['pts_scene'], dtype=np.float32)
    cols_scene = np.asarray(npz['cols_scene'], dtype=np.uint8)
    axis_npz = np.asarray(npz['axis'], dtype=np.float64)

    branch_prefix = ''
    if use_rescue_branch and meta.get('rescue_branch') is not None:
        rb = meta['rescue_branch']
        clusters_meta = rb['clusters_meta']
        frame_indices = rb['active_frame_indices']
        ref_frame_saved = rb.get('ref_frame')
        fg_saved = rb.get('fg')
        branch_prefix = 'r_'
    else:
        clusters_meta = meta['clusters_meta']
        frame_indices = meta['active_frame_indices']
        ref_frame_saved = meta.get('ref_frame')
        fg_saved = meta.get('fg')

    loci: List[Dict[str, Any]] = []
    for k, cm in enumerate(clusters_meta):
        key = f'{branch_prefix}c_{k}_pts'
        if key not in npz:
            raise KeyError(f'[sparf_pool_v2] Missing candidate array {key} in {npz_path}')
        loc = dict(cm)
        loc['pts_aligned'] = np.asarray(npz[key], dtype=np.float32)
        loci.append(loc)

    anchors_meta = meta.get('anchors_meta') or []
    anchors_pts: List[np.ndarray] = []
    for ai in range(len(anchors_meta)):
        akey = f'a_{ai}_pts'
        if akey not in npz:
            raise KeyError(f'[sparf_pool_v2] Missing anchor array {akey} in {npz_path}')
        anchors_pts.append(np.asarray(npz[akey], dtype=np.float32))

    active_triples, info, axis_sc = reconstruct_active_triples(
        pool_dir, meta['scene_id'], frame_indices, verify_sha256=verify_sha256,
    )
    return {
        'meta': meta,
        'idx': int(meta['idx']),
        'scene_id': str(meta['scene_id']),
        'description': str(meta['description']),
        'sanitized_parse': meta['sanitized_parse'],
        'lex': meta['lex'],
        'cues': meta['cues'],
        'pts_scene': pts_scene,
        'cols_scene': cols_scene,
        'axis': axis_npz if axis_npz.shape == (4, 4) else axis_sc,
        'info': info,
        'active_frame_indices': [int(i) for i in frame_indices],
        'active_triples': active_triples,
        'loci': loci,
        'anchors_meta': anchors_meta,
        'anchors_pts': anchors_pts,
        'ref_frame_saved': ref_frame_saved,
        'fg_saved': fg_saved,
        'used_rescue_branch': bool(branch_prefix == 'r_'),
    }
