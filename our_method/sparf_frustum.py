# -*- coding: utf-8 -*-
"""SPARF-3D Pillar I: SE(3) Submodular Frustum Coverage & Calibrated Lexical-Hierarchy Lifting.

Components:
  1. select_submodular_frustum_frames:
     Lazy-greedy (Nemhauser-Wolsey) monotone submodular maximization over directional
     3D surface voxel coverage F(S) = sum_{(x, q)} max_{t in S} w(x, q, t) across
     4 horizontal viewing quadrants q in {0, 1, 2, 3}. Falls back cleanly to SE(3)
     farthest-point pose coverage when depth files are unavailable.
  2. select_anchor_frustum_zoom_frames:
     Pure pose-geometry (<5 ms CPU) selection of K_zoom unvisited frames intersecting
     a 3D target search sphere around a grounded anchor with azimuthal viewing diversity.
  3. build_lexical_hierarchy:
     Non-destructive calibrated lexical hierarchy (c_spec, c_head, synonyms) with an
     explicit non-standalone head-noun blocklist (never turning "trash can" -> "can"
     or "toilet paper" -> "paper").
  4. segment_multi_prompt_shared_vision & merge_frame_prompt_instances:
     Safe Sam3Model shared vision-encoder wrapper (transformers 5.4.0 verified:
     _cast_inputs fp16 cast, attention_mask + target_sizes preservation, sequential
     batch_size=1 prompt decode, immediate GPU tensor release, zero OOM swallowing)
     with automatic fallback to sub_tools.segment_mask.
"""
import heapq
import math
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Curated compound -> (head_noun, synonyms) table for common ScanRefer/Nr3D misses
_CURATED_LEXICAL_MAP: Dict[str, Tuple[str, List[str]]] = {
    'fridge freezer': ('refrigerator', ['fridge']),
    'mini fridge': ('refrigerator', ['fridge']),
    'kitchen refrigerator': ('refrigerator', ['fridge']),
    'fridge': ('refrigerator', []),
    'refrigerator': ('fridge', []),
    'bookshelf': ('shelf', ['bookcase']),
    'bookcase': ('shelf', ['bookshelf']),
    'end table': ('table', ['nightstand', 'side table']),
    'side table': ('table', ['nightstand', 'end table']),
    'coffee table': ('table', []),
    'nightstand': ('table', ['cabinet', 'stand']),
    'night stand': ('table', ['cabinet', 'nightstand']),
    'storage bin': ('box', ['bin', 'container']),
    'trash can': ('bin', ['garbage can', 'wastebasket']),
    'garbage can': ('bin', ['trash can', 'wastebasket']),
    'recycling bin': ('bin', ['trash can']),
    'trash bin': ('bin', ['trash can']),
    'office chair': ('chair', ['armchair']),
    'desk chair': ('chair', ['office chair']),
    'rolling chair': ('chair', ['office chair']),
    'swivel chair': ('chair', ['office chair']),
    'folding chair': ('chair', []),
    'dining chair': ('chair', []),
    'kitchen table chair': ('chair', []),
    'armchair': ('chair', []),
    'sofa chair': ('chair', ['armchair']),
    'couch': ('sofa', []),
    'sofa': ('couch', []),
    'tv stand': ('cabinet', ['table', 'shelf']),
    'file cabinet': ('cabinet', ['drawer']),
    'filing cabinet': ('cabinet', ['drawer']),
    'kitchen cabinet': ('cabinet', ['cupboard']),
    'bathroom cabinet': ('cabinet', ['vanity']),
    'sink basin': ('sink', ['bathroom sink', 'washbasin']),
    'bathroom sink': ('sink', ['washbasin', 'vanity sink']),
    'kitchen sink': ('sink', ['washbasin']),
    'sink': ('sink', ['bathroom sink', 'washbasin', 'vanity sink']),
    'curtain': ('curtain', ['drapes', 'window curtain']),
    'pillow': ('pillow', ['cushion']),
    'towel': ('towel', ['bath towel', 'hand towel']),
    'whiteboard': ('board', []),
    'blackboard': ('board', []),
    'chalkboard': ('board', []),
    'toilet paper': ('tissue', ['paper roll']),
    'toilet paper dispenser': ('dispenser', ['toilet paper']),
    'washing machine': ('washer', ['appliance']),
    'laundry basket': ('basket', ['hamper']),
    'footrest': ('ottoman', ['stool']),
    'ottoman': ('stool', ['bench']),
    'instrument backpack': ('backpack', ['bag']),
    'backpack': ('bag', []),
    'closet door': ('door', []),
    'bathroom door': ('door', []),
    'shower curtain': ('curtain', []),
    'bath towel': ('towel', []),
    'hand towel': ('towel', []),
    'computer monitor': ('monitor', ['screen']),
    'tv monitor': ('tv', ['monitor', 'screen']),
    'television': ('tv', ['monitor']),
    'coffee maker': ('appliance', ['machine']),
    'water bottle': ('bottle', []),
    'throw pillow': ('pillow', ['cushion']),
    'bed pillow': ('pillow', []),
}

# Last words that MUST NOT be auto-extracted as standalone c_head via generic fallback!
_NON_STANDALONE_HEAD_BLOCKLIST = {
    'can', 'paper', 'machine', 'switch', 'stand', 'holder', 'dispenser', 'maker',
    'unit', 'set', 'kit', 'pad', 'mat', 'bar', 'rack', 'case', 'pack', 'top',
    'bottom', 'side', 'cover', 'liner', 'roll', 'strip', 'panel', 'frame', 'box',
    'item', 'object', 'thing', 'piece', 'one', 'area', 'part',
}

_STRIP_MODS = {
    'black', 'white', 'brown', 'gray', 'grey', 'green', 'blue', 'red', 'tan',
    'beige', 'yellow', 'orange', 'purple', 'pink', 'silver', 'gold', 'dark',
    'light', 'wooden', 'wood', 'metal', 'metallic', 'plastic', 'glass', 'fabric',
    'leather', 'cloth', 'rectangular', 'round', 'square', 'circular', 'oval',
    'small', 'large', 'medium', 'big', 'tiny', 'tall', 'short', 'long', 'wide',
    'narrow', 'plain', 'floral', 'striped', 'stainless', 'steel', 'padded',
}


def _clean_phrase(s: str) -> str:
    s = re.sub(r'\s+', ' ', str(s or '').strip().lower()).strip('.,;:!?')
    return s


def build_lexical_hierarchy(
    target_cls: str,
    description: str = '',
    alt_cls: str = '',
) -> Dict[str, Any]:
    """Build non-destructive calibrated lexical hierarchy (c_spec, c_head, synonyms)."""
    raw = _clean_phrase(target_cls)
    if not raw:
        raw = 'object'

    # Handle explicit slash pair like "counter/desk" -> equal-priority dual prompts
    slash_partner = ''
    if '/' in raw:
        parts = [_clean_phrase(p) for p in raw.split('/') if _clean_phrase(p)]
        if len(parts) >= 2:
            raw = parts[0]
            slash_partner = parts[1]

    # Normalize light color/size modifiers only if phrase not directly in curated map
    c_spec = raw
    if c_spec not in _CURATED_LEXICAL_MAP:
        toks = c_spec.split()
        if len(toks) >= 2:
            stripped = [w for w in toks if w not in _STRIP_MODS]
            if stripped:
                c_spec = ' '.join(stripped)

    c_head = ''
    synonyms: List[str] = []

    if slash_partner and slash_partner != c_spec:
        c_head = slash_partner

    if c_spec in _CURATED_LEXICAL_MAP:
        cur_head, cur_syns = _CURATED_LEXICAL_MAP[c_spec]
        if not c_head and cur_head != c_spec:
            c_head = cur_head
        for syn in cur_syns:
            if syn not in (c_spec, c_head) and syn not in synonyms:
                synonyms.append(syn)
    else:
        # Generic multi-word head fallback, strictly guarded by _NON_STANDALONE_HEAD_BLOCKLIST
        toks = c_spec.split()
        if not c_head and len(toks) >= 2:
            last_tok = toks[-1]
            if last_tok not in _NON_STANDALONE_HEAD_BLOCKLIST and len(last_tok) >= 3:
                c_head = last_tok

    alt_clean = _clean_phrase(alt_cls)
    if alt_clean and alt_clean not in (c_spec, c_head, 'object') and alt_clean not in synonyms:
        if not c_head and alt_clean not in _NON_STANDALONE_HEAD_BLOCKLIST:
            c_head = alt_clean
        else:
            synonyms.append(alt_clean)

    # Also detect slash partner inside description if missed in target_cls
    if not slash_partner and description:
        m_sl = re.search(r'\b([a-z]{3,14})/([a-z]{3,14})\b', str(description).lower())
        if m_sl:
            p1, p2 = m_sl.group(1), m_sl.group(2)
            partner = p2 if p1 == c_spec else (p1 if p2 == c_spec else '')
            if partner and partner not in (c_spec, c_head) and partner not in _NON_STANDALONE_HEAD_BLOCKLIST:
                if not c_head:
                    c_head = partner
                elif partner not in synonyms:
                    synonyms.append(partner)

    primary_prompts = [c_spec]
    prompt_weights = {c_spec: 1.0}
    if c_head and c_head != c_spec:
        primary_prompts.append(c_head)
        # Slash partners get equal 0.90 weight; broader head nouns get calibrated 0.72 weight
        prompt_weights[c_head] = 0.90 if (c_head == slash_partner) else 0.72

    return {
        'c_spec': c_spec,
        'c_head': c_head,
        'synonyms': synonyms,
        'primary_prompts': primary_prompts,
        'prompt_weights': prompt_weights,
    }


def _extract_depth_intrinsics(info: Dict[str, Any], dep_h: int, dep_w: int) -> Tuple[float, float, float, float]:
    base_w = float(info.get('depthWidth', dep_w) or dep_w)
    base_h = float(info.get('depthHeight', dep_h) or dep_h)
    sx = float(dep_w) / max(base_w, 1.0)
    sy = float(dep_h) / max(base_h, 1.0)
    fx = float(info.get('fx_depth', info.get('fx_color', 577.87))) * sx
    fy = float(info.get('fy_depth', info.get('fy_color', 577.87))) * sy
    mx = float(info.get('mx_depth', base_w * 0.5)) * sx
    my = float(info.get('my_depth', base_h * 0.5)) * sy
    return fx, fy, mx, my


def _pose_se3_distance(T1: np.ndarray, T2: np.ndarray, rot_weight: float = 0.85) -> float:
    dp = float(np.linalg.norm(T1[:3, 3] - T2[:3, 3]))
    tr = float(np.trace(T1[:3, :3].T @ T2[:3, :3]))
    ang = float(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
    return dp + rot_weight * ang


def _se3_fps_fallback(all_triples: Sequence[Tuple[str, str, np.ndarray]], k_frames: int) -> List[int]:
    n = len(all_triples)
    valid_idx = [i for i, t in enumerate(all_triples) if np.asarray(t[2]).shape == (4, 4) and np.isfinite(t[2]).all()]
    if len(valid_idx) <= k_frames:
        return valid_idx
    poses = [np.asarray(all_triples[i][2], dtype=np.float64) for i in valid_idx]
    chosen_local = [0]
    min_d = np.array([_pose_se3_distance(poses[0], p) for p in poses], dtype=np.float64)
    for _ in range(k_frames - 1):
        nxt = int(np.argmax(min_d))
        chosen_local.append(nxt)
        d_new = np.array([_pose_se3_distance(poses[nxt], p) for p in poses], dtype=np.float64)
        min_d = np.minimum(min_d, d_new)
    return sorted(valid_idx[i] for i in chosen_local)


def select_submodular_frustum_frames(
    all_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    k_frames: int = 24,
    voxel_size: float = 0.25,
    scan_cap: int = 96,
    grid_w: int = 16,
    grid_h: int = 12,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    depth_loader: Optional[Callable[[str], Optional[np.ndarray]]] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Select K frames maximizing monotone submodular directional 3D frustum voxel coverage.

    Uses actual pixel coordinates (u_d, v_d) on [0, W_d) x [0, H_d) before dividing by
    (fx_d, fy_d), guards non-finite poses, and falls back to SE(3) FPS if depth is absent.
    """
    t0 = time.perf_counter()
    n_all = len(all_triples)
    k = max(1, min(int(k_frames), n_all))
    # Pre-filter up to scan_cap evenly spaced frames with finite SE(3) poses (bounds disk PNG I/O)
    valid_all = [
        i for i, t in enumerate(all_triples)
        if np.asarray(t[2]).shape == (4, 4) and bool(np.isfinite(t[2]).all())
    ]
    if not valid_all:
        return [], {'method': 'degenerate', 'n_scanned': 0, 'n_voxels_covered': 0, 'coverage_ratio_vs_scanned': 0.0, 'elapsed_ms': 0.0}

    if len(valid_all) <= k:
        return valid_all, {
            'method': 'all_frames', 'n_scanned': len(valid_all), 'n_voxels_covered': 0,
            'coverage_ratio_vs_scanned': 1.0, 'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if len(valid_all) > int(scan_cap):
        sub_pos = np.round(np.linspace(0, len(valid_all) - 1, int(scan_cap))).astype(int)
        cand_indices = [valid_all[int(p)] for p in sub_pos]
    else:
        cand_indices = list(valid_all)

    axis_arr = np.asarray(axis, dtype=np.float64)
    if axis_arr.shape != (4, 4) or not np.isfinite(axis_arr).all():
        axis_arr = np.eye(4, dtype=np.float64)

    cache = dep_cache if dep_cache is not None else {}

    def _load_dep_m(rgb_p: str, dep_p: str) -> Optional[np.ndarray]:
        if depth_loader is not None:
            return depth_loader(dep_p)
        if rgb_p in cache:
            return cache[rgb_p]
        dep_m = None
        if dep_p and os.path.exists(dep_p):
            raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
            if raw is not None:
                dep_m = raw.astype(np.float32) / 1000.0
        if dep_cache is not None and len(cache) < 256:
            cache[rgb_p] = dep_m
        return dep_m

    # Build sparse per-frame directional voxel utility maps: frame_vox[local_i] = {vox_quad_key: weight}
    frame_vox: List[Dict[Tuple[int, int, int, int], float]] = []
    global_max_w: Dict[Tuple[int, int, int, int], float] = {}
    depth_hits = 0

    inv_vs = 1.0 / max(float(voxel_size), 0.05)

    for orig_i in cand_indices:
        rgb_p, dep_p, T_d2w = all_triples[orig_i]
        dep_m = _load_dep_m(rgb_p, dep_p)
        vmap: Dict[Tuple[int, int, int, int], float] = {}
        if dep_m is not None and dep_m.ndim == 2 and dep_m.size > 0:
            dh, dw = dep_m.shape[:2]
            fx, fy, mx, my = _extract_depth_intrinsics(info, dh, dw)
            # Sample actual pixel coordinates strictly inside [0, dw) x [0, dh)
            us = np.linspace(0, dw - 1, int(grid_w), dtype=np.int32)
            vs = np.linspace(0, dh - 1, int(grid_h), dtype=np.int32)
            uu, vv = np.meshgrid(us, vs)
            uu_f, vv_f = uu.reshape(-1), vv.reshape(-1)
            zz = dep_m[vv_f, uu_f].astype(np.float64)
            ok = np.isfinite(zz) & (zz >= 0.40) & (zz <= 4.50)
            if np.any(ok):
                depth_hits += 1
                z_ok = zz[ok]
                x_cam = (uu_f[ok] - mx) * z_ok / max(fx, 1e-6)
                y_cam = (vv_f[ok] - my) * z_ok / max(fy, 1e-6)
                pts_d = np.stack([x_cam, y_cam, z_ok, np.ones_like(z_ok)], axis=1)
                M = axis_arr @ np.asarray(T_d2w, dtype=np.float64)
                pts_w = (M @ pts_d.T).T[:, :3]
                cam_xy = M[:2, 3]

                # Range utility peaking near 1.8m (clear medium shot, neither clipped nor tiny)
                w_rng = np.exp(-((z_ok - 1.8) / 1.4) ** 2)
                # 4 azimuthal viewing quadrants q in {0, 1, 2, 3}
                ang = np.arctan2(pts_w[:, 1] - cam_xy[1], pts_w[:, 0] - cam_xy[0])
                quads = np.floor((ang + math.pi) / (0.5 * math.pi)).astype(np.int32) % 4
                vq = np.floor(pts_w * inv_vs).astype(np.int32)

                for j in range(len(z_ok)):
                    key = (int(vq[j, 0]), int(vq[j, 1]), int(vq[j, 2]), int(quads[j]))
                    wj = float(w_rng[j])
                    if wj > vmap.get(key, 0.0):
                        vmap[key] = wj
                    if wj > global_max_w.get(key, 0.0):
                        global_max_w[key] = wj
        frame_vox.append(vmap)

    # If depth maps were unavailable, gracefully fall back to SE(3) pose coverage
    if depth_hits < max(2, k // 3) or not global_max_w:
        fb_idx = _se3_fps_fallback(all_triples, k)
        return fb_idx, {
            'method': 'se3_fps_fallback', 'n_scanned': len(cand_indices), 'n_voxels_covered': 0,
            'coverage_ratio_vs_scanned': 0.0, 'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Lazy-greedy monotone submodular maximization via max-heap (-gain, tie_idx)
    cur_cov: Dict[Tuple[int, int, int, int], float] = {}
    heap: List[Tuple[float, int]] = []
    for li, vmap in enumerate(frame_vox):
        init_gain = sum(vmap.values())
        heapq.heappush(heap, (-init_gain, li))

    chosen_local: List[int] = []
    chosen_set = set()
    total_obj = 0.0

    while len(chosen_local) < k and heap:
        neg_est, li = heapq.heappop(heap)
        if li in chosen_set:
            continue
        # Recompute exact marginal gain for li
        vmap = frame_vox[li]
        gain = 0.0
        for key, w in vmap.items():
            prev = cur_cov.get(key, 0.0)
            if w > prev:
                gain += (w - prev)
        # Lazy check: if still >= next heap upper bound, accept immediately!
        if not heap or gain >= -heap[0][0] - 1e-12:
            chosen_local.append(li)
            chosen_set.add(li)
            total_obj += gain
            for key, w in vmap.items():
                if w > cur_cov.get(key, 0.0):
                    cur_cov[key] = w
        else:
            heapq.heappush(heap, (-gain, li))

    # Top up with SE(3) diverse frames if fewer than k had non-zero depth
    if len(chosen_local) < k:
        for li in range(len(cand_indices)):
            if li not in chosen_set:
                chosen_local.append(li)
                chosen_set.add(li)
                if len(chosen_local) >= k:
                    break

    selected_orig = sorted(cand_indices[li] for li in chosen_local)
    max_possible = sum(global_max_w.values())
    cov_ratio = total_obj / max(max_possible, 1e-9)
    return selected_orig, {
        'method': 'submodular_frustum',
        'n_scanned': len(cand_indices),
        'n_voxels_covered': len(cur_cov),
        'n_voxels_total_scanned': len(global_max_w),
        'coverage_ratio_vs_scanned': round(float(cov_ratio), 4),
        'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
    }


def select_anchor_frustum_zoom_frames(
    all_triples: Sequence[Tuple[str, str, np.ndarray]],
    search_center: Sequence[float],
    search_radius: float,
    info: Dict[str, Any],
    axis: np.ndarray,
    exclude_indices: Sequence[int] = (),
    k_zoom: int = 8,
) -> List[int]:
    """Select up to k_zoom unvisited trajectory frames observing a 3D target search sphere (<5 ms CPU)."""
    if not all_triples or int(k_zoom) <= 0:
        return []
    excl = set(int(i) for i in exclude_indices)
    axis_arr = np.asarray(axis, dtype=np.float64)
    if axis_arr.shape != (4, 4) or not np.isfinite(axis_arr).all():
        return []
    try:
        axis_inv = np.linalg.inv(axis_arr)
    except np.linalg.LinAlgError:
        return []

    # Optional colorToDepthExtrinsics alignment (supports both 16-list and (4,4) ndarray)
    c2d = info.get('colorToDepthExtrinsics')
    if c2d is not None and np.asarray(c2d).size == 16:
        T_c2d = np.asarray(c2d, dtype=np.float64).reshape(4, 4)
        try:
            T_d2c = np.linalg.inv(T_c2d) if np.isfinite(T_c2d).all() else np.eye(4)
        except np.linalg.LinAlgError:
            T_d2c = np.eye(4)
    else:
        T_d2c = np.eye(4)

    cw = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch = float(info.get('colorHeight', 968.0) or 968.0)
    fx = float(info.get('fx_color', 1170.0) or 1170.0)
    fy = float(info.get('fy_color', 1170.0) or 1170.0)
    mx = float(info.get('mx_color', cw * 0.5))
    my = float(info.get('my_color', ch * 0.5))

    ctr_al = np.asarray(search_center, dtype=np.float64).reshape(3)
    if not np.isfinite(ctr_al).all():
        return []
    ctr_w = (axis_inv @ np.array([ctr_al[0], ctr_al[1], ctr_al[2], 1.0], dtype=np.float64))[:3]
    r_pad = max(0.25, float(search_radius))

    candidates = []
    for idx, (_, _, T_d2w) in enumerate(all_triples):
        if idx in excl:
            continue
        T = np.asarray(T_d2w, dtype=np.float64)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            continue
        try:
            T_w2d = np.linalg.inv(T)
        except np.linalg.LinAlgError:
            continue
        p_d = T_w2d @ np.array([ctr_w[0], ctr_w[1], ctr_w[2], 1.0], dtype=np.float64)
        p_c = T_d2c @ p_d
        z = float(p_c[2])
        if not (0.45 <= z <= 4.5 + r_pad):
            continue
        u = fx * (float(p_c[0]) / z) + mx
        v = fy * (float(p_c[1]) / z) + my
        # Allow search sphere projection margin
        margin_u = fx * r_pad / z
        margin_v = fy * r_pad / z
        if not (-margin_u <= u <= cw + margin_u and -margin_v <= v <= ch + margin_v):
            continue
        # Score by ideal viewing range (1.2-2.8m) and image centeredness
        du = abs(u - 0.5 * cw) / max(0.5 * cw, 1.0)
        dv = abs(v - 0.5 * ch) / max(0.5 * ch, 1.0)
        center_s = max(0.05, 1.0 - 0.45 * math.hypot(du, dv))
        dist_s = math.exp(-((z - 1.9) / 1.3) ** 2)
        score = center_s * dist_s
        cam_al = (axis_arr @ np.array([T[0, 3], T[1, 3], T[2, 3], 1.0], dtype=np.float64))[:2]
        az = math.atan2(float(cam_al[1] - ctr_al[1]), float(cam_al[0] - ctr_al[0]))
        candidates.append((score, idx, az))

    if not candidates:
        return []

    # Greedy azimuthal diversity selection (best score first, then maximize min angular separation)
    candidates.sort(key=lambda x: x[0], reverse=True)
    picked = [candidates[0]]
    used = {candidates[0][1]}
    while len(picked) < int(k_zoom) and len(used) < len(candidates):
        best_item = None
        best_val = -1.0
        for item in candidates:
            if item[1] in used:
                continue
            min_ang = min(
                abs(math.atan2(math.sin(item[2] - p[2]), math.cos(item[2] - p[2])))
                for p in picked
            )
            val = item[0] * (0.40 + 0.60 * min(1.0, min_ang / math.radians(40.0)))
            if val > best_val:
                best_val = val
                best_item = item
        if best_item is None:
            break
        picked.append(best_item)
        used.add(best_item[1])
    return sorted(p[1] for p in picked)


def _cast_float_tensors_to_model_dtype(inputs: Dict[str, Any], model: Any) -> Dict[str, Any]:
    import torch
    try:
        mdtype = next(model.parameters()).dtype
    except Exception:
        return inputs
    if mdtype == torch.float32:
        return inputs
    for k, v in list(inputs.items()):
        if torch.is_tensor(v) and v.is_floating_point():
            inputs[k] = v.to(mdtype)
    return inputs


def _to_device(inputs: Dict[str, Any], device: Any) -> Dict[str, Any]:
    if hasattr(inputs, 'to'):
        return inputs.to(device)
    import torch
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


def _extract_instances_from_sam_result(
    res: Dict[str, Any],
    prompt: str,
    prompt_weight: float,
    frame_idx: int,
) -> List[Dict[str, Any]]:
    masks = res.get('masks') if isinstance(res, dict) else None
    scores = res.get('scores') if isinstance(res, dict) else None
    if masks is None or len(masks) == 0:
        return []
    out = []
    for i in range(len(masks)):
        m = masks[i]
        if hasattr(m, 'detach'):
            m = m.detach().cpu().numpy()
        m_bool = np.asarray(m) > 0.5
        if m_bool.ndim == 3:
            m_bool = m_bool[0]
        if int(m_bool.sum()) < 25:
            continue
        sc = float(scores[i].item() if hasattr(scores[i], 'item') else scores[i]) if (scores is not None and i < len(scores)) else 0.5
        out.append({
            'mask': m_bool,
            'score': sc,
            'weight': float(prompt_weight),
            'eff_score': float(sc * prompt_weight),
            'prompt': str(prompt),
            'inst_uid': f'f{frame_idx}_{prompt}_{i}',
        })
    return out


def encode_frame_vision_features(proc: Any, model: Any, raw_image: Any) -> Tuple[Any, List[List[int]]]:
    """Encode raw_image ONCE via Sam3Model.get_vision_features with strict fp16 dtype casting."""
    import torch
    device = getattr(model, 'device', None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = 'cpu'
    img_inputs = proc(images=raw_image, return_tensors='pt')
    orig_sizes = img_inputs.get('original_sizes')
    if orig_sizes is not None:
        target_sizes = orig_sizes.tolist() if hasattr(orig_sizes, 'tolist') else list(orig_sizes)
    else:
        target_sizes = [[int(raw_image.height), int(raw_image.width)]]
    img_inputs = _to_device(img_inputs, device)
    img_inputs = _cast_float_tensors_to_model_dtype(img_inputs, model)
    with torch.no_grad():
        vision_embeds = model.get_vision_features(pixel_values=img_inputs['pixel_values'])
    return vision_embeds, target_sizes


def decode_prompt_with_vision_features(
    proc: Any,
    model: Any,
    vision_embeds: Any,
    target_sizes: List[List[int]],
    prompt: str,
    threshold: float = 0.22,
) -> Dict[str, Any]:
    """Decode one prompt reusing precomputed vision_embeds (batch_size=1, preserves attention_mask)."""
    import torch
    device = getattr(model, 'device', None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = 'cpu'
    txt_inputs = proc(text=str(prompt), return_tensors='pt')
    txt_inputs = _to_device(txt_inputs, device)
    fwd_kwargs: Dict[str, Any] = {
        'vision_embeds': vision_embeds,
        'input_ids': txt_inputs['input_ids'],
    }
    if 'attention_mask' in txt_inputs and txt_inputs['attention_mask'] is not None:
        fwd_kwargs['attention_mask'] = txt_inputs['attention_mask']
    with torch.no_grad():
        outputs = model(**fwd_kwargs)
    return proc.post_process_instance_segmentation(
        outputs,
        threshold=float(threshold),
        mask_threshold=0.5,
        target_sizes=target_sizes,
    )[0]


def segment_multi_prompt_shared_vision(
    proc: Any,
    model: Any,
    raw_image: Any,
    prompts: Sequence[str],
    prompt_weights: Optional[Dict[str, float]] = None,
    soft_thresh: float = 0.22,
    frame_idx: int = 0,
    fallback_fn: Optional[Callable[[Any, Any, Any, str, float], Tuple[Any, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Segment multiple prompts on raw_image sharing vision features when supported by Sam3Model.

    Never swallows CUDA OOM; releases vision_embeds immediately before returning.
    """
    unique_prompts = []
    for p in prompts:
        ps = str(p or '').strip()
        if ps and ps not in unique_prompts:
            unique_prompts.append(ps)
    weights = prompt_weights or {}
    instances_by_prompt: Dict[str, List[Dict[str, Any]]] = {}
    if not unique_prompts:
        return {'instances_by_prompt': instances_by_prompt, 'shared_vision_used': False}

    shared_ok = False
    vision_embeds = None
    if len(unique_prompts) >= 1 and callable(getattr(model, 'get_vision_features', None)):
        try:
            vision_embeds, target_sizes = encode_frame_vision_features(proc, model, raw_image)
            for pr in unique_prompts:
                res = decode_prompt_with_vision_features(
                    proc, model, vision_embeds, target_sizes, pr, threshold=soft_thresh
                )
                instances_by_prompt[pr] = _extract_instances_from_sam_result(
                    res, pr, float(weights.get(pr, 1.0)), frame_idx
                )
            shared_ok = True
        except (AttributeError, TypeError, ValueError, KeyError):
            # Safe interface mismatch fallback only (NEVER swallow RuntimeError/CUDA OOM!)
            instances_by_prompt = {}
            shared_ok = False
        finally:
            if vision_embeds is not None:
                del vision_embeds

    if not shared_ok:
        if fallback_fn is None:
            from agent.tools.sub_tools import segment_mask
            fallback_fn = segment_mask
        for pr in unique_prompts:
            _, res = fallback_fn(proc, model, raw_image, pr, float(soft_thresh))
            instances_by_prompt[pr] = _extract_instances_from_sam_result(
                res, pr, float(weights.get(pr, 1.0)), frame_idx
            )

    return {'instances_by_prompt': instances_by_prompt, 'shared_vision_used': shared_ok,
            'shared_vision_fallback': not shared_ok}


def merge_frame_prompt_instances(
    instances_by_prompt: Dict[str, List[Dict[str, Any]]],
    prompts_order: Sequence[str],
    dedup_iou: float = 0.70,
) -> List[Dict[str, Any]]:
    """Non-destructive calibrated union across (c_spec, c_head): keeps higher-weighted duplicates."""
    all_inst: List[Dict[str, Any]] = []
    for pr in prompts_order:
        all_inst.extend(instances_by_prompt.get(pr, []))
    # Sort descending by effective calibrated score (c_spec beats c_head on identical masks!)
    all_inst.sort(key=lambda x: (float(x.get('eff_score', x.get('score', 0.0))), float(x.get('weight', 1.0))), reverse=True)

    kept: List[Dict[str, Any]] = []
    kept_areas: List[int] = []
    for cand in all_inst:
        cm = cand['mask']
        c_area = int(cm.sum())
        if c_area < 25:
            continue
        is_dup = False
        for km, k_area in zip((x['mask'] for x in kept), kept_areas):
            if cm.shape != km.shape:
                continue
            inter = int(np.logical_and(cm, km).sum())
            if inter == 0:
                continue
            union = c_area + k_area - inter
            if union > 0 and (inter / float(union)) >= float(dedup_iou):
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
            kept_areas.append(c_area)
    return kept
