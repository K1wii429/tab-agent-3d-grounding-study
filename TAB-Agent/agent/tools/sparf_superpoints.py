# -*- coding: utf-8 -*-
"""SPARF-3D Pillar II: Observed-Surface 3D Geometric Superpoints, Visibility-Normalized
Soft Mask Affinity, Free-Space Ray Carving & Two-Level Locus-Extent Forest.

Incorporates all physical laws & adversarial review fixes (CODEX_REVIEW_sparf_m2.md):
  1. Observed-Surface Continuity Law: builds superpoints strictly over observed RGB-D
     surface voxels (zero hallucination into unobserved under-table sensor shadows).
  2. Fast CPU construction: vectorized covariance PCA normals oriented via per-voxel
     mean camera viewing rays (eliminating far-side convex-edge normal flips) +
     scipy.sparse.csgraph.connected_components (9x faster than Python Union-Find) +
     color-discontinuity breaks + 2-3 voxel thin-leg neighbor preservation.
  3. Asymmetric wall/floor leak-blocking: is_wall superpoints remain valid SEEDS (so
     flush doors, windows, pictures, and TVs are never deleted!), while non-wall seeds
     cannot bleed into walls and non-floor seeds cannot bleed into the floor.
  4. 3-way superpoint adjacency (smooth / convex_corner / concave_crease): allows
     complete_bbox BFS to traverse 90-degree convex tabletop/chair-leg junctions while
     blocking low-affinity bleed across concave creases (like occluding desk aprons).
  5. Exact dual-intrinsics projection (depth vs color + colorToDepthExtrinsics +
     mask.shape scaling + d_obs <= 0.05 missing-depth guard + n_depth_valid >= 2).
  6. Same-prompt non-nested mutex + masked-midpoint free-space carving + geometrically
     bridge-guarded bimodal valley splitting.
  7. Matched-instance 2D Soft-Mask IoU minus mutex/floor/wall bleed extent selection.
"""
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def fuse_rgbd_cloud_with_view_rays(
    triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    max_points: int = 120000,
    stride: int = 4,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse RGB-D frames into aligned (pts, cols_u8, view_dirs) with camera viewing vectors.

    view_dirs[i] is the unit vector pointing FROM the surface point TOWARD the observing camera,
    guaranteeing exact outward normal orientation with zero far-side flips!
    """
    axis_arr = np.asarray(axis, dtype=np.float64)
    c2d = info.get('colorToDepthExtrinsics')
    if c2d is not None and len(c2d) == 16:
        T_c2d = np.asarray(c2d, dtype=np.float64).reshape(4, 4)
        try:
            T_d2c = np.linalg.inv(T_c2d) if np.isfinite(T_c2d).all() else np.eye(4)
        except np.linalg.LinAlgError:
            T_d2c = np.eye(4)
    else:
        T_d2c = np.eye(4)

    fx_c = float(info.get('fx_color', 1170.0) or 1170.0)
    fy_c = float(info.get('fy_color', 1170.0) or 1170.0)
    mx_c = float(info.get('mx_color', 647.75))
    my_c = float(info.get('my_color', 483.75))
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)

    pts_list, cols_list, vdirs_list = [], [], []
    cache = dep_cache if dep_cache is not None else {}
    st = max(1, int(stride))

    for rgb_p, dep_p, T_d2w in triples:
        T = np.asarray(T_d2w, dtype=np.float64)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            continue
        dep_m = cache.get(rgb_p)
        if dep_m is None and dep_p:
            d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
            if d_raw is not None:
                dep_m = d_raw.astype(np.float32) / 1000.0
                if dep_cache is not None and len(cache) < 256:
                    cache[rgb_p] = dep_m
        if dep_m is None or dep_m.ndim != 2:
            continue
        dh, dw = dep_m.shape[:2]
        base_dw = float(info.get('depthWidth', dw) or dw)
        base_dh = float(info.get('depthHeight', dh) or dh)
        fx_d = float(info.get('fx_depth', 577.87)) * (dw / max(base_dw, 1.0))
        fy_d = float(info.get('fy_depth', 577.87)) * (dh / max(base_dh, 1.0))
        mx_d = float(info.get('mx_depth', base_dw * 0.5)) * (dw / max(base_dw, 1.0))
        my_d = float(info.get('my_depth', base_dh * 0.5)) * (dh / max(base_dh, 1.0))

        uu, vv = np.meshgrid(np.arange(0, dw, st, dtype=np.int32), np.arange(0, dh, st, dtype=np.int32))
        uf, vf = uu.reshape(-1), vv.reshape(-1)
        zz = dep_m[vf, uf].astype(np.float64)
        ok = np.isfinite(zz) & (zz >= 0.20) & (zz <= 5.0)
        if not np.any(ok):
            continue
        z_ok = zz[ok]
        x_d = (uf[ok] - mx_d) * z_ok / max(fx_d, 1e-6)
        y_d = (vf[ok] - my_d) * z_ok / max(fy_d, 1e-6)
        pts_d = np.stack([x_d, y_d, z_ok, np.ones_like(z_ok)], axis=1)

        M = axis_arr @ T
        pts_al = (M @ pts_d.T).T[:, :3]
        cam_al = M[:3, 3]
        vdir = cam_al[None, :] - pts_al
        vn = np.linalg.norm(vdir, axis=1, keepdims=True)
        vdir = vdir / np.maximum(vn, 1e-6)

        # Sample RGB colors via color intrinsics
        rgb_img = cv2.imread(rgb_p, cv2.IMREAD_COLOR) if rgb_p else None
        if rgb_img is not None:
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
            rh, rw = rgb_img.shape[:2]
            pts_c = (T_d2c @ pts_d.T).T
            zc = np.maximum(pts_c[:, 2], 1e-4)
            uc = np.round((fx_c * (pts_c[:, 0] / zc) + mx_c) * (rw / max(cw_info, 1.0))).astype(np.int32)
            vc = np.round((fy_c * (pts_c[:, 1] / zc) + my_c) * (rh / max(ch_info, 1.0))).astype(np.int32)
            uc = np.clip(uc, 0, rw - 1)
            vc = np.clip(vc, 0, rh - 1)
            cols = rgb_img[vc, uc]
        else:
            cols = np.full((len(pts_al), 3), 160, dtype=np.uint8)

        pts_list.append(pts_al.astype(np.float32))
        cols_list.append(cols.astype(np.uint8))
        vdirs_list.append(vdir.astype(np.float32))

    if not pts_list:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.float32),
        )
    pts_all = np.vstack(pts_list)
    cols_all = np.vstack(cols_list)
    vdirs_all = np.vstack(vdirs_list)
    if len(pts_all) > int(max_points):
        sel = np.linspace(0, len(pts_all) - 1, int(max_points), dtype=np.int32)
        pts_all, cols_all, vdirs_all = pts_all[sel], cols_all[sel], vdirs_all[sel]
    return pts_all, cols_all, vdirs_all


def _voxelize_surface(
    pts: np.ndarray,
    cols: Optional[np.ndarray],
    view_dirs: Optional[np.ndarray],
    voxel_size: float,
    max_voxels: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
    """Adaptive voxel hashing preserving thin legs (increases voxel_size slightly instead of random drop)."""
    pts_f = np.asarray(pts, dtype=np.float64)
    if pts_f.ndim != 2 or pts_f.shape[1] < 3 or len(pts_f) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), None, float(voxel_size)
    pts_f = pts_f[:, :3]
    ok = np.isfinite(pts_f).all(axis=1)
    pts_f = pts_f[ok]
    if len(pts_f) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), None, float(voxel_size)

    if cols is not None and len(cols) == len(ok):
        cols_f = np.asarray(cols[ok], dtype=np.float64)[:, :3]
        if float(np.nanmax(cols_f)) > 1.05:
            cols_f = cols_f / 255.0
        cols_f = np.clip(np.nan_to_num(cols_f, nan=0.5), 0.0, 1.0)
    else:
        cols_f = np.full((len(pts_f), 3), 0.6, dtype=np.float64)

    vd_f = None
    if view_dirs is not None and len(view_dirs) == len(ok):
        vd_f = np.asarray(view_dirs[ok], dtype=np.float64)[:, :3]
        vd_f = np.nan_to_num(vd_f, nan=0.0)

    vs = float(voxel_size)
    v_pts = np.zeros((0, 3), dtype=np.float64)
    v_cols = np.zeros((0, 3), dtype=np.float64)
    v_vd = None
    for it in range(6):
        keys = np.floor(pts_f / vs).astype(np.int64)
        # Shift to non-negative for fast 64-bit packed hash
        kmin = keys.min(axis=0)
        ks = keys - kmin
        packed = (ks[:, 0] << 42) | (ks[:, 1] << 21) | ks[:, 2]
        uniq_p, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
        n_vox = len(uniq_p)
        if n_vox <= int(max_voxels) or vs >= 0.075 or it == 5:
            inv_c = 1.0 / counts[:, None].astype(np.float64)
            v_pts = np.zeros((n_vox, 3), dtype=np.float64)
            v_cols = np.zeros((n_vox, 3), dtype=np.float64)
            np.add.at(v_pts, inv, pts_f)
            np.add.at(v_cols, inv, cols_f)
            v_pts *= inv_c
            v_cols *= inv_c
            v_vd = None
            if vd_f is not None:
                v_vd = np.zeros((n_vox, 3), dtype=np.float64)
                np.add.at(v_vd, inv, vd_f)
                nrm = np.linalg.norm(v_vd, axis=1, keepdims=True)
                v_vd = np.where(nrm > 1e-6, v_vd / np.maximum(nrm, 1e-6), np.array([0.0, 0.0, 1.0]))
            return v_pts, v_cols, v_vd, vs
        vs = round(vs * 1.18, 4)

    return v_pts, v_cols, v_vd, vs


def _estimate_normals(v_pts: np.ndarray, tree: cKDTree, v_vdirs: Optional[np.ndarray], k_nn: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized local PCA surface normals oriented toward observing cameras (zero far-side flip!)."""
    n = len(v_pts)
    k = min(int(k_nn), n)
    if k < 3:
        normals = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
        nbrs = np.zeros((n, max(1, k)), dtype=np.int32)
        return normals, nbrs

    _, nbrs = tree.query(v_pts, k=k, workers=-1)
    if nbrs.ndim == 1:
        nbrs = nbrs[:, None]
    nb_pts = v_pts[nbrs]  # (N, k, 3)
    centered = nb_pts - nb_pts.mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', centered, centered) / float(k)
    _, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]  # smallest eigenvector

    if v_vdirs is not None and len(v_vdirs) == n:
        flip = np.sum(normals * v_vdirs, axis=1) < 0.0
        normals[flip] *= -1.0
    else:
        # Fallback when raw view rays not provided: upward preference for horizontal surfaces,
        # room-interior preference only for perimeter vertical surfaces
        c_mid = np.median(v_pts, axis=0)
        to_in = c_mid[None, :] - v_pts
        horiz = np.abs(normals[:, 2]) >= 0.5
        flip_h = horiz & (normals[:, 2] < 0.0)
        flip_v = (~horiz) & (np.sum(normals * to_in, axis=1) < 0.0)
        normals[flip_h | flip_v] *= -1.0

    nrm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nrm, 1e-6)
    return normals, nbrs


def build_observed_superpoints(
    pts_scene: np.ndarray,
    cols_scene: Optional[np.ndarray] = None,
    view_dirs: Optional[np.ndarray] = None,
    voxel_size: float = 0.04,
    k_nn: int = 9,
    normal_angle_deg: float = 32.0,
    color_diff_thresh: float = 0.24,
    max_span_m: float = 0.55,
    max_voxels: int = 40000,
) -> Dict[str, Any]:
    """Partition observed RGB-D surface into geometric superpoints + 3-way adjacency graph.

    Uses scipy.sparse.csgraph.connected_components for fast CPU partitioning (~0.4-0.5s/scene),
    keeps color-discontinuity breaks (doors/pictures stay distinct from walls!), preserves
    2-3 voxel thin legs via neighbor merge, and classifies superpoint edges into:
      'smooth', 'convex_corner', 'concave_crease'.
    """
    t0 = time.perf_counter()
    v_pts, v_cols, v_vd, eff_vs = _voxelize_surface(pts_scene, cols_scene, view_dirs, voxel_size, max_voxels)
    n_vox = len(v_pts)
    if n_vox < 4:
        return {
            'superpoints': [], 'sp_adj': {}, 'voxel_size': eff_vs, 'n_voxels': n_vox,
            'floor_z': 0.0, 'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    tree = cKDTree(v_pts)
    normals, nbrs = _estimate_normals(v_pts, tree, v_vd, k_nn=k_nn)

    # Architectural floor / perimeter wall detection (for ASYMMETRIC leak-blocking ONLY!)
    z_lo = float(np.percentile(v_pts[:, 2], 3.0))
    xy_lo = np.percentile(v_pts[:, :2], 2.0, axis=0)
    xy_hi = np.percentile(v_pts[:, :2], 98.0, axis=0)
    # Floor slab detection: any point lying directly on the floor plane (<= z_lo + 3.5cm) OR
    # horizontal within 6.5cm of floor (protects floor voxels under furniture legs from tilted PCA normals!)
    is_floor_vox = (v_pts[:, 2] <= z_lo + 0.035) | ((v_pts[:, 2] <= z_lo + 0.065) & (np.abs(normals[:, 2]) >= 0.80))
    near_perim = (
        (v_pts[:, 0] <= xy_lo[0] + 0.14) | (v_pts[:, 0] >= xy_hi[0] - 0.14) |
        (v_pts[:, 1] <= xy_lo[1] + 0.14) | (v_pts[:, 1] >= xy_hi[1] - 0.14)
    )
    is_wall_vox = (~is_floor_vox) & near_perim & (np.abs(normals[:, 2]) <= 0.28)

    # Build sparse smooth-edge graph over k_edge=8 nearest neighbors
    k_edge = min(8, nbrs.shape[1])
    src = np.repeat(np.arange(n_vox, dtype=np.int32), k_edge - 1)
    dst = nbrs[:, 1:k_edge].reshape(-1)
    diff = v_pts[dst] - v_pts[src]
    dist = np.linalg.norm(diff, axis=1)
    cos_n = np.sum(normals[src] * normals[dst], axis=1)  # SIGNED normal dot product!
    col_d = np.linalg.norm(v_cols[dst] - v_cols[src], axis=1)

    max_edge_d = max(0.095, eff_vs * 2.35)
    cos_thr = math.cos(math.radians(float(normal_angle_deg)))
    same_arch = (is_floor_vox[src] == is_floor_vox[dst]) & (is_wall_vox[src] == is_wall_vox[dst])
    # Symmetric concavity check: concave bend if EITHER endpoint protrudes behind the other's tangent plane
    conc_a = np.sum(diff * normals[src], axis=1) > 0.015
    conc_b = np.sum((-diff) * normals[dst], axis=1) > 0.015
    is_concave_edge = (conc_a | conc_b) & (cos_n < math.cos(math.radians(28.0)))

    keep_edge = (
        (dist <= max_edge_d) &
        same_arch &
        (cos_n >= cos_thr) &
        (col_d <= float(color_diff_thresh)) &
        (~is_concave_edge)
    )
    es, ed = src[keep_edge], dst[keep_edge]
    adj = csr_matrix(
        (np.ones(len(es) * 2, dtype=np.uint8), (np.concatenate([es, ed]), np.concatenate([ed, es]))),
        shape=(n_vox, n_vox),
    )
    n_comp, comp_labels = connected_components(adj, directed=False)

    # Split oversized components (> max_span_m) using vectorized argsort grouping + spatial grid binning
    next_id = 0
    final_labels = np.full(n_vox, -1, dtype=np.int32)
    ord_c = np.argsort(comp_labels, kind='mergesort')
    sorted_cl = comp_labels[ord_c]
    split_pts = np.flatnonzero(np.diff(sorted_cl)) + 1
    groups_c = np.split(ord_c, split_pts) if len(ord_c) > 0 else []

    for arr_i in groups_c:
        p_sub = v_pts[arr_i]
        span = p_sub.max(axis=0) - p_sub.min(axis=0)
        if float(np.max(span)) <= float(max_span_m) or len(arr_i) <= 12:
            final_labels[arr_i] = next_id
            next_id += 1
        else:
            cell = np.floor((p_sub - p_sub.min(axis=0)) / max(float(max_span_m), 0.25)).astype(np.int64)
            p_cell = (cell[:, 0] << 20) | (cell[:, 1] << 10) | cell[:, 2]
            _, inv_c = np.unique(p_cell, return_inverse=True)
            n_sub = int(inv_c.max()) + 1
            final_labels[arr_i] = next_id + inv_c.astype(np.int32)
            next_id += n_sub

    # Thin-leg preservation via vectorized grouping + single batched KDTree query!
    ord_f = np.argsort(final_labels, kind='mergesort')
    sorted_fl = final_labels[ord_f]
    fl_splits = np.flatnonzero(np.diff(sorted_fl)) + 1
    fl_groups = np.split(ord_f, fl_splits) if len(ord_f) > 0 else []
    sp_members_raw: Dict[int, List[int]] = {int(sorted_fl[0 if i == 0 else fl_splits[i - 1]]): g.tolist() for i, g in enumerate(fl_groups)}

    large_arr_list = [g for g in fl_groups if len(g) >= 4]
    if large_arr_list:
        large_arr = np.concatenate(large_arr_list)
        small_entries = []
        small_ctrs = []
        for sl, idxs in list(sp_members_raw.items()):
            if len(idxs) >= 4:
                continue
            p_frag = v_pts[idxs]
            is_thin_leg = (len(idxs) >= 3) and (not bool(np.any(is_floor_vox[idxs]))) and (float(p_frag[:, 2].max() - p_frag[:, 2].min()) >= 0.08)
            if is_thin_leg:
                continue
            small_entries.append((sl, idxs))
            small_ctrs.append(p_frag.mean(axis=0))
        if small_entries:
            large_tree = cKDTree(v_pts[large_arr])
            d_nns, idx_nns = large_tree.query(np.asarray(small_ctrs, dtype=np.float64), k=1, workers=-1)
            for (sl, idxs), d_nn, idx_nn in zip(small_entries, d_nns, idx_nns):
                if float(d_nn) <= 0.12:
                    tgt_vox = int(large_arr[int(idx_nn)])
                    col_gap = float(np.linalg.norm(v_cols[idxs].mean(axis=0) - v_cols[tgt_vox]))
                    # Preserve color-distinct tiny objects (soap dispenser, pillow, towel) as own superpoints!
                    if is_floor_vox[idxs[0]] == is_floor_vox[tgt_vox] and (col_gap <= 0.18 or len(idxs) < 2):
                        tgt_sl = int(final_labels[tgt_vox])
                        for vi in idxs:
                            final_labels[vi] = tgt_sl
                        sp_members_raw[tgt_sl].extend(idxs)
                        del sp_members_raw[sl]
                    elif len(idxs) < 2:
                        del sp_members_raw[sl]
                elif len(idxs) < 2:
                    del sp_members_raw[sl]

    # Compact surviving superpoints into sequential sp_id = 0..J-1
    old_to_new: Dict[int, int] = {}
    superpoints: List[Dict[str, Any]] = []
    vox_to_sp = np.full(n_vox, -1, dtype=np.int32)

    for old_sl, idxs in sp_members_raw.items():
        if len(idxs) < 2:
            continue
        sp_id = len(superpoints)
        old_to_new[old_sl] = sp_id
        arr_i = np.asarray(idxs, dtype=np.int32)
        vox_to_sp[arr_i] = sp_id
        sp_p = v_pts[arr_i]
        sp_c = v_cols[arr_i]
        sp_n = normals[arr_i].mean(axis=0)
        sn = float(np.linalg.norm(sp_n))
        sp_n = sp_n / sn if sn > 1e-6 else np.array([0.0, 0.0, 1.0])
        lo, hi = sp_p.min(axis=0), sp_p.max(axis=0)
        bbox = np.concatenate([0.5 * (lo + hi), np.maximum(hi - lo, eff_vs)])
        # Up to 8 well-spread representative points for fast multi-view projection
        if len(sp_p) <= 8:
            rep = sp_p.copy()
        else:
            r_idx = np.linspace(0, len(sp_p) - 1, 8, dtype=np.int32)
            rep = sp_p[r_idx].copy()
        is_flat_on_floor = (float(hi[2]) <= z_lo + 0.055) and (float(hi[2] - lo[2]) <= 0.05)
        superpoints.append({
            'sp_id': sp_id,
            'pts': sp_p.astype(np.float32),
            'rep_pts': rep.astype(np.float64),
            'mean_col': sp_c.mean(axis=0).astype(np.float32),
            'center': sp_p.mean(axis=0).astype(np.float64),
            'bbox': bbox.astype(np.float64),
            'normal': sp_n.astype(np.float64),
            'is_floor': bool((np.mean(is_floor_vox[arr_i]) >= 0.60) or is_flat_on_floor),
            'is_wall': bool(np.mean(is_wall_vox[arr_i]) >= 0.60),
            'n_voxels': int(len(arr_i)),
        })

    # Build 3-way superpoint adjacency graph: 'smooth' | 'convex_corner' | 'concave_crease'
    sp_adj: Dict[int, Dict[int, str]] = {sp['sp_id']: {} for sp in superpoints}
    cross_mask = (dist <= max(0.11, eff_vs * 2.6)) & (vox_to_sp[src] >= 0) & (vox_to_sp[dst] >= 0) & (vox_to_sp[src] != vox_to_sp[dst])
    if np.any(cross_mask):
        cs = vox_to_sp[src[cross_mask]]
        cd = vox_to_sp[dst[cross_mask]]
        a_sp = np.minimum(cs, cd).astype(np.int64)
        b_sp = np.maximum(cs, cd).astype(np.int64)
        packed_p = np.unique((a_sp << 24) | b_sp)
        for pk in packed_p:
            u_i, v_i = int(pk >> 24), int(pk & 0xFFFFFF)
            su, sv = superpoints[u_i], superpoints[v_i]
            n_u, n_v = su['normal'], sv['normal']
            d_uv = sv['center'] - su['center']
            d_len = float(np.linalg.norm(d_uv))
            d_dir = d_uv / max(d_len, 1e-6)
            dot_n = float(np.dot(n_u, n_v))
            # Symmetric convexity/concavity classification using camera-oriented outward normals:
            # Convex corner (e.g. tabletop meeting table leg): outward normals diverge away from d_uv
            #   => (d_dir · n_u) < 0 AND (-d_dir · n_v) < 0
            # Concave crease (e.g. seat meeting wall/backrest/desk apron): outward normals point toward each other
            #   => (d_dir · n_u) > +0.12 OR (-d_dir · n_v) > +0.12
            if dot_n >= math.cos(math.radians(32.0)):
                etype = 'smooth'
            elif (float(np.dot(d_dir, n_u)) > 0.14 or float(np.dot(-d_dir, n_v)) > 0.14):
                etype = 'concave_crease'
            else:
                etype = 'convex_corner'
            sp_adj[u_i][v_i] = etype
            sp_adj[v_i][u_i] = etype

    return {
        'superpoints': superpoints,
        'sp_adj': sp_adj,
        'voxel_size': eff_vs,
        'n_voxels': n_vox,
        'floor_z': z_lo,
        'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _dual_project_points(
    pts_al: np.ndarray,
    T_d2w: np.ndarray,
    axis_inv: np.ndarray,
    info: Dict[str, Any],
    depth_m: Optional[np.ndarray],
) -> Dict[str, np.ndarray]:
    """Exact dual-intrinsics projection: depth lookup in depth coords, mask lookup in color coords."""
    n = len(pts_al)
    T = np.asarray(T_d2w, dtype=np.float64)
    if n == 0 or T.shape != (4, 4) or not np.isfinite(T).all():
        empty_b = np.zeros(n, dtype=bool)
        empty_f = np.zeros(n, dtype=np.float64)
        return {'in_depth_fov': empty_b, 'depth_valid': empty_b, 'visible': empty_b, 'free_viol': empty_b, 'u_c': empty_f, 'v_c': empty_f, 'z_c': empty_f, 'in_color_fov': empty_b}

    try:
        T_w2d = np.linalg.inv(T)
    except np.linalg.LinAlgError:
        empty_b = np.zeros(n, dtype=bool)
        empty_f = np.zeros(n, dtype=np.float64)
        return {'in_depth_fov': empty_b, 'depth_valid': empty_b, 'visible': empty_b, 'free_viol': empty_b, 'u_c': empty_f, 'v_c': empty_f, 'z_c': empty_f, 'in_color_fov': empty_b}

    c2d = info.get('colorToDepthExtrinsics')
    if c2d is not None and len(c2d) == 16:
        T_c2d = np.asarray(c2d, dtype=np.float64).reshape(4, 4)
        try:
            T_d2c = np.linalg.inv(T_c2d) if np.isfinite(T_c2d).all() else np.eye(4)
        except np.linalg.LinAlgError:
            T_d2c = np.eye(4)
    else:
        T_d2c = np.eye(4)

    pts_h = np.concatenate([pts_al, np.ones((n, 1), dtype=np.float64)], axis=1)
    p_d = (T_w2d @ axis_inv @ pts_h.T).T
    z_d = p_d[:, 2]

    # 1. Depth camera projection & occlusion / free-space test
    in_depth_fov = np.zeros(n, dtype=bool)
    depth_valid = np.zeros(n, dtype=bool)
    visible = np.zeros(n, dtype=bool)
    free_viol = np.zeros(n, dtype=bool)

    if depth_m is not None and depth_m.ndim == 2 and depth_m.size > 0:
        dh, dw = depth_m.shape[:2]
        base_dw = float(info.get('depthWidth', dw) or dw)
        base_dh = float(info.get('depthHeight', dh) or dh)
        fx_d = float(info.get('fx_depth', 577.87)) * (dw / max(base_dw, 1.0))
        fy_d = float(info.get('fy_depth', 577.87)) * (dh / max(base_dh, 1.0))
        mx_d = float(info.get('mx_depth', base_dw * 0.5)) * (dw / max(base_dw, 1.0))
        my_d = float(info.get('my_depth', base_dh * 0.5)) * (dh / max(base_dh, 1.0))

        pos_d = z_d > 0.10
        ud = np.where(pos_d, np.round(fx_d * (p_d[:, 0] / np.where(pos_d, z_d, 1.0)) + mx_d), -1).astype(np.int32)
        vd = np.where(pos_d, np.round(fy_d * (p_d[:, 1] / np.where(pos_d, z_d, 1.0)) + my_d), -1).astype(np.int32)
        in_depth_fov = pos_d & (ud >= 0) & (ud < dw) & (vd >= 0) & (vd < dh)
        if np.any(in_depth_fov):
            d_obs = np.zeros(n, dtype=np.float64)
            d_obs[in_depth_fov] = depth_m[vd[in_depth_fov], ud[in_depth_fov]].astype(np.float64)
            # ScanNet encodes missing depth as 0.0 -> strictly exclude d_obs <= 0.05!
            depth_valid = in_depth_fov & np.isfinite(d_obs) & (d_obs > 0.05)
            # Visible if depth agrees within tolerance (not occluded by closer surface, not in empty air)
            visible = depth_valid & (np.abs(z_d - d_obs) <= 0.09)
            # Free-space violation: depth ray passed right through this 3D point to a farther surface!
            free_viol = depth_valid & (d_obs > z_d + 0.10)
    else:
        visible = z_d > 0.10

    # 2. Color camera projection (in canonical colorWidth x colorHeight coords; caller scales to mask.shape)
    p_c = (T_d2c @ p_d.T).T
    z_c = p_c[:, 2]
    cw = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch = float(info.get('colorHeight', 968.0) or 968.0)
    fx_c = float(info.get('fx_color', 1170.0) or 1170.0)
    fy_c = float(info.get('fy_color', 1170.0) or 1170.0)
    mx_c = float(info.get('mx_color', cw * 0.5))
    my_c = float(info.get('my_color', ch * 0.5))

    pos_c = z_c > 0.10
    u_c = np.where(pos_c, fx_c * (p_c[:, 0] / np.where(pos_c, z_c, 1.0)) + mx_c, -1.0)
    v_c = np.where(pos_c, fy_c * (p_c[:, 1] / np.where(pos_c, z_c, 1.0)) + my_c, -1.0)
    in_color_fov = pos_c & (u_c >= 0.0) & (u_c < cw) & (v_c >= 0.0) & (v_c < ch)

    return {
        'in_depth_fov': in_depth_fov,
        'depth_valid': depth_valid,
        'visible': visible & in_color_fov,
        'free_viol': free_viol,
        'u_c': u_c,
        'v_c': v_c,
        'z_c': z_c,
        'in_color_fov': in_color_fov,
    }


def lift_masks_to_superpoints(
    sp_graph: Dict[str, Any],
    frame_obs: Sequence[Dict[str, Any]],
    info: Dict[str, Any],
    axis: np.ndarray,
    free_space_max_ratio: float = 0.40,
    inst_assign_min_score: float = 0.35,
) -> Dict[str, Any]:
    """Lift multi-view soft 2D masks onto observed 3D superpoints with visibility normalization & ray carving.

    Per-frame superpoint aggregation avoids overweighting 8-pt superpoints vs 3-voxel thin legs.
    """
    sps = sp_graph.get('superpoints') or []
    n_sp = len(sps)
    if n_sp == 0:
        return {
            'affinity': np.zeros(0), 'free_ratio': np.zeros(0), 'is_flyer': np.zeros(0, dtype=bool),
            'n_vis_frames': np.zeros(0, dtype=np.int32), 'frame_inst_map': [], 'mutex_inst_pairs': set(),
        }

    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)

    # Concatenate all superpoint representative points for single vectorized projection per frame!
    rep_pts_list = [sp['rep_pts'] for sp in sps]
    rep_counts = np.array([len(r) for r in rep_pts_list], dtype=np.int32)
    rep_offsets = np.zeros(n_sp + 1, dtype=np.int32)
    rep_offsets[1:] = np.cumsum(rep_counts)
    all_rep = np.vstack(rep_pts_list)

    vis_weight_sum = np.zeros(n_sp, dtype=np.float64)
    active_vis_weight_sum = np.zeros(n_sp, dtype=np.float64)
    aff_num = np.zeros(n_sp, dtype=np.float64)
    n_pos_frames = np.zeros(n_sp, dtype=np.int32)
    pos_score_sum = np.zeros(n_sp, dtype=np.float64)
    n_depth_valid_frames = np.zeros(n_sp, dtype=np.int32)
    n_free_viol_frames = np.zeros(n_sp, dtype=np.int32)
    n_vis_frames = np.zeros(n_sp, dtype=np.int32)
    frame_inst_map: List[Dict[int, Tuple[str, str, float]]] = [{} for _ in range(n_sp)]
    frame_inst_sets: List[Dict[int, set]] = [{} for _ in range(n_sp)]
    mutex_inst_pairs = set()

    for f_pos, obs in enumerate(frame_obs):
        f_idx = int(obs.get('frame_idx', f_pos))
        T_d2w = obs['T_d2w']
        depth_m = obs.get('depth_m')
        instances = obs.get('instances') or []
        frame_has_det = len(instances) > 0

        # Precompute same-frame same-prompt NON-NESTED mutex pairs (Blocking Flaw B3 fix!)
        strong_inst = [
            it for it in instances
            if float(it.get('eff_score', it.get('score', 0.0))) >= float(inst_assign_min_score)
        ]
        for a_i in range(len(strong_inst)):
            ma = strong_inst[a_i]['mask']
            area_a = int(ma.sum())
            if area_a == 0:
                continue
            for b_i in range(a_i + 1, len(strong_inst)):
                # Mutex ONLY within the SAME prompt string! (bookshelf + shelf never mutex!)
                if strong_inst[a_i].get('prompt') != strong_inst[b_i].get('prompt'):
                    continue
                mb = strong_inst[b_i]['mask']
                if ma.shape != mb.shape:
                    continue
                area_b = int(mb.sum())
                if area_b == 0:
                    continue
                inter = int(np.logical_and(ma, mb).sum())
                contain = inter / float(min(area_a, area_b))
                if contain < 0.30:
                    ua, ub = str(strong_inst[a_i]['inst_uid']), str(strong_inst[b_i]['inst_uid'])
                    mutex_inst_pairs.add((min(ua, ub), max(ua, ub)))

        proj = _dual_project_points(all_rep, T_d2w, axis_inv, info, depth_m)
        vis_all = proj['visible']
        dval_all = proj['depth_valid']
        fviol_all = proj['free_viol']
        u_c = proj['u_c']
        v_c = proj['v_c']

        # Pre-evaluate per-instance hits at all visible representative points (handling arbitrary mask.shape!)
        inst_hits_list = []
        for it in instances:
            m = it['mask']
            mh, mw = m.shape[:2]
            um = np.clip(np.round(u_c * (mw / max(cw_info, 1.0))).astype(np.int32), 0, mw - 1)
            vm = np.clip(np.round(v_c * (mh / max(ch_info, 1.0))).astype(np.int32), 0, mh - 1)
            hits = vis_all & m[vm, um]
            eff = float(it.get('eff_score', it.get('score', 0.5) * it.get('weight', 1.0)))
            inst_hits_list.append((hits, eff, str(it['inst_uid']), str(it.get('prompt', ''))))

        # Per-superpoint aggregation (equal weight per frame regardless of 3-pt leg vs 8-pt patch!)
        for j in range(n_sp):
            s0, s1 = int(rep_offsets[j]), int(rep_offsets[j + 1])
            rj = float(s1 - s0)
            dv_cnt = int(np.sum(dval_all[s0:s1]))
            if dv_cnt > 0:
                n_depth_valid_frames[j] += 1
                if int(np.sum(fviol_all[s0:s1])) / float(dv_cnt) >= 0.50:
                    n_free_viol_frames[j] += 1

            vis_sub = vis_all[s0:s1]
            v_cnt = int(np.sum(vis_sub))
            if v_cnt == 0:
                continue
            v_frac = v_cnt / rj
            n_vis_frames[j] += 1
            vis_weight_sum[j] += v_frac
            if frame_has_det:
                active_vis_weight_sum[j] += v_frac

            best_pt_score = np.zeros(s1 - s0, dtype=np.float64)
            best_inst_uid = None
            best_inst_prompt = ''
            best_inst_key = (-1.0, -1.0)
            hit_uids = set()

            for hits, eff, uid, pr in inst_hits_list:
                h_sub = hits[s0:s1]
                h_cnt = int(np.sum(h_sub))
                if h_cnt == 0:
                    continue
                best_pt_score = np.maximum(best_pt_score, np.where(h_sub, eff, 0.0))
                cov = h_cnt / float(v_cnt)
                if cov >= 0.35 and eff >= float(inst_assign_min_score):
                    hit_uids.add(uid)
                    key = (eff, cov)
                    if key > best_inst_key:
                        best_inst_key = key
                        best_inst_uid = uid
                        best_inst_prompt = pr

            mean_soft_vis = float(np.sum(best_pt_score[vis_sub]) / float(v_cnt))
            aff_num[j] += v_frac * mean_soft_vis
            if mean_soft_vis >= 0.22:
                n_pos_frames[j] += 1
                pos_score_sum[j] += mean_soft_vis
            if best_inst_uid is not None:
                frame_inst_map[j][f_idx] = (best_inst_uid, best_inst_prompt, best_inst_key[0])
                frame_inst_sets[j][f_idx] = hit_uids

    aff_global = aff_num / np.maximum(vis_weight_sum, 1e-6)
    aff_active = aff_num / np.maximum(active_vis_weight_sum, 1e-6)
    pos_mean = pos_score_sum / np.maximum(n_pos_frames, 1).astype(np.float64)

    # Active-frame calibrated affinity:
    # Far-away zero-detection frames never erase small objects (soap dispenser, towel, pillow, sink),
    # while foreground occluders visible in detection-active frames stay at aff_active=0.0!
    affinity = aff_global.copy()
    multi_pos = n_pos_frames >= 2
    affinity = np.where(multi_pos, np.maximum(affinity, 0.90 * aff_active), affinity)
    strong_multi = (n_pos_frames >= 3) & (pos_mean >= 0.58) & (aff_active >= 0.25)
    affinity = np.where(strong_multi, np.maximum(affinity, np.minimum(0.55, 0.72 * pos_mean)), affinity)
    single_clear = (n_pos_frames == 1) & (pos_mean >= 0.62) & (active_vis_weight_sum <= 1.8)
    affinity = np.where(single_clear, np.maximum(affinity, 0.85 * aff_active), affinity)

    free_ratio = n_free_viol_frames / np.maximum(n_depth_valid_frames, 1).astype(np.float64)
    # Require >= 2 depth-valid frames before classifying any superpoint as a free-space flyer!
    is_flyer = (n_depth_valid_frames >= 2) & (free_ratio > float(free_space_max_ratio))

    return {
        'affinity': affinity,
        'aff_global': aff_global,
        'aff_active': aff_active,
        'n_pos_frames': n_pos_frames,
        'free_ratio': free_ratio,
        'is_flyer': is_flyer,
        'n_vis_frames': n_vis_frames,
        'n_depth_valid_frames': n_depth_valid_frames,
        'frame_inst_map': frame_inst_map,
        'frame_inst_sets': frame_inst_sets,
        'mutex_inst_pairs': mutex_inst_pairs,
    }


def _aabb_surface_gap(b1: np.ndarray, b2: np.ndarray) -> float:
    mn1, mx1 = b1[:3] - 0.5 * b1[3:], b1[:3] + 0.5 * b1[3:]
    mn2, mx2 = b2[:3] - 0.5 * b2[3:], b2[:3] + 0.5 * b2[3:]
    gap = np.maximum(0.0, np.maximum(mn1 - mx2, mn2 - mx1))
    return float(np.linalg.norm(gap))


def _fit_robust_bbox(pts: np.ndarray, q_lo: float = 1.0, q_hi: float = 99.0) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) == 0:
        return np.array([0.0, 0.0, 0.0, 0.05, 0.05, 0.05], dtype=np.float64)
    if len(arr) >= 20:
        lo = np.percentile(arr, q_lo, axis=0)
        hi = np.percentile(arr, q_hi, axis=0)
    else:
        lo, hi = arr.min(axis=0), arr.max(axis=0)
    return np.concatenate([0.5 * (lo + hi), np.maximum(hi - lo, 0.04)])


def _iou_3d(b1: Sequence[float], b2: Sequence[float]) -> float:
    g, p = np.asarray(b1, dtype=np.float64), np.asarray(b2, dtype=np.float64)
    inter = np.maximum(0.0, np.minimum(g[:3] + 0.5 * g[3:], p[:3] + 0.5 * p[3:]) - np.maximum(g[:3] - 0.5 * g[3:], p[:3] - 0.5 * p[3:]))
    vi = float(inter.prod())
    if vi <= 0.0:
        return 0.0
    den = float(g[3:].prod() + p[3:].prod() - vi)
    return vi / den if den > 0.0 else 0.0


def _midpoint_free_space_separated(
    sp_a: Dict[str, Any],
    sp_b: Dict[str, Any],
    frame_obs: Sequence[Dict[str, Any]],
    info: Dict[str, Any],
    axis_inv: np.ndarray,
) -> bool:
    """True if midpoint between nearby superpoints is penetrated by depth ray OUTSIDE all positive masks."""
    mid = 0.5 * (sp_a['center'] + sp_b['center']).reshape(1, 3)
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)
    hits = 0
    for obs in frame_obs:
        depth_m = obs.get('depth_m')
        if depth_m is None:
            continue
        proj = _dual_project_points(mid, obs['T_d2w'], axis_inv, info, depth_m)
        if not bool(proj['free_viol'][0]) or not bool(proj['in_color_fov'][0]):
            continue
        # Only count as separation if midpoint is OUTSIDE every positive mask in this frame!
        in_any_mask = False
        uc, vc = float(proj['u_c'][0]), float(proj['v_c'][0])
        for it in (obs.get('instances') or []):
            m = it['mask']
            mh, mw = m.shape[:2]
            um = max(0, min(mw - 1, int(round(uc * (mw / max(cw_info, 1.0))))))
            vm = max(0, min(mh - 1, int(round(vc * (mh / max(ch_info, 1.0))))))
            if bool(m[vm, um]):
                in_any_mask = True
                break
        if not in_any_mask:
            hits += 1
            if hits >= 2:
                return True
    return False


def _has_continuous_sp_bridge(sp_ids: Sequence[int], sp_graph: Dict[str, Any], ax: int, cut_val: float) -> bool:
    """Check if sp_adj connects left side of cut_val directly to right side (protects office desks!)."""
    sps = sp_graph['superpoints']
    sp_adj = sp_graph['sp_adj']
    id_set = set(int(x) for x in sp_ids)
    left_set = {i for i in id_set if float(sps[i]['center'][ax]) <= cut_val}
    right_set = id_set - left_set
    if not left_set or not right_set:
        return True
    # Any smooth or convex edge directly bridging left_set <-> right_set indicates a continuous tabletop/mattress!
    for u in left_set:
        for v, etype in sp_adj.get(u, {}).items():
            if v in right_set and etype in ('smooth', 'convex_corner'):
                return True
    return False


def select_extent_by_2d_tightness(
    atomic_bbox: np.ndarray,
    complete_bbox: np.ndarray,
    locus_frame_uids: Dict[int, set],
    frame_obs: Sequence[Dict[str, Any]],
    info: Dict[str, Any],
    axis: np.ndarray,
    sp_graph: Optional[Dict[str, Any]] = None,
    ext_min_gain: float = 0.035,
) -> Tuple[str, Dict[str, float]]:
    """Select between atomic_bbox and complete_bbox via matched-instance 2D Soft-Mask IoU minus rival bleed.

    Prioritizes frames observing the extension region (complete \\ atomic) so recovered legs are scored fairly!
    """
    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)

    def _box_corners(b):
        c, h = b[:3], 0.5 * np.maximum(b[3:], 0.04)
        signs = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1],  [1, -1, 1],  [1, 1, 1],  [-1, 1, 1],
        ], dtype=np.float64)
        return c[None, :] + signs * h[None, :]

    c_at = _box_corners(atomic_bbox)
    c_cp = _box_corners(complete_bbox)

    frame_scores = []
    for f_pos, obs in enumerate(frame_obs):
        f_idx = int(obs.get('frame_idx', f_pos))
        uids = locus_frame_uids.get(f_idx, set())
        instances = obs.get('instances') or []
        if not instances:
            continue
        p_cp = _dual_project_points(c_cp, obs['T_d2w'], axis_inv, info, None)
        p_at = _dual_project_points(c_at, obs['T_d2w'], axis_inv, info, None)
        if int(np.sum(p_cp['in_color_fov'])) < 4 or int(np.sum(p_at['in_color_fov'])) < 4:
            continue

        # Matched instances overlapping this locus + rival mutex instances
        matched = [it for it in instances if str(it['inst_uid']) in uids]
        if not matched:
            continue
        mh, mw = matched[0]['mask'].shape[:2]
        sx, sy = mw / max(cw_info, 1.0), mh / max(ch_info, 1.0)

        def _proj_rect(pr):
            ok = pr['z_c'] > 0.10
            if int(np.sum(ok)) < 2:
                return None
            us = np.clip(pr['u_c'][ok] * sx, 0, mw - 1)
            vs = np.clip(pr['v_c'][ok] * sy, 0, mh - 1)
            x0, x1 = int(np.floor(us.min())), int(np.ceil(us.max()))
            y0, y1 = int(np.floor(vs.min())), int(np.ceil(vs.max()))
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                return None
            return (x0, y0, x1, y1)

        r_at = _proj_rect(p_at)
        r_cp = _proj_rect(p_cp)
        if r_at is None or r_cp is None:
            continue

        # Build union soft mask of matched locus instances AND union mask of rival (non-matched) instances
        soft_pos = np.zeros((mh, mw), dtype=np.float32)
        for it in matched:
            eff = float(it.get('eff_score', it.get('score', 0.5)))
            soft_pos = np.maximum(soft_pos, it['mask'].astype(np.float32) * eff)
        rival_mask = np.zeros((mh, mw), dtype=bool)
        for it in instances:
            if str(it['inst_uid']) not in uids:
                rival_mask |= it['mask']
        rival_mask &= (soft_pos < 0.15)

        tot_pos = float(soft_pos.sum())
        if tot_pos < 10.0:
            continue

        def _score_rect(rect):
            x0, y0, x1, y1 = rect
            area = float((x1 - x0) * (y1 - y0))
            in_pos = float(soft_pos[y0:y1, x0:x1].sum())
            # Matched-instance soft-mask recall vs light hollow-box compactness (0.12 protects legged chairs/tables)
            soft_iou = in_pos / max(tot_pos + 0.12 * max(0.0, area - in_pos), 1e-6)
            rival_bleed = float(rival_mask[y0:y1, x0:x1].sum()) / max(area, 1.0)
            return soft_iou - 0.90 * rival_bleed

        s_at = _score_rect(r_at)
        s_cp = _score_rect(r_cp)
        # Weight frames where the extension region actually contains positive mask pixels higher!
        at_in = float(soft_pos[r_at[1]:r_at[3], r_at[0]:r_at[2]].sum())
        cp_in = float(soft_pos[r_cp[1]:r_cp[3], r_cp[0]:r_cp[2]].sum())
        ext_gain = max(0.0, (cp_in - at_in) / max(tot_pos, 1.0))
        frame_scores.append((1.0 + 2.0 * ext_gain, s_at, s_cp, ext_gain))

    if not frame_scores:
        return 'atomic', {'atomic_score': 0.0, 'complete_score': 0.0, 'ext_gain': 0.0, 'frames_used': 0}

    frame_scores.sort(key=lambda x: x[0], reverse=True)
    top3 = frame_scores[:3]
    w_sum = sum(x[0] for x in top3)
    mean_at = sum(x[0] * x[1] for x in top3) / max(w_sum, 1e-6)
    mean_cp = sum(x[0] * x[2] for x in top3) / max(w_sum, 1e-6)
    max_ext_gain = max(x[3] for x in top3)
    # Require genuine mask-recall gain (>= 3.5%) AND positive soft-IoU gain (+0.002) to unlock leg/frame completions cleanly
    chosen = 'complete' if (max_ext_gain >= ext_min_gain and mean_cp > mean_at + 0.002) else 'atomic'
    return chosen, {
        'atomic_score': round(float(mean_at), 4),
        'complete_score': round(float(mean_cp), 4),
        'max_ext_gain': round(float(max_ext_gain), 4),
        'frames_used': len(top3),
    }


def build_locus_extent_forest(
    sp_graph: Dict[str, Any],
    sp_stats: Dict[str, Any],
    frame_obs: Sequence[Dict[str, Any]],
    info: Dict[str, Any],
    axis: np.ndarray,
    target_cls: str = 'object',
    seed_thresh: float = 0.42,
    support_thresh: float = 0.20,
    tau_fine: float = 0.55,
    max_merge_gap: float = 0.14,
) -> List[Dict[str, Any]]:
    """Build Two-Level Physical Locus-Extent Forest obeying all Pillar II physical invariants."""
    sps = sp_graph.get('superpoints') or []
    sp_adj = sp_graph.get('sp_adj') or {}
    if not sps:
        return []

    aff = sp_stats['affinity']
    is_flyer = sp_stats['is_flyer']
    f_map = sp_stats['frame_inst_map']
    f_sets = sp_stats.get('frame_inst_sets') or [
        {fid: {v[0]} for fid, v in fm.items()} for fm in f_map
    ]
    mutex_pairs = sp_stats['mutex_inst_pairs']
    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)

    # B1 FIX: NEVER exclude is_wall superpoints from being seeds! Only exclude flyers and pure floor
    # (unless target itself is rug/mat/floor).
    allow_floor_seed = any(w in str(target_cls).lower() for w in ('rug', 'mat', 'carpet', 'floor'))
    seed_ids = [
        sp['sp_id'] for sp in sps
        if (not bool(is_flyer[sp['sp_id']]))
        and (allow_floor_seed or not sp['is_floor'])
        and float(aff[sp['sp_id']]) >= float(seed_thresh)
    ]
    if not seed_ids:
        return []

    # Pairwise affinity & mutex among seed superpoints (masked average linkage so tall objects >0.9m merge cleanly!)
    m = len(seed_ids)
    sim = np.zeros((m, m), dtype=np.float64)
    has_edge = np.zeros((m, m), dtype=bool)
    mutex = np.zeros((m, m), dtype=bool)
    for i in range(m):
        si = seed_ids[i]
        fi_s = f_sets[si]
        for j in range(i + 1, m):
            sj = seed_ids[j]
            fj_s = f_sets[sj]
            gap = _aabb_surface_gap(sps[si]['bbox'], sps[sj]['bbox'])
            if gap > 0.45:
                continue
            shared_frames = set(fi_s.keys()) & set(fj_s.keys())
            same_cnt = 0
            mut_cnt = 0
            for f_id in shared_frames:
                ua_set, ub_set = fi_s[f_id], fj_s[f_id]
                if ua_set & ub_set:
                    same_cnt += 1
                else:
                    is_m = any(
                        (min(ua, ub), max(ua, ub)) in mutex_pairs
                        for ua in ua_set for ub in ub_set
                    )
                    if is_m:
                        mut_cnt += 1
            if mut_cnt > 0 and mut_cnt >= same_cnt:
                mutex[i, j] = mutex[j, i] = True
                continue
            covis_sim = (same_cnt / float(len(shared_frames))) if shared_frames else 0.0
            # B4 FIX: Midpoint free-space separation ONLY for nearby low-cooccurrence pairs outside masks!
            if gap <= 0.25 and covis_sim < 0.50:
                if _midpoint_free_space_separated(sps[si], sps[sj], frame_obs, info, axis_inv):
                    mutex[i, j] = mutex[j, i] = True
                    continue
            # Geometric adjacency boost for smooth/convex neighbors whenever NO mutex evidence exists
            # (fixes cross-prompt inst_uid shattering when c_spec and c_head both fire on the same object!)
            edge_t = sp_adj.get(si, {}).get(sj)
            geo_sim = 0.65 if edge_t == 'smooth' else (0.58 if edge_t == 'convex_corner' else 0.0)
            if sps[si]['is_wall'] != sps[sj]['is_wall'] and covis_sim < 0.60:
                geo_sim = 0.0
            s_val = max(covis_sim, geo_sim if mut_cnt == 0 else 0.0)
            if s_val > 0.0:
                sim[i, j] = sim[j, i] = s_val
                has_edge[i, j] = has_edge[j, i] = True

    # Mutex-constrained masked average-linkage agglomerative clustering on seed superpoints
    clusters_local: List[List[int]] = [[i] for i in range(m)]
    while len(clusters_local) > 1:
        best_pair = None
        best_s = -1.0
        nc = len(clusters_local)
        for a in range(nc):
            ca = clusters_local[a]
            for b in range(a + 1, nc):
                cb = clusters_local[b]
                if np.any(mutex[np.ix_(ca, cb)]):
                    continue
                edge_sub = has_edge[np.ix_(ca, cb)]
                if not np.any(edge_sub):
                    continue
                s_ab = float(sim[np.ix_(ca, cb)][edge_sub].mean())
                if s_ab > best_s:
                    best_s = s_ab
                    best_pair = (a, b)
        if best_pair is None or best_s < float(tau_fine):
            break
        a, b = best_pair
        clusters_local[a] = clusters_local[a] + clusters_local[b]
        clusters_local.pop(b)

    # Convert to superpoint ID groups + geometrically bridge-guarded bimodal valley split (B4 FIX!)
    seed_groups: List[List[int]] = []
    for grp in clusters_local:
        sp_ids = [seed_ids[i] for i in grp]
        pts_g = np.vstack([sps[i]['pts'] for i in sp_ids])
        box_g = _fit_robust_bbox(pts_g)
        did_split = False
        if max(box_g[3], box_g[4]) > 1.05 and len(sp_ids) >= 4 and len(pts_g) >= 60:
            ax = 0 if box_g[3] >= box_g[4] else 1
            hist, edges = np.histogram(pts_g[:, ax], bins=9)
            lp, rp = int(hist[:3].max()), int(hist[6:].max())
            mid_i = 3 + int(np.argmin(hist[3:6]))
            if lp >= 10 and rp >= 10 and int(hist[mid_i]) <= 0.35 * min(lp, rp):
                cut_val = 0.5 * (float(edges[mid_i]) + float(edges[mid_i + 1]))
                # ONLY split if there is NO continuous smooth/convex sp_adj bridge (protects desks/beds/sofas!)
                if not _has_continuous_sp_bridge(sp_ids, sp_graph, ax, cut_val):
                    g_l = [i for i in sp_ids if float(sps[i]['center'][ax]) <= cut_val]
                    g_r = [i for i in sp_ids if float(sps[i]['center'][ax]) > cut_val]
                    if g_l and g_r:
                        seed_groups.extend([g_l, g_r])
                        did_split = True
        if not did_split:
            seed_groups.append(sp_ids)

    # Build Voronoi ownership KDTree across all locus seed centroids so expansion never steals rival chairs!
    all_seed_pts = np.vstack([sps[i]['pts'] for grp in seed_groups for i in grp])
    all_seed_owner = np.concatenate([
        np.full(sum(len(sps[i]['pts']) for i in grp), l_idx, dtype=np.int32)
        for l_idx, grp in enumerate(seed_groups)
    ])
    voronoi_tree = cKDTree(all_seed_pts)

    # For each physical locus, compute atomic_bbox + complete_bbox (2-hop convex/smooth BFS) + 2D tightness pick!
    loci: List[Dict[str, Any]] = []
    for l_idx, core_sp_ids in enumerate(seed_groups):
        core_set = set(core_sp_ids)
        is_wall_locus = all(sps[i]['is_wall'] for i in core_sp_ids)
        core_mean_col = np.mean([sps[i]['mean_col'] for i in core_sp_ids], axis=0)

        # Collect frame -> matched inst_uids & mutex uids for this locus (using full multi-prompt sets!)
        locus_frame_uids: Dict[int, set] = {}
        for sid in core_sp_ids:
            for f_id, uids_s in f_sets[sid].items():
                locus_frame_uids.setdefault(f_id, set()).update(uids_s)

        def _is_mutex_with_locus(cand_sp_id: int) -> bool:
            for f_id, uids_s in f_sets[cand_sp_id].items():
                l_uids = locus_frame_uids.get(f_id)
                if not l_uids or (uids_s & l_uids):
                    continue
                for uid in uids_s:
                    for l_uid in l_uids:
                        if (min(uid, l_uid), max(uid, l_uid)) in mutex_pairs:
                            return True
            return False

        # 2-hop Voronoi-guarded BFS over 'smooth' AND 'convex_corner' edges (B2 FIX: reaches 90° chair/table legs!)
        # Asymmetric wall/floor leak-blocking (B1 FIX): non-wall locus never enters is_wall; non-floor never enters is_floor!
        expanded_set = set(core_set)
        frontier = set(core_set)
        for _hop in range(2):
            nxt_frontier = set()
            for u in frontier:
                for v, etype in sp_adj.get(u, {}).items():
                    if v in expanded_set or bool(is_flyer[v]):
                        continue
                    # Concave crease blocked for low-affinity expansion (blocks occluding desk apron!),
                    # allowed ONLY if high affinity >= seed_thresh and same-instance co-occurrence!
                    if etype == 'concave_crease':
                        same_ev = any(
                            f_map[v][fid][0] in locus_frame_uids.get(fid, ())
                            for fid in f_map[v]
                        )
                        if not (same_ev and float(aff[v]) >= float(seed_thresh)):
                            continue
                    if sps[v]['is_floor'] and not allow_floor_seed:
                        continue
                    if sps[v]['is_wall'] and not is_wall_locus:
                        continue
                    if is_wall_locus and sps[v]['is_wall']:
                        if float(np.linalg.norm(sps[v]['mean_col'] - core_mean_col)) > 0.25:
                            continue
                    if float(aff[v]) < float(support_thresh):
                        continue
                    if _is_mutex_with_locus(v):
                        continue
                    # Voronoi owner guard: superpoint center must be closest to THIS locus
                    _, nn_i = voronoi_tree.query(sps[v]['center'], k=1)
                    if int(all_seed_owner[int(nn_i)]) != l_idx:
                        continue
                    expanded_set.add(v)
                    nxt_frontier.add(v)
            frontier = nxt_frontier
            if not frontier:
                break

        # Also absorb close-gap (<= max_merge_gap) Voronoi-owned non-mutex support superpoints (e.g. disconnected thin leg!)
        core_box_tmp = _fit_robust_bbox(np.vstack([sps[i]['pts'] for i in core_sp_ids]))
        for sp in sps:
            vid = sp['sp_id']
            if vid in expanded_set or bool(is_flyer[vid]):
                continue
            if sp['is_floor'] and not allow_floor_seed:
                continue
            if sp['is_wall'] and not is_wall_locus:
                continue
            if float(aff[vid]) < float(support_thresh):
                continue
            if _aabb_surface_gap(core_box_tmp, sp['bbox']) > float(max_merge_gap):
                continue
            if _is_mutex_with_locus(vid):
                continue
            _, nn_i = voronoi_tree.query(sp['center'], k=1)
            if int(all_seed_owner[int(nn_i)]) != l_idx:
                continue
            expanded_set.add(vid)

        atomic_pts_raw = np.vstack([sps[i]['pts'] for i in core_sp_ids])
        complete_pts = np.vstack([sps[i]['pts'] for i in sorted(expanded_set)])

        # Voxel-level positive-mask trimming for atomic_bbox: trims unmasked counter/wall/couch border
        # on tiny objects (soap dispenser, towel, pillow, sink) while keeping full 2-hop superpoints in complete_bbox!
        atomic_pts = atomic_pts_raw
        if len(atomic_pts_raw) >= 8 and locus_frame_uids:
            sub_pts = atomic_pts_raw if len(atomic_pts_raw) <= 2500 else atomic_pts_raw[::max(1, len(atomic_pts_raw) // 2500)]
            hit_cnt = np.zeros(len(sub_pts), dtype=np.int32)
            vis_cnt_v = np.zeros(len(sub_pts), dtype=np.int32)
            for f_pos, obs in enumerate(frame_obs):
                f_id = int(obs.get('frame_idx', f_pos))
                uids_f = locus_frame_uids.get(f_id)
                if not uids_f:
                    continue
                matched_f = [it for it in (obs.get('instances') or []) if str(it['inst_uid']) in uids_f]
                if not matched_f:
                    continue
                proj_v = _dual_project_points(sub_pts, obs['T_d2w'], axis_inv, info, obs.get('depth_m'))
                vis_v = proj_v['visible']
                if not np.any(vis_v):
                    continue
                vis_cnt_v += vis_v.astype(np.int32)
                uc_v, vc_v = proj_v['u_c'], proj_v['v_c']
                hit_f = np.zeros(len(sub_pts), dtype=bool)
                for it in matched_f:
                    m_arr = it['mask']
                    mh, mw = m_arr.shape[:2]
                    um = np.clip(np.round(uc_v * (mw / max(cw_info, 1.0))).astype(np.int32), 0, mw - 1)
                    vm = np.clip(np.round(vc_v * (mh / max(ch_info, 1.0))).astype(np.int32), 0, mh - 1)
                    hit_f |= (vis_v & m_arr[vm, um])
                hit_cnt += hit_f.astype(np.int32)
            # Keep voxels positively hit in >=1 matched frame (or >=35% of matched visible frames if visible in >=3)
            keep_v = (hit_cnt >= 1) & ((vis_cnt_v < 3) | (hit_cnt >= 0.35 * vis_cnt_v))
            if int(np.sum(keep_v)) >= max(6, int(0.12 * len(sub_pts))):
                trimmed_pts = sub_pts[keep_v]
                b_raw = _fit_robust_bbox(atomic_pts_raw)
                b_trim = _fit_robust_bbox(trimmed_pts)
                if float(np.prod(b_trim[3:])) < 0.88 * float(np.prod(b_raw[3:])):
                    atomic_pts = trimmed_pts

        atomic_bbox = _fit_robust_bbox(atomic_pts)
        complete_bbox = _fit_robust_bbox(complete_pts)

        # Pick best extent via matched-instance 2D soft-mask IoU tightness when boxes meaningfully differ
        if _iou_3d(atomic_bbox, complete_bbox) < 0.92:
            chosen_key, tight_meta = select_extent_by_2d_tightness(
                atomic_bbox, complete_bbox, locus_frame_uids, frame_obs, info, axis, sp_graph=sp_graph
            )
        else:
            chosen_key, tight_meta = 'atomic', {'atomic_score': 0.0, 'complete_score': 0.0, 'frames_used': 0}

        sel_bbox = complete_bbox if chosen_key == 'complete' else atomic_bbox
        sel_pts = complete_pts if chosen_key == 'complete' else atomic_pts

        # Populate n_frames & mean_score required by sparf_factor_graph.py!
        sup_frames = set()
        scores_all = []
        for sid in expanded_set:
            for fid, (_, _, sc) in f_map[sid].items():
                sup_frames.add(fid)
                scores_all.append(float(sc))
        n_frames = max(1, len(sup_frames))
        mean_score = float(np.mean(scores_all)) if scores_all else float(np.mean([aff[i] for i in core_sp_ids]))

        loci.append({
            'bbox': [float(x) for x in sel_bbox],
            'pts_aligned': sel_pts.astype(np.float32),
            'n_frames': int(n_frames),
            'mean_score': round(float(mean_score), 4),
            'seg_prompt': str(target_cls),
            'core_sp_ids': sorted(core_sp_ids),
            'complete_sp_ids': sorted(expanded_set),
            'extents': {
                'atomic': [float(x) for x in atomic_bbox],
                'complete': [float(x) for x in complete_bbox],
                'selected': chosen_key,
                'tightness': tight_meta,
            },
        })

    # Stable descending sort by support frames, mean score, point count
    loci.sort(key=lambda c: (c['n_frames'], c['mean_score'], len(c['pts_aligned'])), reverse=True)
    return loci


# =============================================================================
# Hybrid Pillar II (v3): Pixel-Exact Mask-First Multi-Cut Lifting + Observed-Surface Part-Whole Completion
# =============================================================================

_WALL_MOUNTED_HINTS = (
    'door', 'window', 'picture', 'painting', 'poster', 'mirror', 'whiteboard',
    'blackboard', 'chalkboard', 'towel', 'curtain', 'blinds', 'clock', 'sign',
    'shelf', 'cabinet', 'tv', 'monitor', 'screen', 'radiator', 'thermostat',
)


def build_observed_surface_index(
    pts_scene: np.ndarray,
    cols_scene: Optional[np.ndarray] = None,
    voxel_size: float = 0.035,
    max_voxels: int = 55000,
) -> Dict[str, Any]:
    """Build lightweight per-scene observed surface voxel index (<0.2s CPU, zero PCA overhead).

    Strictly covers ONLY observed RGB-D surface voxels (zero unmeasured-shadow hallucination),
    marking floor slab and perimeter wall boundaries for asymmetric Part-Whole surface growth.
    """
    t0 = time.perf_counter()
    v_pts, v_cols, _, eff_vs = _voxelize_surface(pts_scene, cols_scene, None, voxel_size, max_voxels)
    n_vox = len(v_pts)
    if n_vox < 4:
        return {
            'pts': np.zeros((0, 3), dtype=np.float32),
            'cols': np.zeros((0, 3), dtype=np.float32),
            'is_floor': np.zeros(0, dtype=bool),
            'is_wall': np.zeros(0, dtype=bool),
            'non_floor_idx': np.zeros(0, dtype=np.int32),
            'non_floor_pts': np.zeros((0, 3), dtype=np.float32),
            'non_floor_wall': np.zeros(0, dtype=bool),
            'non_floor_tree': None,
            'floor_z': 0.0,
            'voxel_size': float(eff_vs),
            'n_voxels': int(n_vox),
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    z_lo = float(np.percentile(v_pts[:, 2], 3.0))
    xy_lo = np.percentile(v_pts[:, :2], 2.0, axis=0)
    xy_hi = np.percentile(v_pts[:, :2], 98.0, axis=0)

    is_floor = v_pts[:, 2] <= (z_lo + 0.045)
    near_perim = (
        (v_pts[:, 0] <= xy_lo[0] + 0.14) | (v_pts[:, 0] >= xy_hi[0] - 0.14) |
        (v_pts[:, 1] <= xy_lo[1] + 0.14) | (v_pts[:, 1] >= xy_hi[1] - 0.14)
    )
    is_wall = (~is_floor) & near_perim

    nf_idx = np.flatnonzero(~is_floor).astype(np.int32)
    nf_pts = v_pts[nf_idx].astype(np.float32)
    nf_wall = is_wall[nf_idx]
    nf_tree = cKDTree(nf_pts) if len(nf_pts) > 0 else None

    return {
        'pts': v_pts.astype(np.float32),
        'cols': v_cols.astype(np.float32),
        'is_floor': is_floor,
        'is_wall': is_wall,
        'non_floor_idx': nf_idx,
        'non_floor_pts': nf_pts,
        'non_floor_wall': nf_wall,
        'non_floor_tree': nf_tree,
        'floor_z': float(z_lo),
        'voxel_size': float(eff_vs),
        'n_voxels': int(n_vox),
        'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _backproject_depth_to_color(
    depth_m: Optional[np.ndarray],
    T_d2w: np.ndarray,
    info: Dict[str, Any],
    axis: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]:
    """Exact dual-intrinsics + colorToDepthExtrinsics backprojection of depth pixels to aligned 3D + color UV."""
    if depth_m is None or depth_m.ndim != 2 or depth_m.size == 0:
        return None
    T = np.asarray(T_d2w, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return None
    z = np.asarray(depth_m, dtype=np.float32)
    hd, wd = z.shape
    ys, xs = np.mgrid[0:hd, 0:wd]
    valid = np.isfinite(z) & (z > 0.10) & (z < 8.0)
    if int(valid.sum()) < 30:
        return None

    xv = xs[valid].astype(np.float64)
    yv = ys[valid].astype(np.float64)
    zv = z[valid].astype(np.float64)
    dw_i = float(info.get('depthWidth', wd) or wd)
    dh_i = float(info.get('depthHeight', hd) or hd)
    sx_d = wd / max(dw_i, 1.0)
    sy_d = hd / max(dh_i, 1.0)
    fx_d = float(info.get('fx_depth', 577.87) or 577.87) * sx_d
    fy_d = float(info.get('fy_depth', 577.87) or 577.87) * sy_d
    cx_d = float(info.get('mx_depth', dw_i * 0.5)) * sx_d
    cy_d = float(info.get('my_depth', dh_i * 0.5)) * sy_d

    pts_d = np.stack([(xv - cx_d) * zv / fx_d, (yv - cy_d) * zv / fy_d, zv, np.ones_like(zv)], axis=-1)
    c2d = info.get('colorToDepthExtrinsics')
    if c2d is not None and len(c2d) == 16:
        T_c2d = np.asarray(c2d, dtype=np.float64).reshape(4, 4)
        try:
            T_d2c = np.linalg.inv(T_c2d) if np.isfinite(T_c2d).all() else np.eye(4)
        except np.linalg.LinAlgError:
            T_d2c = np.eye(4)
    else:
        T_d2c = np.eye(4)

    pts_c = (T_d2c @ pts_d.T).T[:, :3]
    zc = pts_c[:, 2]
    W_c = int(round(float(info.get('colorWidth', 1296) or 1296)))
    H_c = int(round(float(info.get('colorHeight', 968) or 968)))
    fx_c = float(info.get('fx_color', 1170.0) or 1170.0)
    fy_c = float(info.get('fy_color', 1170.0) or 1170.0)
    cx_c = float(info.get('mx_color', W_c * 0.5))
    cy_c = float(info.get('my_color', H_c * 0.5))

    zc_safe = np.where(zc > 0.05, zc, 1.0)
    uc = np.round(pts_c[:, 0] * fx_c / zc_safe + cx_c).astype(np.int32)
    vc = np.round(pts_c[:, 1] * fy_c / zc_safe + cy_c).astype(np.int32)
    ok = (zc > 0.05) & (uc >= 0) & (uc < W_c) & (vc >= 0) & (vc < H_c)
    if int(ok.sum()) < 20:
        return None

    pts_w = (T @ pts_d[ok].T).T[:, :3]
    pts_h = np.hstack([pts_w, np.ones((len(pts_w), 1), dtype=np.float64)])
    pts_al = (np.asarray(axis, dtype=np.float64) @ pts_h.T).T[:, :3].astype(np.float32)
    return pts_al, uc[ok], vc[ok], H_c, W_c


def _dedup_frame_instances_for_vc(
    instances: Sequence[Dict[str, Any]],
    core_thresh: float = 0.38,
    iou_thr: float = 0.50,
    contain_thr: float = 0.72,
) -> List[Dict[str, Any]]:
    """Select strong core instances per frame and suppress cross-prompt duplicates before ViewConsensus.

    Prevents c_spec ('office chair') and c_head ('chair') overlapping detections of the SAME object
    from becoming same-frame mutex rivals, while preserving non-overlapping c_head rescues!
    """
    if not instances:
        return []
    strong = [
        it for it in instances
        if float(it.get('eff_score', it.get('score', 0.0))) >= float(core_thresh)
    ]
    if not strong:
        # Soft fallback only if zero strong detections exist in this frame
        fb_thr = max(0.24, float(core_thresh) - 0.14)
        strong = [
            it for it in instances
            if float(it.get('eff_score', it.get('score', 0.0))) >= fb_thr
        ]
    if not strong:
        return []

    ordered = sorted(
        strong,
        key=lambda it: (float(it.get('eff_score', it.get('score', 0.0))), float(it.get('score', 0.0))),
        reverse=True,
    )
    kept: List[Dict[str, Any]] = []
    kept_areas: List[int] = []
    for cand in ordered:
        m = cand['mask']
        area = int(m.sum())
        if area < 30:
            continue
        is_dup = False
        for prev, p_area in zip(kept, kept_areas):
            pm = prev['mask']
            if pm.shape != m.shape:
                continue
            inter = int(np.logical_and(m, pm).sum())
            if inter <= 0:
                continue
            union = area + p_area - inter
            iou = inter / float(max(union, 1))
            contain = inter / float(max(min(area, p_area), 1))
            if iou >= float(iou_thr) or (cand.get('prompt') != prev.get('prompt') and contain >= float(contain_thr)):
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
            kept_areas.append(area)
    return kept


def _has_observed_pts_bridge(
    nf_pts: np.ndarray,
    box_g: np.ndarray,
    ax: int,
    cut_val: float,
    half_band: float = 0.08,
) -> bool:
    """Check whether observed non-floor scene surface bridges continuously across cut_val (protects desks/beds)."""
    if len(nf_pts) == 0:
        return False
    other = 1 - ax
    lo_o = float(box_g[other] - 0.5 * box_g[3 + other])
    hi_o = float(box_g[other] + 0.5 * box_g[3 + other])
    lo_z = float(box_g[2] - 0.5 * box_g[5])
    hi_z = float(box_g[2] + 0.5 * box_g[5])
    in_band = (
        (np.abs(nf_pts[:, ax] - cut_val) <= half_band) &
        (nf_pts[:, other] >= lo_o) & (nf_pts[:, other] <= hi_o) &
        (nf_pts[:, 2] >= lo_z) & (nf_pts[:, 2] <= hi_z)
    )
    return int(np.sum(in_band)) >= 12


def build_hybrid_mask_part_whole_forest(
    surf_index: Dict[str, Any],
    frame_obs: Sequence[Dict[str, Any]],
    info: Dict[str, Any],
    axis: np.ndarray,
    target_cls: str = 'object',
    core_thresh: float = 0.42,
    support_thresh: float = 0.22,
    tau_vc: float = 0.55,
    enable_surface_growth: bool = True,
    fp_cache: Optional[Dict[Any, Any]] = None,
    ext_min_gain: float = 0.035,
) -> List[Dict[str, Any]]:
    """Hybrid Pillar II (v3): Pixel-Exact Mask-First Multi-Cut Lifting + Observed-Surface Part-Whole Completion.

    Preserves millimeter-accurate 2D->3D mask lifting (no superpoint quantization loss on tiny objects
    like soap dispensers/towels/pillows/sinks and no 57-fragment shattering), while adding:
      1. Cross-prompt non-mutex dedup before ViewConsensus ('office chair' + 'chair' never collide);
      2. Gentle outlier cleaning (no DBSCAN argmax leg amputation) + bridge-guarded bimodal valley split;
      3. Voronoi-guarded observed-surface Part-Whole growth gated by 2D soft-mask support (>= support_thresh),
         plus non-mutex close-gap fragment merge;
      4. Matched-instance 2D soft-mask IoU tightness selection between pixel-exact atomic_bbox and complete_bbox.
    """
    from agent.tools.view_consensus import build_frame_label_map, cluster_masks_view_consensus

    if not frame_obs:
        return []

    W_c = int(round(float(info.get('colorWidth', 1296) or 1296)))
    H_c = int(round(float(info.get('colorHeight', 968) or 968)))
    cw_info = float(W_c)
    ch_info = float(H_c)
    axis_arr = np.asarray(axis, dtype=np.float64)
    axis_inv = np.linalg.inv(axis_arr)
    fcache = fp_cache if fp_cache is not None else {}
    erode_kernel = np.ones((3, 3), dtype=np.uint8)

    # 1. Pixel-exact 2D mask -> 3D point cloud lifting (exact dual-intrinsics + cached depth backprojection)
    mask_nodes: List[Dict[str, Any]] = []
    frames_meta: List[Dict[str, Any]] = []
    node_meta_ext: List[Dict[str, Any]] = []

    for local_fi, obs in enumerate(frame_obs):
        f_idx = int(obs.get('frame_idx', local_fi))
        rgb_key = obs.get('rgb_path') or f'__f_{f_idx}'
        T_d2w = obs['T_d2w']
        dep_m = obs.get('depth_m')
        raw_inst = obs.get('instances') or []
        core_inst = _dedup_frame_instances_for_vc(raw_inst, core_thresh=core_thresh)

        local_masks: List[np.ndarray] = []
        if core_inst and dep_m is not None:
            fp = fcache.get(rgb_key)
            if fp is None:
                fp = _backproject_depth_to_color(dep_m, T_d2w, info, axis_arr)
                if fp_cache is not None and fp is not None and len(fcache) < 96:
                    fcache[rgb_key] = fp
            if fp is not None:
                pts_w, ui, vi, ch, cw = fp
                for it in core_inst:
                    m = it['mask']
                    if m.shape[0] != ch or m.shape[1] != cw:
                        m_rs = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                    else:
                        m_rs = m
                    m_sum = int(m_rs.sum())
                    if m_sum < 30:
                        continue
                    # Gentle 3x3 rim erosion ONLY on large masks (>=1500 px) to strip background depth rim flyers
                    m_proj = m_rs
                    if m_sum >= 1500:
                        m_er = cv2.erode(m_rs.astype(np.uint8), erode_kernel, iterations=1) > 0
                        if int(m_er.sum()) >= int(0.70 * m_sum) and int(m_er[vi, ui].sum()) >= 30:
                            m_proj = m_er
                    sel = m_proj[vi, ui]
                    if int(sel.sum()) < 15:
                        sel = m_rs[vi, ui]
                    if int(sel.sum()) < 15:
                        continue
                    pts = pts_w[sel]
                    local_id = len(local_masks)
                    local_masks.append(m_rs)
                    mask_nodes.append({
                        'frame_idx': local_fi,
                        'local_id': local_id,
                        'pts': pts.astype(np.float32),
                        'score': float(it.get('eff_score', it.get('score', 0.5))),
                    })
                    node_meta_ext.append({
                        'orig_frame_idx': f_idx,
                        'inst_uid': str(it['inst_uid']),
                        'mask_orig': it['mask'],
                    })

        lmap = build_frame_label_map(local_masks, H_c, W_c)
        frames_meta.append({
            'T_d2w': T_d2w,
            'label_map': lmap,
            'depth_m': dep_m,
            'rgb_path': obs.get('rgb_path', ''),
        })

    if not mask_nodes:
        return []

    # 2. View-Consensus 3D clustering (exact v6.3 strict AABB floor: q=0..100, zero double-shrinkage!)
    vc_clusters = cluster_masks_view_consensus(
        mask_nodes, frames_meta, axis_arr, info,
        tau_vc=float(tau_vc),
        min_covis=2,
        min_cluster_frames=1,
        bbox_q_low=0.0,
        bbox_q_high=100.0,
        bbox_tail_jump=0.0,
        dedup_iou=0.0,
        linkage='average',
        clean_mode='strict',
        use_mutex=True,
        use_depth_buffer=True,
    )
    if not vc_clusters:
        return []

    # Prune excessive 1-frame noise when >=4 multi-view clusters exist (preserves top-4 high-score single-view rescues!)
    if len(vc_clusters) > 10:
        mv_cls = [c for c in vc_clusters if int(c.get('n_frames', 1)) >= 2]
        if len(mv_cls) >= 4:
            sv_cls = sorted(
                [c for c in vc_clusters if int(c.get('n_frames', 1)) < 2],
                key=lambda c: (float(c.get('mean_score', 0.0)), len(c.get('pts_aligned', []))),
                reverse=True,
            )[:4]
            vc_clusters = mv_cls + sv_cls

    # 3. Bridge-guarded bimodal valley split on oversized (>1.05m) clusters
    nf_pts = surf_index.get('non_floor_pts', np.zeros((0, 3), dtype=np.float32))
    nf_wall = surf_index.get('non_floor_wall', np.zeros(0, dtype=bool))
    nf_tree = surf_index.get('non_floor_tree')
    floor_z = float(surf_index.get('floor_z', 0.0))

    atomic_clusters: List[Dict[str, Any]] = []
    for cl in vc_clusters:
        pts_c = np.asarray(cl['pts_aligned'], dtype=np.float32)
        box_c = np.asarray(cl['bbox'], dtype=np.float64)
        did_split = False
        if max(box_c[3], box_c[4]) > 1.05 and len(pts_c) >= 120:
            ax = 0 if box_c[3] >= box_c[4] else 1
            hist, edges = np.histogram(pts_c[:, ax], bins=9)
            lp, rp = int(hist[:3].max()), int(hist[6:].max())
            mid_i = 3 + int(np.argmin(hist[3:6]))
            if lp >= 12 and rp >= 12 and int(hist[mid_i]) <= 0.28 * min(lp, rp):
                cut_val = 0.5 * (float(edges[mid_i]) + float(edges[mid_i + 1]))
                if not _has_observed_pts_bridge(nf_pts, box_c, ax, cut_val):
                    p_l = pts_c[pts_c[:, ax] <= cut_val]
                    p_r = pts_c[pts_c[:, ax] > cut_val]
                    if len(p_l) >= 25 and len(p_r) >= 25:
                        for sub_p in (p_l, p_r):
                            sub_c = dict(cl)
                            sub_c['pts_aligned'] = sub_p
                            sub_c['bbox'] = _fit_robust_bbox(sub_p, 1.0, 99.0).tolist()
                            atomic_clusters.append(sub_c)
                        did_split = True
        if not did_split:
            atomic_clusters.append(cl)

    # 4. Precompute Voronoi ownership over atomic clusters + per-cluster matched inst_uids (including soft overlaps)
    n_at = len(atomic_clusters)
    all_at_pts_list = []
    all_at_owner_list = []
    cluster_frame_uids: List[Dict[int, set]] = []
    cluster_frame_sets: List[set] = []

    for ci, cl in enumerate(atomic_clusters):
        ap = np.asarray(cl['pts_aligned'], dtype=np.float32)
        if len(ap) > 512:
            ap_sub = ap[np.linspace(0, len(ap) - 1, 512, dtype=np.int32)]
        else:
            ap_sub = ap
        all_at_pts_list.append(ap_sub)
        all_at_owner_list.append(np.full(len(ap_sub), ci, dtype=np.int32))

        f_uids: Dict[int, set] = {}
        f_set = set()
        for nid in cl.get('node_ids', []):
            em = node_meta_ext[int(nid)]
            ofid = em['orig_frame_idx']
            f_set.add(ofid)
            f_uids.setdefault(ofid, set()).add(em['inst_uid'])
            # Also include overlapping softer masks (>= support_thresh) in the same frame!
            m_ref = em['mask_orig']
            a_ref = max(1, int(m_ref.sum()))
            # Find frame_obs matching ofid
            obs_f = frame_obs[mask_nodes[int(nid)]['frame_idx']]
            for it in (obs_f.get('instances') or []):
                uid_s = str(it['inst_uid'])
                if uid_s in f_uids[ofid]:
                    continue
                if float(it.get('eff_score', it.get('score', 0.0))) < float(support_thresh):
                    continue
                m_s = it['mask']
                if m_s.shape != m_ref.shape:
                    continue
                inter = int(np.logical_and(m_s, m_ref).sum())
                if inter <= 0:
                    continue
                a_s = max(1, int(m_s.sum()))
                if (inter / float(min(a_ref, a_s)) >= 0.45) or (inter / float(a_ref + a_s - inter) >= 0.25):
                    f_uids[ofid].add(uid_s)
        cluster_frame_uids.append(f_uids)
        cluster_frame_sets.append(f_set)

    voronoi_tree = cKDTree(np.vstack(all_at_pts_list)) if all_at_pts_list else None
    voronoi_owner = np.concatenate(all_at_owner_list) if all_at_owner_list else np.zeros(0, dtype=np.int32)
    cls_low = str(target_cls).lower()
    cls_wall_hint = any(w in cls_low for w in _WALL_MOUNTED_HINTS)

    # 5. For each atomic cluster, build Observed-Surface Part-Whole complete_bbox + select via 2D Tightness!
    loci: List[Dict[str, Any]] = []
    for ci, cl in enumerate(atomic_clusters):
        atomic_pts = np.asarray(cl['pts_aligned'], dtype=np.float32)
        atomic_bbox = np.asarray(cl['bbox'], dtype=np.float64)
        f_uids = cluster_frame_uids[ci]
        complete_pts = atomic_pts
        complete_bbox = atomic_bbox

        if enable_surface_growth and nf_tree is not None and len(nf_pts) > 0 and voronoi_tree is not None:
            # Check if cluster itself is wall-mounted (asymmetric wall leak-blocking!)
            is_wall_cl = cls_wall_hint
            if not is_wall_cl:
                probe = atomic_pts[::max(1, len(atomic_pts) // 32)]
                _, nn_w = nf_tree.query(probe, k=1)
                is_wall_cl = bool(np.mean(nf_wall[nn_w]) >= 0.55)

            # Candidate observed surface voxels within 0.42m of atomic_bbox & Voronoi-owned by ci
            lo_exp = atomic_bbox[:3] - 0.5 * atomic_bbox[3:] - 0.42
            hi_exp = atomic_bbox[:3] + 0.5 * atomic_bbox[3:] + 0.42
            lo_exp[2] = max(lo_exp[2], floor_z + 0.04)
            in_box = (
                (nf_pts[:, 0] >= lo_exp[0]) & (nf_pts[:, 0] <= hi_exp[0]) &
                (nf_pts[:, 1] >= lo_exp[1]) & (nf_pts[:, 1] <= hi_exp[1]) &
                (nf_pts[:, 2] >= lo_exp[2]) & (nf_pts[:, 2] <= hi_exp[2])
            )
            if not is_wall_cl:
                in_box &= (~nf_wall)
            cand_idx = np.flatnonzero(in_box)

            if len(cand_idx) > 0:
                cand_pts = nf_pts[cand_idx]
                # Voronoi ownership guard (never steals rival cluster surfaces!)
                _, v_nn = voronoi_tree.query(cand_pts, k=1)
                own_mask = (voronoi_owner[v_nn] == ci)
                cand_pts = cand_pts[own_mask]

                if len(cand_pts) > 0:
                    # 6-hop 3D surface continuity BFS from atomic_pts over observed non-floor voxels (reaches full 0.45m legs!)
                    at_sub = atomic_pts[::max(1, len(atomic_pts) // 256)]
                    d_init, _ = cKDTree(at_sub).query(cand_pts, k=1)
                    reached = d_init <= 0.10
                    if np.any(reached):
                        c_tree = cKDTree(cand_pts)
                        frontier_i = np.flatnonzero(reached)
                        for _hop in range(6):
                            if len(frontier_i) == 0:
                                break
                            nbr_lists = c_tree.query_ball_point(cand_pts[frontier_i], r=0.09)
                            new_idx = set()
                            for nl in nbr_lists:
                                for j_n in nl:
                                    if not reached[j_n]:
                                        reached[j_n] = True
                                        new_idx.add(j_n)
                            frontier_i = np.fromiter(new_idx, dtype=np.int32)
                        grown_pts = cand_pts[reached]

                        # Soft-mask + rival-exclusion 2D gate on newly reached surface voxels!
                        if len(grown_pts) > 0:
                            if len(grown_pts) > 1500:
                                grown_pts = grown_pts[np.linspace(0, len(grown_pts) - 1, 1500, dtype=np.int32)]
                            pos_hits = np.zeros(len(grown_pts), dtype=np.int32)
                            rival_hits = np.zeros(len(grown_pts), dtype=np.int32)
                            for f_pos, obs in enumerate(frame_obs):
                                f_id = int(obs.get('frame_idx', f_pos))
                                uids_f = f_uids.get(f_id)
                                # CRITICAL FIX: ONLY evaluate soft-mask growth on frames where THIS cluster matched!
                                # Never treat rival masks from unmatched frames as positive hits!
                                if not uids_f:
                                    continue
                                instances = obs.get('instances') or []
                                if not instances:
                                    continue
                                proj_g = _dual_project_points(grown_pts, obs['T_d2w'], axis_inv, info, obs.get('depth_m'))
                                vis_g = proj_g['visible']
                                if not np.any(vis_g):
                                    continue
                                uc_g, vc_g = proj_g['u_c'], proj_g['v_c']
                                hit_p = np.zeros(len(grown_pts), dtype=bool)
                                hit_r = np.zeros(len(grown_pts), dtype=bool)
                                for it in instances:
                                    eff = float(it.get('eff_score', it.get('score', 0.0)))
                                    if eff < float(support_thresh):
                                        continue
                                    m_arr = it['mask']
                                    mh, mw = m_arr.shape[:2]
                                    um = np.clip(np.round(uc_g * (mw / max(cw_info, 1.0))).astype(np.int32), 0, mw - 1)
                                    vm = np.clip(np.round(vc_g * (mh / max(ch_info, 1.0))).astype(np.int32), 0, mh - 1)
                                    h_v = vis_g & m_arr[vm, um]
                                    uid_s = str(it['inst_uid'])
                                    if uid_s in uids_f:
                                        hit_p |= h_v
                                    else:
                                        hit_r |= h_v
                                pos_hits += hit_p.astype(np.int32)
                                rival_hits += (hit_r & (~hit_p)).astype(np.int32)

                            valid_grown = grown_pts[(pos_hits >= 1) & (rival_hits == 0)]
                            if len(valid_grown) >= 12:
                                merged_pts = np.vstack([atomic_pts, valid_grown.astype(np.float32)])
                                cand_box = _fit_robust_bbox(merged_pts, 1.0, 99.0)
                                # Guard against runaway volume blowup (>2.4x)
                                vol_at = max(float(np.prod(atomic_bbox[3:])), 1e-4)
                                vol_cp = float(np.prod(cand_box[3:]))
                                if vol_cp <= 2.4 * vol_at:
                                    complete_pts = merged_pts
                                    complete_bbox = cand_box

            # Close-gap (<= 0.12m) non-mutex sibling merge ONLY for non-tiny objects (vol >= 0.06 m^3)
            vol_at_cur = float(np.prod(atomic_bbox[3:]))
            if vol_at_cur >= 0.06:
                for cj in range(n_at):
                    if cj == ci:
                        continue
                    if not cluster_frame_sets[ci].isdisjoint(cluster_frame_sets[cj]):
                        continue
                    if _aabb_surface_gap(complete_bbox, np.asarray(atomic_clusters[cj]['bbox'], dtype=np.float64)) <= 0.12:
                        sib_pts = np.vstack([complete_pts, np.asarray(atomic_clusters[cj]['pts_aligned'], dtype=np.float32)])
                        sib_box = _fit_robust_bbox(sib_pts, 1.0, 99.0)
                        if float(np.prod(sib_box[3:])) <= 2.4 * max(vol_at_cur, 1e-4):
                            complete_pts = sib_pts
                            complete_bbox = sib_box

        # 6. Matched-instance 2D Soft-Mask IoU Tightness selection between atomic and complete
        if _iou_3d(atomic_bbox, complete_bbox) < 0.92:
            chosen_key, tight_meta = select_extent_by_2d_tightness(
                atomic_bbox, complete_bbox, f_uids, frame_obs, info, axis_arr, ext_min_gain=ext_min_gain
            )
        else:
            chosen_key, tight_meta = 'atomic', {'atomic_score': 0.0, 'complete_score': 0.0, 'frames_used': 0}

        sel_bbox = complete_bbox if chosen_key == 'complete' else atomic_bbox
        sel_pts = complete_pts if chosen_key == 'complete' else atomic_pts

        loci.append({
            'bbox': [float(x) for x in sel_bbox],
            'pts_aligned': sel_pts.astype(np.float32),
            'n_frames': int(cl.get('n_frames', 1)),
            'mean_score': round(float(cl.get('mean_score', 0.5)), 4),
            'seg_prompt': str(target_cls),
            'extents': {
                'atomic': [float(x) for x in atomic_bbox],
                'complete': [float(x) for x in complete_bbox],
                'selected': chosen_key,
                'tightness': tight_meta,
            },
        })

    loci.sort(key=lambda c: (c['n_frames'], c['mean_score'], len(c['pts_aligned'])), reverse=True)
    return loci


def refine_winner_with_zoom_observations(
    win_locus: Dict[str, Any],
    rival_loci: Sequence[Dict[str, Any]],
    zoom_obs: Sequence[Dict[str, Any]],
    info: Dict[str, Any],
    axis: np.ndarray,
    min_eff_score: float = 0.35,
    fp_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[List[float], np.ndarray, Dict[str, Any]]:
    """Pillar IV-D: Winner-only multi-view frustum-zoom 3D box refinement with strict rival-clearance guard.

    Backprojects SAM 3 masks from unvisited close-up RGB-D frames looking at win_locus, accepts ONLY
    masks geometrically matching win_locus (and strictly closer to win_locus than any rival locus),
    and updates the 3D bounding box using robust 1-99% quantile bounds (NO blind floor grounding!).
    """
    win_bbox = np.asarray(win_locus['bbox'], dtype=np.float64)
    win_pts = np.asarray(win_locus.get('pts_aligned', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
    orig_nf = int(win_locus.get('n_frames', 1))
    meta: Dict[str, Any] = {
        'n_zoom_frames': len(zoom_obs),
        'accepted_masks': 0,
        'applied': False,
        'vol_ratio': 1.0,
    }
    if not zoom_obs or len(win_pts) < 10:
        return [float(x) for x in win_bbox], win_pts, meta

    axis_arr = np.asarray(axis, dtype=np.float64)
    fcache = fp_cache if fp_cache is not None else {}
    erode_kernel = np.ones((3, 3), dtype=np.uint8)
    win_sub = win_pts[::max(1, len(win_pts) // 256)].astype(np.float64)
    win_tree = cKDTree(win_sub)
    win_vol = max(float(np.prod(win_bbox[3:])), 1e-4)
    win_max_dim = float(np.max(win_bbox[3:]))

    rival_boxes = [np.asarray(r['bbox'], dtype=np.float64) for r in rival_loci]
    rival_trees = []
    for r in rival_loci:
        rp = np.asarray(r.get('pts_aligned', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
        if len(rp) >= 10:
            rival_trees.append(cKDTree(rp[::max(1, len(rp) // 128)].astype(np.float64)))
        else:
            rival_trees.append(None)

    accepted_pts_list: List[np.ndarray] = []
    accepted_frames = set()
    for f_pos, obs in enumerate(zoom_obs):
        dep_m = obs.get('depth_m')
        if dep_m is None:
            continue
        T_d2w = np.asarray(obs['T_d2w'], dtype=np.float64)
        rgb_p = obs.get('rgb_path') or f'zoom_{f_pos}'
        f_id = int(obs.get('frame_idx', f_pos))
        fp = fcache.get(rgb_p)
        if fp is None:
            fp = _backproject_depth_to_color(dep_m, T_d2w, info, axis_arr)
            if fp_cache is not None and fp is not None and len(fcache) < 96:
                fcache[rgb_p] = fp
        if fp is None:
            continue
        pts_w, ui, vi, ch, cw = fp
        best_pts_f = None
        best_score_f = -1.0

        for it in (obs.get('instances') or []):
            eff = float(it.get('eff_score', it.get('score', 0.0)))
            if eff < float(min_eff_score):
                continue
            m = it['mask']
            if m.shape[0] != ch or m.shape[1] != cw:
                m_rs = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
            else:
                m_rs = m
            m_sum = int(m_rs.sum())
            if m_sum < 25:
                continue
            m_proj = m_rs
            if m_sum >= 1500:
                m_er = cv2.erode(m_rs.astype(np.uint8), erode_kernel, iterations=1) > 0
                if int(m_er.sum()) >= int(0.70 * m_sum) and int(m_er[vi, ui].sum()) >= 25:
                    m_proj = m_er
            sel = m_proj[vi, ui]
            if int(sel.sum()) < 15:
                sel = m_rs[vi, ui]
            if int(sel.sum()) < 15:
                continue
            pts_m = pts_w[sel]
            if len(pts_m) > 2500:
                pts_m = pts_m[np.linspace(0, len(pts_m) - 1, 2500, dtype=np.int32)]
            pts_c = np.asarray(pts_m, dtype=np.float64)
            # Fast MAD radial outlier trim (removes depth-rim background flyers cleanly!)
            if len(pts_c) >= 25:
                med = np.median(pts_c, axis=0)
                r_dist = np.linalg.norm(pts_c - med[None, :], axis=1)
                mad = max(float(np.median(r_dist)), 0.08)
                keep_m = r_dist <= (float(np.median(r_dist)) + 2.8 * mad)
                if int(np.sum(keep_m)) >= 15:
                    pts_c = pts_c[keep_m]
            box_m = _fit_robust_bbox(pts_c, 1.0, 99.0)

            iou_w = _iou_3d(box_m, win_bbox)
            sub_m = pts_c[::max(1, len(pts_c) // 128)]
            d_m2w, _ = win_tree.query(sub_m, k=1)
            frac_m_near = float(np.mean(d_m2w <= 0.16))
            d_w2m, _ = cKDTree(sub_m).query(win_sub, k=1)
            frac_w_near = float(np.mean(d_w2m <= 0.16))

            if not (iou_w >= 0.18 or frac_m_near >= 0.40 or frac_w_near >= 0.45):
                continue

            # Strict rival-clearance guard: reject if this mask matches a rival locus better than win_locus!
            is_rival = False
            for r_box, r_tree in zip(rival_boxes, rival_trees):
                r_iou = _iou_3d(box_m, r_box)
                if r_iou > iou_w + 0.05:
                    is_rival = True
                    break
                if r_tree is not None:
                    d_m2r, _ = r_tree.query(sub_m, k=1)
                    if float(np.mean(d_m2r <= 0.16)) > frac_m_near + 0.12:
                        is_rival = True
                        break
            if is_rival:
                continue

            match_q = 0.50 * iou_w + 0.30 * frac_m_near + 0.20 * frac_w_near
            if match_q > best_score_f:
                best_score_f = match_q
                best_pts_f = pts_c.astype(np.float32)

        if best_pts_f is not None:
            accepted_pts_list.append(best_pts_f)
            accepted_frames.add(f_id)

    meta['accepted_masks'] = len(accepted_pts_list)
    if not accepted_pts_list:
        return [float(x) for x in win_bbox], win_pts, meta

    merged_pts = np.vstack([win_pts] + accepted_pts_list)
    if len(merged_pts) > 8000:
        merged_pts = merged_pts[np.linspace(0, len(merged_pts) - 1, 8000, dtype=np.int32)]

    # Use 1-99% quantile box to strip sparse depth-edge outliers cleanly!
    q_lo, q_hi = (1.0, 99.0) if len(merged_pts) >= 60 else (0.0, 100.0)
    ref_box = _fit_robust_bbox(merged_pts, q_lo, q_hi)

    # Anti-blowup guard (more permissive on tiny/1-2-frame objects that were severely truncated)
    vol_new = max(float(np.prod(ref_box[3:])), 1e-4)
    vol_ratio = vol_new / win_vol
    max_xy_ratio = max(
        float(ref_box[3]) / max(float(win_bbox[3]), 0.04),
        float(ref_box[4]) / max(float(win_bbox[4]), 0.04),
    )
    xy_cap = 2.4 if (win_max_dim < 0.35 or orig_nf <= 2) else 1.70
    vol_cap = 3.5 if (win_max_dim < 0.35 or orig_nf <= 2) else 2.20
    if max_xy_ratio <= xy_cap and 0.55 <= vol_ratio <= vol_cap:
        meta['applied'] = True
        meta['vol_ratio'] = round(float(vol_ratio), 3)
        return [float(x) for x in ref_box], merged_pts, meta

    meta['vol_ratio'] = round(float(vol_ratio), 3)
    return [float(x) for x in win_bbox], win_pts, meta
