# -*- coding: utf-8 -*-
"""SPARF-3D Stage E-2 Backend Adjudication Module (E2-A/B/C/D, strictly zero-GT).

Designed strictly from Dev-250 forensic evidence (PLAN_sparf_stage_e2_backend.md):
  - E2-A: Dense-room adaptive Top-7 + spatial-diversity MMR (all 14 FG_top5_drop had N >= 10)
  - E2-B: Dual-frame (Canonical vs Real-Camera) angle diagnostics + camera coords in metric table
  - E2-C: Context-preserving Pass-2 (all-candidate greyed BEV + wide RGB + global ordinal table)
          + selective anti-flip gate + dense-room Top-3 verification
  - E2-D: Decoupled post-selection dual-extent VLM selector (atomic vs complete, independent of Pass-2)

Kept in an isolated module so Stage D pilot16 uploaded files keep 100% identical MD5 checksums.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from agent.tools.sparf_canonical_view import (
    _bbox_corners_3d,
    _draw_badge,
    _draw_dashed_rect,
    _load_font,
    _normalize_colors_u8,
    parse_canonical_response,
)
from agent.tools.sparf_factor_graph import _camera_pos_fwd_2d, _safe_unit_2d
from agent.tools.sparf_pipeline import _call_vlm_with_thinking_fallback, _noop_stage
from agent.tools.sparf_superpoints import _dual_project_points

# 8-color high-contrast colorblind-safe palette (slots 0..4 match PALETTE_5)
PALETTE_8: Tuple[Tuple[int, int, int], ...] = (
    (29, 78, 216),    # 0: BLUE
    (234, 88, 12),    # 1: ORANGE
    (22, 163, 74),    # 2: GREEN
    (192, 38, 211),   # 3: MAGENTA
    (220, 38, 38),    # 4: RED
    (13, 148, 136),   # 5: TEAL
    (202, 138, 4),    # 6: GOLD
    (109, 40, 217),   # 7: VIOLET
)
PALETTE_8_NAMES: Tuple[str, ...] = (
    'BLUE', 'ORANGE', 'GREEN', 'MAGENTA', 'RED', 'TEAL', 'GOLD', 'VIOLET'
)


def box_iou_3d(b1: Optional[Sequence[float]], b2: Optional[Sequence[float]]) -> float:
    """Axis-aligned 3D IoU in float64."""
    if not b1 or not b2 or len(b1) != 6 or len(b2) != 6:
        return 0.0
    a = np.asarray(b1, dtype=np.float64)
    b = np.asarray(b2, dtype=np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    a_lo, a_hi = a[:3] - 0.5 * np.maximum(a[3:], 0.0), a[:3] + 0.5 * np.maximum(a[3:], 0.0)
    b_lo, b_hi = b[:3] - 0.5 * np.maximum(b[3:], 0.0), b[:3] + 0.5 * np.maximum(b[3:], 0.0)
    inter = np.maximum(0.0, np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo))
    iv = float(inter[0] * inter[1] * inter[2])
    va = float(np.prod(np.maximum(a[3:], 0.0)))
    vb = float(np.prod(np.maximum(b[3:], 0.0)))
    denom = va + vb - iv
    return float(iv / denom) if denom > 1e-12 else 0.0


def box_volume_3d(b: Optional[Sequence[float]]) -> float:
    if not b or len(b) != 6:
        return 0.0
    arr = np.asarray(b, dtype=np.float64)
    if not np.isfinite(arr).all():
        return 0.0
    return float(np.prod(np.maximum(arr[3:], 0.0)))


# ---------------------------------------------------------------------------
# E2-A: Adaptive Dense-Room Top-7 + Spatial-Diversity MMR Finalist Selection
# ---------------------------------------------------------------------------

def _encode_image_b64(path: str) -> str:
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('ascii')


def _extract_ranked_list(fg_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize factor-graph output from either native sparf_factor_graph or synthetic list format."""
    if not fg_result:
        return []
    if 'ranked_ids' in fg_result and 'per_candidate' in fg_result:
        pc = fg_result['per_candidate'] or {}
        out: List[Dict[str, Any]] = []
        for cid in fg_result['ranked_ids']:
            rec = pc.get(cid)
            if rec is None:
                rec = pc.get(str(cid))
            if rec is None and isinstance(cid, str) and cid.isdigit():
                rec = pc.get(int(cid))
            if rec is None:
                continue
            item = dict(rec)
            item['orig_id'] = int(item.get('orig_id', cid))
            if 'total_score' not in item:
                item['total_score'] = float(item.get('score', 0.0))
            if 'dx' not in item:
                item['dx'] = float(item.get('canon_right_m', item.get('u_right', 0.0)))
            if 'dy' not in item:
                item['dy'] = float(item.get('canon_fwd_m', item.get('v_fwd', 0.0)))
            if 'anchor_dist' not in item:
                item['anchor_dist'] = item.get('primary_anchor_dist_m', item.get('dist_primary_anchor'))
            if 'n_views' not in item:
                item['n_views'] = int(item.get('n_frames', 0))
            out.append(item)
        return out
    out2: List[Dict[str, Any]] = []
    for rec in (fg_result.get('ranked') or []):
        item = dict(rec)
        item['orig_id'] = int(item.get('orig_id', item.get('id', 0)))
        if 'total_score' not in item:
            item['total_score'] = float(item.get('score', 0.0))
        out2.append(item)
    return out2


def _extract_default_finalists(fg_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    ranked = _extract_ranked_list(fg_result)
    by_id = {int(r['orig_id']): r for r in ranked}
    if 'finalist_ids' in fg_result:
        return [by_id[int(cid)] for cid in fg_result['finalist_ids'] if int(cid) in by_id]
    if 'finalists' in fg_result:
        return list(fg_result['finalists'] or [])
    return ranked[:5]


def _get_locus_pts(locus: Dict[str, Any]) -> np.ndarray:
    pts = locus.get('pts_aligned')
    if pts is None:
        pts = locus.get('pts')
    if pts is None:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def select_finalists_adaptive_mmr(
    fg_result: Dict[str, Any],
    top_m_base: int = 5,
    top_m_dense: int = 8,
    dense_n_thresh: int = 8,
    mmr_n_thresh: int = 12,
    mmr_start_slot: int = 4,
    mmr_flat_margin: float = 0.25,
    mmr_lambda: float = 0.10,
    nms_iou: float = 0.45,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select Top-M finalists with dense-room expansion + spatial-diversity MMR (zero GT).

    Slots 0..(mmr_start_slot-1) remain strictly ordered by factor-graph total_score.
    For remaining slots in dense rooms (N >= mmr_n_thresh) where candidates have flat
    scores near the top (top_score - cand_score <= mmr_flat_margin), adds a bounded
    spatial diversity bonus so finalists cover distinct regions of 30-55 chair rooms.
    """
    ranked = _extract_ranked_list(fg_result)
    n_total = len(ranked)
    target_m = int(top_m_dense if n_total >= int(dense_n_thresh) else top_m_base)
    if n_total == 0:
        return [], {
            'top_m_used': target_m,
            'mmr_active': False,
            'mmr_added_ids': [],
            'nms_suppressed_ids': [],
        }

    # Pre-filter NMS-deduplicated pool in FG score order
    deduped: List[Dict[str, Any]] = []
    nms_suppressed: List[int] = []
    nms_suppressed_items: List[Dict[str, Any]] = []
    for cand in ranked:
        cb = cand.get('bbox')
        sup = False
        if float(nms_iou) > 0.0 and cb is not None:
            for kept in deduped:
                if box_iou_3d(cb, kept.get('bbox')) >= float(nms_iou):
                    sup = True
                    break
        if sup:
            nms_suppressed.append(int(cand['orig_id']))
            nms_suppressed_items.append(cand)
        else:
            deduped.append(cand)

    if len(deduped) <= target_m:
        # Backfill suppressed boxes only when deduplicated pool is smaller than target_m
        # AND total pool exceeds target_m (matching sparf_factor_graph backfill behavior when N >= target_m)
        out_sel = list(deduped)
        if len(out_sel) < target_m and n_total >= target_m:
            for cand in nms_suppressed_items:
                out_sel.append(cand)
                if len(out_sel) >= target_m:
                    break
        return out_sel, {
            'top_m_used': target_m,
            'mmr_active': False,
            'mmr_added_ids': [],
            'nms_suppressed_ids': nms_suppressed,
        }

    # Compute scene XY span across deduped centers for scale-free distance normalization
    centers = np.array([c['bbox'][:2] for c in deduped], dtype=np.float64)
    xy_span = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0)))
    xy_norm = max(xy_span, 1.5)

    n_lock = min(int(mmr_start_slot), target_m, len(deduped))
    selected = list(deduped[:n_lock])
    remaining = list(deduped[n_lock:])
    mmr_active = (n_total >= int(mmr_n_thresh) and float(mmr_lambda) > 0.0)
    top_score = float(deduped[0].get('total_score', 0.0))

    # Compare against pure top-K baseline to record which IDs were promoted by MMR
    pure_top_ids = {int(c['orig_id']) for c in deduped[:target_m]}
    mmr_added: List[int] = []

    while len(selected) < target_m and remaining:
        if not mmr_active:
            selected.append(remaining.pop(0))
            continue

        # Check if remaining top candidates have a reasonably flat margin near the leader
        best_idx = 0
        best_val = -1e18
        sel_xy = np.array([s['bbox'][:2] for s in selected], dtype=np.float64)
        for ri, cand in enumerate(remaining):
            sc = float(cand.get('total_score', 0.0))
            cxy = np.asarray(cand['bbox'][:2], dtype=np.float64)
            min_d = float(np.min(np.linalg.norm(sel_xy - cxy[None, :], axis=1)))
            div_bonus = float(mmr_lambda) * min(1.0, min_d / xy_norm)
            # Only grant diversity bonus if candidate isn't far worse than the leader
            if (top_score - sc) > float(mmr_flat_margin) * 2.5:
                div_bonus *= 0.25
            val = sc + div_bonus
            if val > best_val:
                best_val = val
                best_idx = ri
        picked = remaining.pop(best_idx)
        selected.append(picked)
        if int(picked['orig_id']) not in pure_top_ids:
            mmr_added.append(int(picked['orig_id']))

    return selected, {
        'top_m_used': target_m,
        'mmr_active': bool(mmr_active),
        'mmr_added_ids': mmr_added,
        'nms_suppressed_ids': nms_suppressed,
    }


# ---------------------------------------------------------------------------
# E2-B: Dual-Frame (Canonical vs Real-Camera) Diagnostics & Wide RGB Selection
# ---------------------------------------------------------------------------

def select_wide_context_camera(
    finalists: Sequence[Dict[str, Any]],
    finalists_pts: Sequence[np.ndarray],
    scan_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    anchor_pts_primary: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Select the real RGB frame maximizing co-visible finalists + primary anchor."""
    if not finalists or not scan_triples:
        return None
    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)
    dcache = dep_cache if dep_cache is not None else {}

    fin_sub: List[np.ndarray] = []
    for fin, fpts in zip(finalists, finalists_pts):
        pts = np.asarray(fpts, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
            pts = _bbox_corners_3d(fin['bbox'])
        else:
            pts = pts[:, :3]
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts) > 192:
                pts = pts[::max(1, len(pts) // 192)]
        fin_sub.append(pts)

    anc_sub = None
    if anchor_pts_primary is not None and len(anchor_pts_primary) > 0:
        arr_a = np.asarray(anchor_pts_primary, dtype=np.float64)
        anc_sub = arr_a[::max(1, len(arr_a) // 48)]

    best_score = -1.0
    best_res: Optional[Dict[str, Any]] = None

    for rgb_p, dep_p, T_d2w in scan_triples:
        if not rgb_p or not os.path.exists(rgb_p):
            continue
        dep_m = dcache.get(rgb_p)
        if dep_m is None and dep_p and os.path.exists(dep_p):
            import cv2
            d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
            if d_raw is not None:
                dep_m = d_raw.astype(np.float32) / 1000.0
                if dep_cache is not None and len(dcache) < 256:
                    dcache[rgb_p] = dep_m

        vis_boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
        tot_vis_term = 0.0
        for slot, pts in enumerate(fin_sub):
            proj = _dual_project_points(pts, T_d2w, axis_inv, info, dep_m)
            vis = proj['visible']
            n_vis = int(np.sum(vis))
            if n_vis < 3:
                continue
            uv_u = proj['u_c'][vis] / max(cw_info, 1.0)
            uv_v = proj['v_c'][vis] / max(ch_info, 1.0)
            x0, x1 = float(np.clip(uv_u.min(), 0.0, 1.0)), float(np.clip(uv_u.max(), 0.0, 1.0))
            y0, y1 = float(np.clip(uv_v.min(), 0.0, 1.0)), float(np.clip(uv_v.max(), 0.0, 1.0))
            if x1 - x0 < 0.008 or y1 - y0 < 0.008:
                continue
            margin = min(x0, y0, 1.0 - x1, 1.0 - y1)
            bw = 1.0 if margin >= 0.03 else 0.65
            vis_boxes.append((slot, (x0, y0, x1, y1)))
            tot_vis_term += (float(n_vis) ** 0.45) * bw

        if not vis_boxes:
            continue

        anc_box = None
        anc_vis = False
        if anc_sub is not None:
            pa = _dual_project_points(anc_sub, T_d2w, axis_inv, info, dep_m)
            va = pa['visible']
            if int(np.sum(va)) >= 3:
                anc_vis = True
                au = pa['u_c'][va] / max(cw_info, 1.0)
                av = pa['v_c'][va] / max(ch_info, 1.0)
                anc_box = (
                    float(np.clip(au.min(), 0.0, 1.0)), float(np.clip(av.min(), 0.0, 1.0)),
                    float(np.clip(au.max(), 0.0, 1.0)), float(np.clip(av.max(), 0.0, 1.0)),
                )

        min_covis = min(len(finalists), 3) if len(finalists) >= 4 else min(len(finalists), 2)
        if len(vis_boxes) < min_covis and not (len(finalists) == 1 and anc_vis):
            continue

        sc = (10.0 * len(vis_boxes)) + (4.5 if anc_vis else 0.0) + 0.35 * tot_vis_term
        if sc > best_score:
            best_score = sc
            best_res = {
                'rgb_path': rgb_p,
                'dep_path': dep_p,
                'T_d2w': np.asarray(T_d2w, dtype=np.float64),
                'vis_boxes': vis_boxes,
                'anc_box': anc_box,
                'score': float(sc),
            }
    return best_res


def compute_dual_frame_diagnostics(
    ref_frame: Dict[str, Any],
    finalists: Sequence[Dict[str, Any]],
    anchors_meta: Sequence[Dict[str, Any]],
    T_wide_d2w: Optional[np.ndarray],
    axis: np.ndarray,
    pts_scene: Optional[np.ndarray] = None,
    disagreement_thresh_deg: float = 75.0,
    center_dist_thresh_m: float = 0.85,
) -> Dict[str, Any]:
    """Compare Canonical Reference Frame vs Real Wide-Camera Heading-Up Frame (E2-B).

    Returns camera-relative (cam_dx, cam_dy), camera left-to-right rank, angular
    discrepancy in degrees, and whether the canonical frame may disagree with the
    real camera viewpoint (e.g. anchor near room center or >75 deg angle shift).
    """
    out: Dict[str, Any] = {
        'has_wide_cam': False,
        'frame_disagreement_deg': 0.0,
        'anchor_dist_to_room_center_m': None,
        'anchor_near_center': False,
        'needs_frame_warning': False,
        'warning_text': '',
        'cam_coords_by_id': {},
    }
    if not finalists:
        return out

    # Check if primary anchor sits near room center (weak ANCHOR_FACING vector)
    prim_idx = ref_frame.get('primary_anchor_idx')
    if (
        prim_idx is not None
        and 0 <= int(prim_idx) < len(anchors_meta or [])
        and pts_scene is not None
        and len(pts_scene) >= 10
    ):
        pts_arr = np.asarray(pts_scene, dtype=np.float64)[:, :2]
        pts_arr = pts_arr[np.isfinite(pts_arr).all(axis=1)]
        if len(pts_arr) >= 10:
            r_center = 0.5 * (np.percentile(pts_arr, 5.0, axis=0) + np.percentile(pts_arr, 95.0, axis=0))
            a_xy = np.asarray(anchors_meta[int(prim_idx)]['bbox'][:2], dtype=np.float64)
            d_ctr = float(np.linalg.norm(a_xy - r_center))
            out['anchor_dist_to_room_center_m'] = round(d_ctr, 3)
            out['anchor_near_center'] = bool(d_ctr < float(center_dist_thresh_m))

    if T_wide_d2w is None:
        if out['anchor_near_center'] and ref_frame.get('mode') == 'ANCHOR_FACING':
            out['needs_frame_warning'] = True
            out['warning_text'] = (
                f"NOTE: Anchor is near room center ({out['anchor_dist_to_room_center_m']:.2f}m); "
                f"verify LEFT/RIGHT visually against the real RGB images."
            )
        return out

    cam_pos, cam_fwd = _camera_pos_fwd_2d(T_wide_d2w, axis)
    if cam_pos is None or cam_fwd is None:
        return out
    cam_fwd = _safe_unit_2d(cam_fwd, np.array([0.0, 1.0]))
    cam_right = np.array([cam_fwd[1], -cam_fwd[0]], dtype=np.float64)

    canon_fwd = _safe_unit_2d(np.asarray(ref_frame.get('fwd_2d', [0.0, 1.0]), dtype=np.float64), np.array([0.0, 1.0]))
    cos_ang = float(np.clip(np.dot(canon_fwd, cam_fwd), -1.0, 1.0))
    ang_deg = float(math.degrees(math.acos(cos_ang)))

    # Anchor origin for relative dx/dy if present, else camera position
    origin_xy = np.asarray(ref_frame.get('origin_xy', cam_pos), dtype=np.float64)
    cam_rows = []
    for fin in finalists:
        oid = int(fin['orig_id'])
        c_xy = np.asarray(fin['bbox'][:2], dtype=np.float64)
        rel_o = c_xy - origin_xy
        rel_c = c_xy - cam_pos
        cdx = float(np.dot(rel_o, cam_right))
        cdy = float(np.dot(rel_o, cam_fwd))
        cam_dist = float(np.linalg.norm(rel_c))
        cam_rows.append((oid, cdx, cdy, cam_dist))

    # Left-to-right rank in real camera view (smaller cdx = further left)
    order_lr = [r[0] for r in sorted(cam_rows, key=lambda t: (t[1], t[0]))]
    lr_rank_map = {oid: rk + 1 for rk, oid in enumerate(order_lr)}
    for oid, cdx, cdy, cam_dist in cam_rows:
        out['cam_coords_by_id'][oid] = {
            'cam_dx': round(cdx, 2),
            'cam_dy': round(cdy, 2),
            'cam_dist': round(cam_dist, 2),
            'cam_lr_rank': int(lr_rank_map[oid]),
        }

    out['has_wide_cam'] = True
    out['frame_disagreement_deg'] = round(ang_deg, 1)
    # Only warn on viewpoint reversal/rotation in ANCHOR_FACING mode; in PROXIMITY_ONLY the
    # wide camera is an arbitrary ScanNet pose and must NOT override canonical/table ordering.
    is_af = (str(ref_frame.get('mode', '')) == 'ANCHOR_FACING')
    warn = is_af and (
        (ang_deg >= float(disagreement_thresh_deg)) or bool(out['anchor_near_center'])
    )
    out['needs_frame_warning'] = bool(warn)
    if warn:
        flip_hint = 'OPPOSITE (~180 deg vs Wide RGB)' if ang_deg >= 135.0 else f'rotated {ang_deg:.0f} deg vs Wide RGB'
        out['warning_text'] = (
            f"VIEWPOINT CHECK: Canonical BEV is {flip_hint}. "
            f"Cross-check BEV anchor adjacency/distances and Wide RGB visual context before deciding LEFT/RIGHT."
        )
    return out


# ---------------------------------------------------------------------------
# V3 Renderers (PALETTE_8 + All-Candidate Context BEV + Dual-Extent Panel)
# ---------------------------------------------------------------------------

def _slot_for_id(oid: int, fallback_slot: int, slot_map: Optional[Dict[int, int]]) -> int:
    if slot_map is not None and int(oid) in slot_map:
        return int(slot_map[int(oid)])
    return int(fallback_slot)


def render_canonical_bev_v3(
    pts_scene: np.ndarray,
    cols_scene: Optional[np.ndarray],
    highlight_finalists: Sequence[Dict[str, Any]],
    anchors_meta: Sequence[Dict[str, Any]],
    ref_frame: Dict[str, Any],
    out_path: str,
    canvas_size: int = 720,
    active_anchor_indices: Optional[Sequence[int]] = None,
    all_clusters: Optional[Sequence[Dict[str, Any]]] = None,
    draw_bg_clusters: bool = True,
    banner_prefix: str = '',
    slot_map: Optional[Dict[int, int]] = None,
) -> str:
    """Render PALETTE_8 Canonical BEV with optional faint-grey background clusters (E2-A & E2-C)."""
    banner_h = 44
    footer_h = 38
    w = int(canvas_size)
    h = int(canvas_size)
    total_h = h + banner_h + footer_h
    img = Image.new('RGB', (w, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    fwd = np.asarray(ref_frame['fwd_2d'], dtype=np.float64)
    right = np.asarray(ref_frame['right_2d'], dtype=np.float64)
    origin = np.asarray(ref_frame['origin_xy'], dtype=np.float64)

    pts = np.asarray(pts_scene, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        pts = np.zeros((1, 3), dtype=np.float64)
    pts = pts[:, :3]
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    cols_u8 = _normalize_colors_u8(
        cols_scene[finite] if (cols_scene is not None and len(cols_scene) == len(finite)) else cols_scene,
        len(pts),
    )

    if len(pts) > 30000:
        step = max(1, len(pts) // 30000)
        pts = pts[::step]
        cols_u8 = cols_u8[::step]

    if len(pts) >= 50:
        z_hi = float(np.percentile(pts[:, 2], 88.0))
        z_lo = float(np.percentile(pts[:, 2], 2.0))
        if z_hi - z_lo > 1.8:
            keep = pts[:, 2] <= (z_lo + 2.15)
            if np.sum(keep) >= 50:
                pts = pts[keep]
                cols_u8 = cols_u8[keep]

    rel = pts[:, :2] - origin[None, :]
    u = rel @ right
    v = rel @ fwd

    all_u, all_v = [u], [v]
    for fin in highlight_finalists:
        c8 = _bbox_corners_3d(fin['bbox'])[:, :2] - origin[None, :]
        all_u.append(c8 @ right)
        all_v.append(c8 @ fwd)
    au = np.concatenate(all_u) if all_u else np.array([-1.0, 1.0])
    av = np.concatenate(all_v) if all_v else np.array([-1.0, 1.0])

    u_min, u_max = float(np.percentile(au, 1.0)) - 0.35, float(np.percentile(au, 99.0)) + 0.35
    v_min, v_max = float(np.percentile(av, 1.0)) - 0.35, float(np.percentile(av, 99.0)) + 0.35
    span = max(u_max - u_min, v_max - v_min, 1.0)
    u_mid, v_mid = 0.5 * (u_min + u_max), 0.5 * (v_min + v_max)
    pad = 28
    usable = w - 2 * pad
    scale = usable / span

    def to_px(uu: np.ndarray, vv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        px = np.round((uu - (u_mid - 0.5 * span)) * scale + pad).astype(np.int32)
        py = np.round(banner_h + h - ((vv - (v_mid - 0.5 * span)) * scale + pad)).astype(np.int32)
        return px, py

    z_order = np.argsort(pts[:, 2])
    px_all, py_all = to_px(u[z_order], v[z_order])
    cols_ord = cols_u8[z_order]
    arr_img = np.asarray(img).copy()
    valid = (px_all >= 1) & (px_all < w - 1) & (py_all >= banner_h + 1) & (py_all < banner_h + h - 1)
    vx, vy, vc = px_all[valid], py_all[valid], cols_ord[valid]
    for dx in (0, 1):
        for dy in (0, 1):
            arr_img[vy + dy, vx + dx] = vc
    img = Image.fromarray(arr_img)
    draw = ImageDraw.Draw(img)

    font_banner = _load_font(14)
    font_badge = _load_font(15)
    font_small = _load_font(11)

    draw.rectangle([0, 0, w, banner_h], fill=(15, 23, 42))
    btxt = (banner_prefix + ' ' if banner_prefix else '') + str(ref_frame.get('legend') or 'CANONICAL BEV (UP=FWD)')
    draw.text((12, 12), btxt[:92], fill=(255, 255, 255), font=font_banner)

    cx_a, cy_a = w - 46, banner_h + 44
    draw.ellipse([cx_a - 24, cy_a - 24, cx_a + 24, cy_a + 24], fill=(255, 255, 255), outline=(15, 23, 42), width=2)
    draw.line([(cx_a, cy_a + 14), (cx_a, cy_a - 14)], fill=(29, 78, 216), width=3)
    draw.polygon([(cx_a, cy_a - 17), (cx_a - 6, cy_a - 7), (cx_a + 6, cy_a - 7)], fill=(29, 78, 216))
    draw.text((cx_a - 9, cy_a + 5), 'UP', fill=(15, 23, 42), font=font_small)

    # 1. Draw non-highlighted context clusters in muted grey so global row/neighbor layout stays intact (E2-C!)
    hi_ids = {int(f['orig_id']) for f in highlight_finalists}
    if draw_bg_clusters and all_clusters:
        for bg in all_clusters:
            bg_id = int(bg.get('orig_id', bg.get('id', 0)))
            if bg_id in hi_ids or not bg.get('bbox') or len(bg['bbox']) != 6:
                continue
            c8 = _bbox_corners_3d(bg['bbox'])[:, :2] - origin[None, :]
            bpx, bpy = to_px(c8 @ right, c8 @ fwd)
            bx0, bx1 = int(np.min(bpx)), int(np.max(bpx))
            by0, by1 = int(np.min(bpy)), int(np.max(bpy))
            draw.rectangle([bx0, by0, bx1, by1], outline=(148, 163, 184), width=1)
            cx_b, cy_b = (bx0 + bx1) // 2, (by0 + by1) // 2
            if 6 < cx_b < w - 16 and banner_h + 6 < cy_b < banner_h + h - 12:
                draw.text((cx_b - 6, cy_b - 6), str(bg_id), fill=(100, 116, 139), font=font_small)

    # 2. Draw active anchors
    act_set = set(active_anchor_indices) if active_anchor_indices is not None else set(range(len(anchors_meta or [])))
    prim_idx = ref_frame.get('primary_anchor_idx')
    for ai, am in enumerate(anchors_meta or []):
        if ai not in act_set:
            continue
        bbox = am.get('bbox')
        if not bbox or len(bbox) != 6:
            continue
        c8 = _bbox_corners_3d(bbox)[:, :2] - origin[None, :]
        apx, apy = to_px(c8 @ right, c8 @ fwd)
        ax0, ax1 = int(np.min(apx)), int(np.max(apx))
        ay0, ay1 = int(np.min(apy)), int(np.max(apy))
        is_prim = (prim_idx is not None and ai == prim_idx)
        acol = (15, 118, 110) if is_prim else (71, 85, 105)
        _draw_dashed_rect(draw, ax0, ay0, ax1, ay1, acol, width=3 if is_prim else 2)
        albl = str(am.get('label', 'anchor'))[:14]
        draw.text((max(4, ax0), max(banner_h + 2, ay0 - 14)), f'[{albl}]', fill=acol, font=font_small)

    # 3. Draw highlighted finalists with PALETTE_8 (preserving Pass-1 slot_map if provided!)
    legend_parts = []
    for slot, fin in enumerate(highlight_finalists):
        oid = int(fin['orig_id'])
        c_slot = _slot_for_id(oid, slot, slot_map)
        color = PALETTE_8[c_slot % len(PALETTE_8)]
        cname = PALETTE_8_NAMES[c_slot % len(PALETTE_8_NAMES)]
        c8 = _bbox_corners_3d(fin['bbox'])[:, :2] - origin[None, :]
        fpx, fpy = to_px(c8 @ right, c8 @ fwd)
        x0, x1 = int(np.min(fpx)), int(np.max(fpx))
        y0, y1 = int(np.min(fpy)), int(np.max(fpy))
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=5)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        _draw_badge(draw, (x0 + x1) // 2, (y0 + y1) // 2, f'#{oid}', color, font_badge, w, banner_h + h)
        legend_parts.append(f'#{oid}={cname}')

    draw.rectangle([0, banner_h + h, w, total_h], fill=(241, 245, 249))
    draw.text((10, banner_h + h + 11), 'FOCUS: ' + '  '.join(legend_parts)[:105], fill=(15, 23, 42), font=font_small)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path, quality=92)
    return out_path


def render_wide_rgb_from_selection(
    wide_sel: Optional[Dict[str, Any]],
    finalists: Sequence[Dict[str, Any]],
    out_path: str,
    max_w: int = 768,
    img_cache: Optional[Dict[str, Image.Image]] = None,
    anchor_label: str = '',
    slot_map: Optional[Dict[int, int]] = None,
) -> Optional[str]:
    """Render PALETTE_8 wide real RGB context from a pre-selected camera dict."""
    if not wide_sel or not wide_sel.get('rgb_path') or not wide_sel.get('vis_boxes'):
        return None
    icache = img_cache if img_cache is not None else {}
    rgb_p = wide_sel['rgb_path']
    im = icache.get(rgb_p)
    if im is None:
        if not os.path.exists(rgb_p):
            return None
        im = Image.open(rgb_p).convert('RGB')
        if img_cache is not None and len(icache) < 64:
            icache[rgb_p] = im

    W0, H0 = im.size
    scale = min(1.0, float(max_w) / max(float(W0), 1.0))
    W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
    im_rs = im.resize((W, H), Image.BILINEAR) if scale < 1.0 else im.copy()

    banner_h = 34
    canvas = Image.new('RGB', (W, H + banner_h), (15, 23, 42))
    canvas.paste(im_rs, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    font_b = _load_font(15)
    font_s = _load_font(12)

    vis_boxes = wide_sel['vis_boxes']
    shown = [
        f"#{int(finalists[s]['orig_id'])}={PALETTE_8_NAMES[_slot_for_id(int(finalists[s]['orig_id']), s, slot_map) % len(PALETTE_8_NAMES)]}"
        for s, _ in vis_boxes
    ]
    n_miss = len(finalists) - len(vis_boxes)
    miss_note = f' (+{n_miss} out-of-frame)' if n_miss > 0 else ''
    draw.text((10, 9), ('WIDE RGB: ' + ' '.join(shown) + miss_note)[:105], fill=(255, 255, 255), font=font_s)

    anc_box = wide_sel.get('anc_box')
    if anc_box is not None:
        ax0, ay0 = int(anc_box[0] * W), banner_h + int(anc_box[1] * H)
        ax1, ay1 = int(anc_box[2] * W), banner_h + int(anc_box[3] * H)
        _draw_dashed_rect(draw, ax0, ay0, ax1, ay1, (20, 184, 166), width=2)
        if anchor_label:
            draw.text((max(4, ax0 + 3), max(banner_h + 2, ay0 + 2)), f'[{anchor_label[:14]}]', fill=(20, 184, 166), font=font_s)

    for slot, (x0n, y0n, x1n, y1n) in vis_boxes:
        oid = int(finalists[slot]['orig_id'])
        c_slot = _slot_for_id(oid, slot, slot_map)
        color = PALETTE_8[c_slot % len(PALETTE_8)]
        x0, y0 = int(x0n * W), banner_h + int(y0n * H)
        x1, y1 = int(x1n * W), banner_h + int(y1n * H)
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=5)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        _draw_badge(draw, (x0 + x1) // 2, max(banner_h + 14, y0), f'#{oid}', color, font_b, W, H + banner_h)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, quality=92)
    return out_path


def render_rgb_strip_v3(
    finalists: Sequence[Dict[str, Any]],
    finalists_pts: Sequence[np.ndarray],
    scan_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    out_path: str,
    tile_w: int = 340,
    tile_h: int = 260,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Image.Image]] = None,
    pad_frac: float = 0.90,
    require_all: bool = False,
    rendered_ids: Optional[List[int]] = None,
    slot_map: Optional[Dict[int, int]] = None,
) -> Optional[str]:
    """Render 1-to-8 PALETTE_8 real RGB finalist crops in a clean 1-row or 2-row grid."""
    if not finalists or not scan_triples:
        return None
    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)
    dcache = dep_cache if dep_cache is not None else {}
    icache = img_cache if img_cache is not None else {}

    m = len(finalists)
    n_cols = min(m, 3 if m <= 6 else 4)
    n_rows = int(math.ceil(float(m) / float(max(n_cols, 1))))
    strip = Image.new('RGB', (tile_w * n_cols, tile_h * n_rows), (241, 245, 249))
    font_h = _load_font(13)
    n_ok = 0
    ok_ids: List[int] = []

    for slot, (fin, fpts) in enumerate(zip(finalists, finalists_pts)):
        oid = int(fin['orig_id'])
        c_slot = _slot_for_id(oid, slot, slot_map)
        color = PALETTE_8[c_slot % len(PALETTE_8)]
        cname = PALETTE_8_NAMES[c_slot % len(PALETTE_8_NAMES)]
        pts = np.asarray(fpts, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
            pts = _bbox_corners_3d(fin['bbox'])
        else:
            pts = pts[:, :3]
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts) > 256:
                pts = pts[::max(1, len(pts) // 256)]

        best_sc = -1.0
        best_frame = None
        best_uv = None
        for rgb_p, dep_p, T_d2w in scan_triples:
            if not rgb_p or not os.path.exists(rgb_p):
                continue
            dep_m = dcache.get(rgb_p)
            if dep_m is None and dep_p and os.path.exists(dep_p):
                import cv2
                d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
                if d_raw is not None:
                    dep_m = d_raw.astype(np.float32) / 1000.0
                    if dep_cache is not None and len(dcache) < 256:
                        dcache[rgb_p] = dep_m
            proj = _dual_project_points(pts, T_d2w, axis_inv, info, dep_m)
            vis = proj['visible']
            n_vis = int(np.sum(vis))
            if n_vis < 3:
                continue
            uu = proj['u_c'][vis] / max(cw_info, 1.0)
            vv = proj['v_c'][vis] / max(ch_info, 1.0)
            x0, x1 = float(np.clip(uu.min(), 0.0, 1.0)), float(np.clip(uu.max(), 0.0, 1.0))
            y0, y1 = float(np.clip(vv.min(), 0.0, 1.0)), float(np.clip(vv.max(), 0.0, 1.0))
            bw, bh = x1 - x0, y1 - y0
            if bw < 0.01 or bh < 0.01:
                continue
            margin = min(x0, y0, 1.0 - x1, 1.0 - y1)
            sc = float(n_vis) * (1.0 if margin >= 0.03 else 0.6) * (0.4 + min(0.6, math.sqrt(bw * bh)))
            if sc > best_sc:
                best_sc = sc
                best_frame = rgb_p
                best_uv = (x0, y0, x1, y1)

        if best_frame is None or best_uv is None:
            continue
        im = icache.get(best_frame)
        if im is None:
            im = Image.open(best_frame).convert('RGB')
            if img_cache is not None and len(icache) < 64:
                icache[best_frame] = im
        W, H = im.size
        x0n, y0n, x1n, y1n = best_uv
        cx = 0.5 * (x0n + x1n) * W
        cy = 0.5 * (y0n + y1n) * H
        bw_px = max(48.0, (x1n - x0n) * W)
        bh_px = max(48.0, (y1n - y0n) * H)
        cw_crop = min(float(W), max(bw_px * (1.0 + 2.0 * pad_frac), tile_w * 0.85))
        ch_crop = min(float(H), max(bh_px * (1.0 + 2.0 * pad_frac), tile_h * 0.85))
        # Match tile aspect ratio
        target_ar = float(tile_w) / float(max(tile_h - 24, 1))
        if cw_crop / max(ch_crop, 1.0) < target_ar:
            cw_crop = min(float(W), ch_crop * target_ar)
        else:
            ch_crop = min(float(H), cw_crop / target_ar)
        left = max(0, min(W - int(round(cw_crop)), int(round(cx - 0.5 * cw_crop))))
        top = max(0, min(H - int(round(ch_crop)), int(round(cy - 0.5 * ch_crop))))
        right_c = min(W, left + max(1, int(round(cw_crop))))
        bot_c = min(H, top + max(1, int(round(ch_crop))))
        crop = im.crop((left, top, right_c, bot_c)).resize((tile_w, tile_h - 24), Image.BILINEAR)

        tile = Image.new('RGB', (tile_w, tile_h), (248, 250, 252))
        tile.paste(crop, (0, 24))
        td = ImageDraw.Draw(tile)
        td.rectangle([0, 0, tile_w, 24], fill=color)
        td.text((8, 4), f'#{oid} ({cname})', fill=(255, 255, 255), font=font_h)
        # Draw projected target box inside crop
        sx = float(tile_w) / max(float(right_c - left), 1.0)
        sy = float(tile_h - 24) / max(float(bot_c - top), 1.0)
        bx0 = max(2, int(round((x0n * W - left) * sx)))
        by0 = 24 + max(2, int(round((y0n * H - top) * sy)))
        bx1 = min(tile_w - 3, int(round((x1n * W - left) * sx)))
        by1 = min(tile_h - 3, 24 + int(round((y1n * H - top) * sy)))
        if bx1 > bx0 + 4 and by1 > by0 + 4:
            td.rectangle([bx0, by0, bx1, by1], outline=(255, 255, 255), width=4)
            td.rectangle([bx0, by0, bx1, by1], outline=color, width=2)

        r_idx, c_idx = divmod(slot, n_cols)
        strip.paste(tile, (c_idx * tile_w, r_idx * tile_h))
        n_ok += 1
        ok_ids.append(oid)

    if rendered_ids is not None:
        rendered_ids[:] = ok_ids
    if n_ok == 0 or (require_all and n_ok < m):
        return None
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    strip.save(out_path, quality=92)
    return out_path


# ---------------------------------------------------------------------------
# E2-B & E2-C: Metric Table Formatter (Global Ordinal + Dual-Frame Coords)
# ---------------------------------------------------------------------------

def _aabb_surface_dist_3d(b1: Sequence[float], b2: Sequence[float]) -> float:
    """Exact 3D surface-to-surface Euclidean distance between two [cx,cy,cz,dx,dy,dz] AABBs (0.0 if touching)."""
    if not b1 or not b2 or len(b1) != 6 or len(b2) != 6:
        return 99.0
    gaps = []
    for k in range(3):
        c1, h1 = float(b1[k]), 0.5 * abs(float(b1[k + 3]))
        c2, h2 = float(b2[k]), 0.5 * abs(float(b2[k + 3]))
        g = max(0.0, abs(c1 - c2) - (h1 + h2))
        gaps.append(g)
    return float(math.sqrt(gaps[0] * gaps[0] + gaps[1] * gaps[1] + gaps[2] * gaps[2]))


def _format_multi_anchor_cell(
    fin_bbox: Sequence[float],
    anchors_meta: Optional[Sequence[Dict[str, Any]]],
    prim_anchor_idx: Optional[int],
    fallback_ad: Any,
    max_labels: int = 3,
    near_count_thresh_m: float = 1.8,
) -> str:
    """Summarize nearest surface distance per distinct anchor label (+ plural instance count within 1.8m)."""
    if not anchors_meta:
        return f'{float(fallback_ad):.2f}m' if fallback_ad is not None else '  -  '
    # Group anchor bboxes by cleaned label, putting primary anchor label first
    ordered_labels: List[str] = []
    by_label: Dict[str, List[List[float]]] = {}
    if prim_anchor_idx is not None and 0 <= int(prim_anchor_idx) < len(anchors_meta):
        plbl = str(anchors_meta[int(prim_anchor_idx)].get('label', '')).strip().lower()
        if plbl:
            ordered_labels.append(plbl)
    for am in anchors_meta:
        lbl = str(am.get('label', '')).strip().lower()
        bb = am.get('bbox')
        if not lbl or not bb or len(bb) != 6:
            continue
        if lbl not in by_label:
            by_label[lbl] = []
            if lbl not in ordered_labels:
                ordered_labels.append(lbl)
        by_label[lbl].append([float(x) for x in bb])
    parts: List[str] = []
    for lbl in ordered_labels:
        bbs = by_label.get(lbl)
        if not bbs:
            continue
        dists = [_aabb_surface_dist_3d(fin_bbox, ab) for ab in bbs]
        dmin = min(dists)
        n_near = sum(1 for d in dists if d <= float(near_count_thresh_m))
        cnt_tag = f'(x{n_near})' if (len(bbs) >= 2 and n_near >= 2) else ''
        parts.append(f'{lbl[:8]}:{dmin:.2f}m{cnt_tag}')
        if len(parts) >= int(max_labels):
            break
    if not parts:
        return f'{float(fallback_ad):.2f}m' if fallback_ad is not None else '  -  '
    return ','.join(parts)


def format_v3_metric_table(
    fg_result: Dict[str, Any],
    selected_finalists: Sequence[Dict[str, Any]],
    cues: Dict[str, Any],
    ref_frame: Dict[str, Any],
    dual_frame_diag: Optional[Dict[str, Any]] = None,
    slot_map: Optional[Dict[int, int]] = None,
    anchors_meta: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Format canonical 3D metric table with global L->R ordinal ranks, multi-anchor distances, & optional camera coords."""
    n_total = len(_extract_ranked_list(fg_result))
    has_cam = bool(dual_frame_diag and dual_frame_diag.get('has_wide_cam'))
    prim_idx = ref_frame.get('primary_anchor_idx')
    has_multi_anc = bool(anchors_meta and len(anchors_meta) >= 1)
    anc_hdr = 'AnchorsDist' if has_multi_anc else 'AncDist'
    lines: List[str] = []
    lines.append(f"Reference Frame: {ref_frame.get('mode', 'PROXIMITY_ONLY')} | {ref_frame.get('legend', '')}")
    if dual_frame_diag and dual_frame_diag.get('needs_frame_warning') and dual_frame_diag.get('warning_text'):
        lines.append(f"[!] {dual_frame_diag['warning_text']}")

    if has_cam:
        lines.append(
            f"ID  | Color   | FG   | Global_L->R | Canon(dx,dy)   | Cam(dx,dy,LR)     | {anc_hdr:<16s} | WxDxH(m)       | zMin | Views"
        )
    else:
        lines.append(
            f"ID  | Color   | FG   | Global_L->R | Canon(dx,dy)   | {anc_hdr:<16s} | WxDxH(m)       | zMin | Views"
        )

    cam_map = (dual_frame_diag or {}).get('cam_coords_by_id') or {}
    for slot, fin in enumerate(selected_finalists):
        oid = int(fin['orig_id'])
        c_slot = _slot_for_id(oid, slot, slot_map)
        cname = PALETTE_8_NAMES[c_slot % len(PALETTE_8_NAMES)]
        sc = float(fin.get('total_score', 0.0))
        glr = fin.get('global_lr_rank', fin.get('lr_rank', '-'))
        dx = float(fin.get('dx', 0.0))
        dy = float(fin.get('dy', 0.0))
        bb = fin.get('bbox') or [0, 0, 0, 0, 0, 0]
        ad_str = _format_multi_anchor_cell(bb, anchors_meta, prim_idx, fin.get('anchor_dist'))
        wxh = f'{bb[3]:.2f}x{bb[4]:.2f}x{bb[5]:.2f}'
        zmin = float(bb[2] - 0.5 * bb[5])
        nv = int(fin.get('n_views', 0))
        if has_cam and oid in cam_map:
            cm = cam_map[oid]
            c_str = f"({cm['cam_dx']:+.2f},{cm['cam_dy']:+.2f} #{cm['cam_lr_rank']})"
            lines.append(
                f"#{oid:<2d} | {cname:<7s} | {sc:+.2f} | #{glr}/{n_total:<2d}     | ({dx:+.2f},{dy:+.2f}) | {c_str:<17s} | {ad_str:<16s} | {wxh:<14s} | {zmin:+.2f} | {nv}"
            )
        else:
            lines.append(
                f"#{oid:<2d} | {cname:<7s} | {sc:+.2f} | #{glr}/{n_total:<2d}     | ({dx:+.2f},{dy:+.2f}) | {ad_str:<16s} | {wxh:<14s} | {zmin:+.2f} | {nv}"
            )
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# E2-C: Selective Anti-Flip Pass-2 Gate & Context-Preserving Prompt
# ---------------------------------------------------------------------------

def build_v3_pass1_prompt(
    description: str,
    target_cls: str,
    metric_table: str,
    finalist_ids: Sequence[int],
    slot_map: Optional[Dict[int, int]] = None,
    has_cropped_gallery: bool = True,
    has_wide_rgb: bool = False,
    dual_frame_diag: Optional[Dict[str, Any]] = None,
) -> str:
    """PALETTE_8-aligned Pass-1 prompt (fixes A1 Top-7 color wrap-around + adds E2-B dual-frame guidance)."""
    id_list_str = ', '.join(f'#{int(i)}' for i in finalist_ids)
    color_map_str = ', '.join(
        f'#{int(cid)}={PALETTE_8_NAMES[_slot_for_id(int(cid), slot, slot_map) % len(PALETTE_8_NAMES)]}'
        for slot, cid in enumerate(finalist_ids)
    )
    img2_note = (
        '- Image 2: Wide-angle real RGB room photo showing co-visible finalists in their true surroundings using the EXACT SAME #ID and colors.\n'
        if has_wide_rgb else ''
    )
    img3_note = (
        f'- Image {3 if has_wide_rgb else 2}: Cropped close-up real RGB photos for ONLY these finalists (match strictly by top-left #ID and outer frame color).\n'
        if has_cropped_gallery else ''
    )
    frame_note = ''
    if dual_frame_diag and dual_frame_diag.get('needs_frame_warning') and dual_frame_diag.get('warning_text'):
        frame_note = f"\nIMPORTANT {dual_frame_diag['warning_text']}\n"
    cam_col_hint = (
        ' Both Canonical BEV Canon(dx,dy) and Real-Camera Cam(dx,dy,#LR) coordinates are listed.'
        if (dual_frame_diag and dual_frame_diag.get('has_wide_cam')) else ''
    )
    return (
        f'You are grounding a 3D indoor object from multi-view RGB-D reconstructions.\n'
        f'Query: "{description}"\n'
        f'Target class: {target_cls}\n'
        f'Valid candidate IDs (original cluster IDs): [{id_list_str}] ({color_map_str})\n\n'
        f'Visual inputs:\n'
        f'- Image 1: Canonical Reference-Frame BEV map (UP = forward; non-finalist room neighbors appear as faint grey numbered boxes for global row/order context).\n'
        f'{img2_note}'
        f'{img3_note}'
        f'{frame_note}\n'
        f'Exact 3D spatial metrics ({cam_col_hint.strip() or "precomputed in canonical reference frame"}):\n'
        f'{metric_table}\n\n'
        f'Instructions:\n'
        f'1. First inspect real RGB appearance (color, material, completeness, pushed-in/pushed-out state, surrounding objects) and compare ALL finalists.\n'
        f'2. Next verify spatial/ordinal relations (anchor surface distance, left/right, between, Global_L->R row order) using BOTH the wide RGB/BEV and the exact 3D metric table.\n'
        f'3. Choose the SINGLE best candidate ID from [{id_list_str}]. Be honest in attr_verdict, rel_verdict, and confidence.\n'
        f'4. Output ONLY a single valid JSON object with NO markdown fences (write visual_check and spatial_check BEFORE pick):\n'
        f'{{"visual_check": "<under 18 words>", "spatial_check": "<under 18 words>", "pick": <integer ID from {list(map(int, finalist_ids))}>, "runner_up": <2nd-best integer ID from {list(map(int, finalist_ids))} or null>, "confidence": "high|medium|low", "attr_verdict": "match|uncertain|mismatch", "rel_verdict": "match|uncertain|mismatch"}}'
    )


def should_trigger_pass2_gated(
    p1_pick: Optional[int],
    p1_parsed: Dict[str, Any],
    fg_result: Dict[str, Any],
    cues: Dict[str, Any],
    n_clusters: int,
    finalist_ids: Sequence[int],
    dual_frame_diag: Optional[Dict[str, Any]] = None,
    margin_thresh: float = 0.15,
    dense_top3_thresh: int = 8,
) -> Tuple[bool, str, List[int]]:
    """Selective Pass-2 trigger gate + contender selection (2-way or dense 3-way).

    Returns (should_run, reason, contenders_ids) where contenders_ids[0] is always p1_pick.
    Prevents destructive Pass-2 flips on already clear high-confidence Pass-1 matches.
    """
    fids = [int(x) for x in finalist_ids]
    if p1_pick is None or int(p1_pick) not in fids or len(fids) < 2:
        return False, 'insufficient_finalists', []

    p1 = int(p1_pick)
    attr_v = str(p1_parsed.get('attr_verdict', 'match')).lower()
    rel_v = str(p1_parsed.get('rel_verdict', 'match')).lower()
    conf_v = str(p1_parsed.get('confidence', 'high')).lower()
    vlm_ru = p1_parsed.get('runner_up')
    has_vlm_ru = (isinstance(vlm_ru, int) and not isinstance(vlm_ru, bool) and vlm_ru in fids and vlm_ru != p1)
    margin = float(fg_result.get('margin_top1_top2', 0.0))
    frame_warn = bool(dual_frame_diag and dual_frame_diag.get('needs_frame_warning'))
    has_dir_or_ord = bool(cues.get('directions') or cues.get('ordinals') or cues.get('between'))

    # Build ordered unique contender list: [p1_pick, vlm_runner_up?, fg_top_others...]
    contenders: List[int] = [p1]
    if has_vlm_ru:
        contenders.append(int(vlm_ru))
    for fid in fids:
        if fid not in contenders:
            contenders.append(fid)

    max_k = 3 if (int(n_clusters) >= int(dense_top3_thresh) and len(contenders) >= 3) else 2
    contenders = contenders[:max_k]

    # Gate decision (do NOT trigger on standalone vlm_runner_up, which VLM fills on ~97% of queries!)
    reasons: List[str] = []
    if attr_v != 'match' or rel_v != 'match':
        reasons.append(f'verdict_{attr_v}_{rel_v}')
    if conf_v == 'low':
        reasons.append('low_p1_confidence')
    elif conf_v == 'medium':
        reasons.append('med_p1_confidence')
    if margin < float(margin_thresh):
        reasons.append(f'low_margin_{margin:.2f}')
    if frame_warn and has_dir_or_ord:
        reasons.append('frame_disagreement_dir')
    if p1 != fids[0]:
        reasons.append('p1_disagrees_fg_top1')

    if not reasons:
        return False, 'skip_high_conf_p1', contenders
    return True, '+'.join(reasons), contenders


def build_context_preserving_pass2_prompt(
    description: str,
    target_cls: str,
    p1_pick: int,
    p1_reason: str,
    contenders: Sequence[int],
    metric_table: str,
    ref_frame: Dict[str, Any],
    dual_frame_diag: Optional[Dict[str, Any]] = None,
    slot_map: Optional[Dict[int, int]] = None,
) -> str:
    """Context-preserving 2-way or 3-way Pass-2 verification prompt with anti-flip inertia & exact color map."""
    c_str = ', '.join(f'#{int(c)}' for c in contenders)
    color_str = ', '.join(
        f'#{int(c)}={PALETTE_8_NAMES[_slot_for_id(int(c), i, slot_map) % len(PALETTE_8_NAMES)]}'
        for i, c in enumerate(contenders)
    )
    warn_line = ''
    if dual_frame_diag and dual_frame_diag.get('needs_frame_warning') and dual_frame_diag.get('warning_text'):
        warn_line = f"\nIMPORTANT {dual_frame_diag['warning_text']}\n"
    return (
        f"TASK: Focused Verification for 3D target '{target_cls}'.\n"
        f"QUERY: \"{description}\"\n\n"
        f"CONTENDERS (original IDs, identical colors across ALL images): [{c_str}] ({color_str}).\n"
        f"PASS-1 PRELIMINARY CHOICE: #{int(p1_pick)} (reason: {str(p1_reason)[:140]})\n"
        f"{warn_line}\n"
        f"GLOBAL 3D METRIC TABLE (global room ordinal ranks preserved; grey boxes in BEV are the other candidates):\n"
        f"{metric_table}\n\n"
        f"ANTI-FLIP VERIFICATION RULES:\n"
        f"1. You are shown: (a) Context BEV with all room neighbors in grey and contenders highlighted, "
        f"(b) Wide real-camera room photo, and (c) High-res side-by-side crops of [{c_str}].\n"
        f"2. KEEP Pass-1 pick #{int(p1_pick)} UNLESS you find concrete contradicting visual appearance "
        f"or 3D spatial/ordinal evidence proving another contender in [{c_str}] matches the query strictly better.\n"
        f"3. Output STRICT JSON ONLY (reason BEFORE pick):\n"
        f"{{\"visual_diff\": \"<concise comparison of contenders>\", "
        f"\"spatial_check\": \"<check left/right/ordinal/anchor distance>\", "
        f"\"attr_verdict\": \"match|mismatch|uncertain\", "
        f"\"rel_verdict\": \"match|mismatch|uncertain\", "
        f"\"pick\": <integer ID from [{c_str}]>}}"
    )


# ---------------------------------------------------------------------------
# E2-D: Decoupled Post-Selection Dual-Extent VLM Selector (atomic vs complete)
# ---------------------------------------------------------------------------

def _get_dual_bboxes(locus: Dict[str, Any]) -> Tuple[Optional[List[float]], Optional[List[float]], str]:
    """Extract (atomic_bbox, complete_bbox, selected_extent) from native sparf_pool_v2 or flat keys."""
    exts = locus.get('extents')
    atom = locus.get('atomic_bbox')
    comp = locus.get('complete_bbox')
    sel = str(locus.get('extent_selected', 'atomic'))
    if isinstance(exts, dict):
        if atom is None:
            raw_a = exts.get('atomic')
            if isinstance(raw_a, (list, tuple)) and len(raw_a) == 6:
                atom = [float(x) for x in raw_a]
            elif isinstance(raw_a, dict) and raw_a.get('bbox'):
                atom = [float(x) for x in raw_a['bbox']]
        if comp is None:
            raw_c = exts.get('complete')
            if isinstance(raw_c, (list, tuple)) and len(raw_c) == 6:
                comp = [float(x) for x in raw_c]
            elif isinstance(raw_c, dict) and raw_c.get('bbox'):
                comp = [float(x) for x in raw_c['bbox']]
        if exts.get('selected'):
            sel = str(exts['selected'])
    return atom, comp, sel


def should_trigger_extent_selector(
    winner_locus: Dict[str, Any],
    iou_thresh: float = 0.85,
    min_vol_ratio: float = 0.28,
    max_vol_ratio: float = 3.50,
) -> Tuple[bool, Dict[str, Any]]:
    """Decide whether to invoke the decoupled atomic-vs-complete visual extent selector.

    Symmetric volume ratio bounds [0.28, 3.50] allow BOTH expanded complete boxes (vol_ratio > 1)
    AND outlier-trimmed tighter complete boxes (vol_ratio < 1, 8/9 of Dev-250 multiExt@0.5 opps).
    """
    atom, comp, _ = _get_dual_bboxes(winner_locus)
    if not atom or not comp or len(atom) != 6 or len(comp) != 6:
        return False, {'reason': 'missing_dual_bbox', 'iou': 1.0, 'vol_ratio': 1.0}
    iou = box_iou_3d(atom, comp)
    va = box_volume_3d(atom)
    vc = box_volume_3d(comp)
    vr = float(vc / max(va, 1e-6)) if va > 1e-6 else 1.0
    if iou >= float(iou_thresh):
        return False, {'reason': 'near_identical', 'iou': round(iou, 4), 'vol_ratio': round(vr, 3)}
    if vr < float(min_vol_ratio) or vr > float(max_vol_ratio):
        return False, {'reason': 'vol_ratio_out_of_bounds', 'iou': round(iou, 4), 'vol_ratio': round(vr, 3)}
    return True, {'reason': 'distinct_valid_dual_extent', 'iou': round(iou, 4), 'vol_ratio': round(vr, 3)}


def render_dual_extent_panel(
    winner_locus: Dict[str, Any],
    scan_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    out_path: str,
    tile_w: int = 440,
    tile_h: int = 360,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Image.Image]] = None,
) -> Optional[str]:
    """Render side-by-side Panel A (cyan=atomic) vs Panel B (magenta=complete) on winner's best RGB view."""
    atom, comp, _ = _get_dual_bboxes(winner_locus)
    if not atom or not comp or not scan_triples:
        return None
    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)
    dcache = dep_cache if dep_cache is not None else {}
    icache = img_cache if img_cache is not None else {}

    c_atom = _bbox_corners_3d(atom)
    c_comp = _bbox_corners_3d(comp)
    best_sc = -1.0
    best_frame = None
    best_a_uv = None
    best_c_uv = None

    for rgb_p, dep_p, T_d2w in scan_triples:
        if not rgb_p or not os.path.exists(rgb_p):
            continue
        dep_m = dcache.get(rgb_p)
        if dep_m is None and dep_p and os.path.exists(dep_p):
            import cv2
            d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
            if d_raw is not None:
                dep_m = d_raw.astype(np.float32) / 1000.0
                if dep_cache is not None and len(dcache) < 256:
                    dcache[rgb_p] = dep_m
        pa = _dual_project_points(c_atom, T_d2w, axis_inv, info, None)
        pc = _dual_project_points(c_comp, T_d2w, axis_inv, info, None)
        va, vc = pa['visible'], pc['visible']
        if int(np.sum(va)) < 4 or int(np.sum(vc)) < 4:
            continue
        au, av = pa['u_c'][va] / max(cw_info, 1.0), pa['v_c'][va] / max(ch_info, 1.0)
        cu, cv = pc['u_c'][vc] / max(cw_info, 1.0), pc['v_c'][vc] / max(ch_info, 1.0)
        a_uv = (float(np.clip(au.min(), 0, 1)), float(np.clip(av.min(), 0, 1)),
                float(np.clip(au.max(), 0, 1)), float(np.clip(av.max(), 0, 1)))
        c_uv = (float(np.clip(cu.min(), 0, 1)), float(np.clip(cv.min(), 0, 1)),
                float(np.clip(cu.max(), 0, 1)), float(np.clip(cv.max(), 0, 1)))
        bw, bh = c_uv[2] - c_uv[0], c_uv[3] - c_uv[1]
        if bw < 0.03 or bh < 0.03 or bw > 0.96 or bh > 0.96:
            continue
        margin = min(c_uv[0], c_uv[1], 1.0 - c_uv[2], 1.0 - c_uv[3])
        sc = math.sqrt(bw * bh) * (1.2 if margin >= 0.04 else 0.7)
        if sc > best_sc:
            best_sc = sc
            best_frame = rgb_p
            best_a_uv = a_uv
            best_c_uv = c_uv

    if best_frame is None or best_a_uv is None or best_c_uv is None:
        return None
    im = icache.get(best_frame)
    if im is None:
        im = Image.open(best_frame).convert('RGB')
        if img_cache is not None and len(icache) < 64:
            icache[best_frame] = im
    W, H = im.size
    ux0 = min(best_a_uv[0], best_c_uv[0]) * W
    uy0 = min(best_a_uv[1], best_c_uv[1]) * H
    ux1 = max(best_a_uv[2], best_c_uv[2]) * W
    uy1 = max(best_a_uv[3], best_c_uv[3]) * H
    pad_x = max(40.0, 0.35 * (ux1 - ux0))
    pad_y = max(40.0, 0.35 * (uy1 - uy0))
    left = max(0, int(round(ux0 - pad_x)))
    top = max(0, int(round(uy0 - pad_y)))
    right_c = min(W, int(round(ux1 + pad_x)))
    bot_c = min(H, int(round(uy1 + pad_y)))
    base_crop = im.crop((left, top, max(left + 1, right_c), max(top + 1, bot_c)))
    base_rs = base_crop.resize((tile_w, tile_h - 28), Image.BILINEAR)
    sx = float(tile_w) / max(float(right_c - left), 1.0)
    sy = float(tile_h - 28) / max(float(bot_c - top), 1.0)

    canvas = Image.new('RGB', (tile_w * 2, tile_h), (248, 250, 252))
    font_h = _load_font(13)
    specs = [
        (0, 'A: ATOMIC (tight box)', (6, 182, 212), best_a_uv, atom),
        (1, 'B: COMPLETE (full extent)', (219, 39, 119), best_c_uv, comp),
    ]
    for idx_p, title, col, uv, bb in specs:
        panel = Image.new('RGB', (tile_w, tile_h), (248, 250, 252))
        panel.paste(base_rs, (0, 28))
        d = ImageDraw.Draw(panel)
        d.rectangle([0, 0, tile_w, 28], fill=col)
        dim_s = f"{bb[3]:.2f}x{bb[4]:.2f}x{bb[5]:.2f}m"
        d.text((8, 6), f"{title}  [{dim_s}]", fill=(255, 255, 255), font=font_h)
        x0 = max(2, int(round((uv[0] * W - left) * sx)))
        y0 = 28 + max(2, int(round((uv[1] * H - top) * sy)))
        x1 = min(tile_w - 3, int(round((uv[2] * W - left) * sx)))
        y1 = min(tile_h - 3, 28 + int(round((uv[3] * H - top) * sy)))
        if x1 > x0 + 4 and y1 > y0 + 4:
            d.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=5)
            d.rectangle([x0, y0, x1, y1], outline=col, width=3)
        canvas.paste(panel, (idx_p * tile_w, 0))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, quality=92)
    return out_path


def parse_extent_response(text: str) -> Dict[str, Any]:
    """Strict parser for dual-extent VLM choice ('atomic' or 'complete'), stripping <think> tags (A6)."""
    raw = str(text or '').strip()
    cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.S | re.I).strip()
    m = re.search(r'\{[\s\S]*\}', cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                raw_ext = obj.get('extent')
                if not isinstance(raw_ext, str):
                    return {'extent': 'atomic', 'reason': f'non_string_extent:{type(raw_ext).__name__}', 'parse_mode': 'fallback'}
                ext = raw_ext.strip().lower()
                if ext in ('atomic', 'tight', 'a'):
                    return {'extent': 'atomic', 'reason': str(obj.get('reason', '')), 'parse_mode': 'json'}
                if ext in ('complete', 'full', 'extended', 'b'):
                    return {'extent': 'complete', 'reason': str(obj.get('reason', '')), 'parse_mode': 'json'}
                return {'extent': 'atomic', 'reason': f'invalid_json_extent:{ext}', 'parse_mode': 'fallback'}
        except Exception:
            pass
    return {'extent': 'atomic', 'reason': cleaned[:120], 'parse_mode': 'fallback'}


def build_dual_extent_prompt(target_cls: str, description: str, winner_locus: Dict[str, Any]) -> str:
    a, c, _ = _get_dual_bboxes(winner_locus)
    va = box_volume_3d(a)
    vc = box_volume_3d(c)
    a_role = 'WIDER box' if va > vc * 1.03 else ('TIGHTER box' if vc > va * 1.03 else 'box A')
    c_role = 'TIGHTER trimmed box' if va > vc * 1.03 else ('WIDER complete box' if vc > va * 1.03 else 'box B')
    return (
        f"TASK: Choose which 3D bounding box fits the WHOLE '{target_cls}' accurately (neither cutting off major parts nor spilling into adjacent walls/furniture/depth noise).\n"
        f"QUERY: \"{description}\"\n"
        f"Panel A (CYAN = atomic, {a_role}): {a[3]:.2f}x{a[4]:.2f}x{a[5]:.2f}m, z=[{a[2]-0.5*a[5]:.2f}, {a[2]+0.5*a[5]:.2f}]m\n"
        f"Panel B (MAGENTA = complete, {c_role}): {c[3]:.2f}x{c[4]:.2f}x{c[5]:.2f}m, z=[{c[2]-0.5*c[5]:.2f}, {c[2]+0.5*c[5]:.2f}]m\n"
        f"Compare how tightly and completely each projected box wraps the true '{target_cls}' in the RGB image. "
        f"Pick 'complete' if Panel B fits the object boundary strictly cleaner (removing stray noise/spillage OR recovering a cut-off part); otherwise pick 'atomic'.\n"
        f"Output STRICT JSON ONLY: {{\"reason\": \"<1 concise sentence>\", \"extent\": \"atomic|complete\"}}"
    )


# ---------------------------------------------------------------------------
# Unified Stage E-2 Adjudicator (Modular Flags E2-A / E2-B / E2-C / E2-D)
# ---------------------------------------------------------------------------

def adjudicate_sparf_v3_from_state(
    idx: int,
    desc: str,
    target_cls: str,
    pts_scene: np.ndarray,
    cols_scene: Optional[np.ndarray],
    loci: Sequence[Dict[str, Any]],
    fg: Dict[str, Any],
    cues: Dict[str, Any],
    ref_frame: Dict[str, Any],
    anchors_meta: Sequence[Dict[str, Any]],
    anchors_pts: Sequence[np.ndarray],
    active_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    out_img_dir: str,
    client: Any,
    enable_e2a: bool = True,
    enable_e2b: bool = True,
    enable_e2c: bool = True,
    enable_e2d: bool = True,
    top_m_base: int = 5,
    top_m_dense: int = 8,
    dense_n_thresh: int = 8,
    mmr_lambda: float = 0.10,
    nms_iou: float = 0.45,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Image.Image]] = None,
    tag: str = 'e2',
    stage_call_fn: Callable = _noop_stage,
) -> Dict[str, Any]:
    """Run modular Stage E-2 adjudication on a precomputed state (works identically online or on sparf_pool_v2)."""
    locus_by_id = {int(c.get('cand_id', c.get('id', c.get('orig_id', k + 1)))): c for k, c in enumerate(loci)}
    all_ranked = _extract_ranked_list(fg)
    act_anc_indices = fg.get('active_anchor_orig_indices', fg.get('active_anchor_indices'))

    # --- E2-A: Finalist selection ---
    if enable_e2a:
        finalists, mmr_meta = select_finalists_adaptive_mmr(
            fg,
            top_m_base=top_m_base,
            top_m_dense=top_m_dense,
            dense_n_thresh=dense_n_thresh,
            mmr_lambda=mmr_lambda,
            nms_iou=nms_iou,
        )
    else:
        finalists = _extract_default_finalists(fg)
        mmr_meta = {'top_m_used': len(finalists), 'mmr_active': False, 'mmr_added_ids': [], 'nms_suppressed_ids': []}

    finalist_ids = [int(f['orig_id']) for f in finalists]
    if not finalists:
        return {
            'status': 'no_finalists',
            'finalists': [],
            'pick': None,
            'pred_bbox': None,
            'p1_record': None,
            'p2_record': None,
            'extent_record': None,
            'mmr_meta': mmr_meta,
        }

    fin_pts = [_get_locus_pts(locus_by_id[int(f['orig_id'])]) for f in finalists]
    prim_a_idx = ref_frame.get('primary_anchor_idx')
    prim_a_pts = (
        anchors_pts[int(prim_a_idx)]
        if (prim_a_idx is not None and 0 <= int(prim_a_idx) < len(anchors_pts))
        else None
    )
    prim_a_lbl = (
        str(anchors_meta[int(prim_a_idx)].get('label', ''))
        if (prim_a_idx is not None and 0 <= int(prim_a_idx) < len(anchors_meta))
        else ''
    )

    # --- E2-B: Wide camera selection + Dual-Frame diagnostics ---
    wide_sel = select_wide_context_camera(
        finalists, fin_pts, active_triples, info, axis,
        dep_cache=dep_cache, anchor_pts_primary=prim_a_pts,
    )
    dual_diag = (
        compute_dual_frame_diagnostics(
            ref_frame, finalists, anchors_meta,
            wide_sel['T_d2w'] if wide_sel else None,
            axis, pts_scene=pts_scene,
        )
        if enable_e2b
        else {'has_wide_cam': False, 'frame_disagreement_deg': 0.0, 'needs_frame_warning': False, 'warning_text': '', 'cam_coords_by_id': {}}
    )

    # Immutable Pass-1 color slot map preserved across ALL Pass-1 & Pass-2 visuals/tables (fixes A2!)
    slot_map: Dict[int, int] = {int(fid): slot for slot, fid in enumerate(finalist_ids)}

    os.makedirs(out_img_dir, exist_ok=True)
    bev_path = os.path.join(out_img_dir, f'q{idx:03d}_{tag}_bev.jpg')
    strip_path = os.path.join(out_img_dir, f'q{idx:03d}_{tag}_strip.jpg')
    wide_path = os.path.join(out_img_dir, f'q{idx:03d}_{tag}_wide.jpg')

    render_canonical_bev_v3(
        pts_scene, cols_scene, finalists, anchors_meta, ref_frame, bev_path,
        active_anchor_indices=act_anc_indices,
        all_clusters=all_ranked,
        draw_bg_clusters=True,
        slot_map=slot_map,
    )
    rendered_p1: List[int] = []
    strip_ok = render_rgb_strip_v3(
        finalists, fin_pts, active_triples, info, axis, strip_path,
        dep_cache=dep_cache, img_cache=img_cache, rendered_ids=rendered_p1,
        slot_map=slot_map,
    )
    wide_ok = render_wide_rgb_from_selection(
        wide_sel, finalists, wide_path, img_cache=img_cache, anchor_label=prim_a_lbl,
        slot_map=slot_map,
    )

    metric_table = format_v3_metric_table(
        fg, finalists, cues, ref_frame,
        dual_frame_diag=dual_diag if enable_e2b else None,
        slot_map=slot_map,
        anchors_meta=anchors_meta,
    )
    prompt_p1 = build_v3_pass1_prompt(
        desc, target_cls, metric_table, finalist_ids,
        slot_map=slot_map,
        has_cropped_gallery=bool(strip_ok),
        has_wide_rgb=bool(wide_ok),
        dual_frame_diag=dual_diag if enable_e2b else None,
    )

    content_p1: List[Dict[str, Any]] = [
        {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{_encode_image_b64(bev_path)}'}},
    ]
    if wide_ok:
        content_p1.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{_encode_image_b64(wide_ok)}'}})
    if strip_ok:
        content_p1.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{_encode_image_b64(strip_ok)}'}})
    content_p1.append({'type': 'text', 'text': prompt_p1})

    p1_parsed = _call_vlm_with_thinking_fallback(client, content_p1, finalist_ids, stage_call_fn)
    p1_pick = p1_parsed.get('pick')
    if p1_pick is None or int(p1_pick) not in finalist_ids:
        p1_pick = finalist_ids[0]
    p1_pick = int(p1_pick)
    p1_record = {
        'pick': p1_pick,
        'runner_up': p1_parsed.get('runner_up'),
        'confidence': p1_parsed.get('confidence', 'medium'),
        'attr_verdict': p1_parsed.get('attr_verdict', 'match'),
        'rel_verdict': p1_parsed.get('rel_verdict', 'match'),
        'parse_mode': p1_parsed.get('parse_mode', 'unknown'),
        'why': str(p1_parsed.get('reason', ''))[:240],
        'rendered_ids': rendered_p1,
    }

    # --- E2-C: Selective Context-Preserving Pass-2 ---
    final_pick = p1_pick
    final_attr = p1_record['attr_verdict']
    final_rel = p1_record['rel_verdict']
    final_why = p1_record['why']
    p2_record: Optional[Dict[str, Any]] = None
    p2_gate_reason = 'disabled'

    if enable_e2c and len(finalists) >= 2:
        run_p2, p2_gate_reason, contenders = should_trigger_pass2_gated(
            p1_pick, p1_parsed, fg, cues, len(loci), finalist_ids,
            dual_frame_diag=dual_diag if enable_e2b else None,
        )
        if run_p2 and len(contenders) >= 2:
            fin_by_id = {int(f['orig_id']): f for f in finalists}
            p2_fins = [fin_by_id[cid] for cid in contenders if cid in fin_by_id]
            p2_pts = [_get_locus_pts(locus_by_id[cid]) for cid in contenders]
            p2_bev = os.path.join(out_img_dir, f'q{idx:03d}_{tag}_p2_bev.jpg')
            p2_strip = os.path.join(out_img_dir, f'q{idx:03d}_{tag}_p2_strip.jpg')

            render_canonical_bev_v3(
                pts_scene, cols_scene, p2_fins, anchors_meta, ref_frame, p2_bev,
                active_anchor_indices=act_anc_indices,
                all_clusters=all_ranked,
                draw_bg_clusters=True,
                banner_prefix='PASS-2 CONTEXT',
                slot_map=slot_map,
            )
            p2_rendered: List[int] = []
            p2_strip_ok = render_rgb_strip_v3(
                p2_fins, p2_pts, active_triples, info, axis, p2_strip,
                tile_w=440 if len(p2_fins) == 2 else 360,
                tile_h=340 if len(p2_fins) == 2 else 280,
                dep_cache=dep_cache, img_cache=img_cache,
                require_all=True, rendered_ids=p2_rendered,
                slot_map=slot_map,
            )
            if p2_strip_ok:
                p2_table = format_v3_metric_table(
                    fg, p2_fins, cues, ref_frame,
                    dual_frame_diag=dual_diag if enable_e2b else None,
                    slot_map=slot_map,
                    anchors_meta=anchors_meta,
                )
                p2_prompt = build_context_preserving_pass2_prompt(
                    desc, target_cls, p1_pick, p1_record['why'], contenders,
                    p2_table, ref_frame,
                    dual_frame_diag=dual_diag if enable_e2b else None,
                    slot_map=slot_map,
                )
                content_p2: List[Dict[str, Any]] = [
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{_encode_image_b64(p2_bev)}'}},
                ]
                if wide_ok:
                    content_p2.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{_encode_image_b64(wide_ok)}'}})
                content_p2.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{_encode_image_b64(p2_strip_ok)}'}})
                content_p2.append({'type': 'text', 'text': p2_prompt})

                p2_parsed = _call_vlm_with_thinking_fallback(client, content_p2, contenders, stage_call_fn)
                p2_pick = p2_parsed.get('pick')
                applied = (p2_pick is not None and int(p2_pick) in contenders)
                p2_record = {
                    'contenders': contenders,
                    'gate_reason': p2_gate_reason,
                    'pick': int(p2_pick) if applied else None,
                    'applied': bool(applied),
                    'flipped': bool(applied and int(p2_pick) != p1_pick),
                    'attr_verdict': p2_parsed.get('attr_verdict', final_attr),
                    'rel_verdict': p2_parsed.get('rel_verdict', final_rel),
                    'parse_mode': p2_parsed.get('parse_mode', 'unknown'),
                    'why': str(p2_parsed.get('reason', ''))[:240],
                    'rendered_ids': p2_rendered,
                }
                if applied:
                    final_pick = int(p2_pick)
                    final_attr = p2_record['attr_verdict']
                    final_rel = p2_record['rel_verdict']
                    final_why = f"[p2:{contenders}->{final_pick}] {p2_record['why']}"
            else:
                p2_record = {
                    'contenders': contenders,
                    'gate_reason': p2_gate_reason,
                    'pick': None,
                    'applied': False,
                    'skipped_reason': 'blank_panel_rejected',
                    'rendered_ids': p2_rendered,
                }

    # --- E2-D: Decoupled Post-Selection Dual-Extent VLM Selector (forces thinking=0, max_tokens=256: fixes A3!) ---
    winner_locus = locus_by_id[int(final_pick)]
    atom_bb, comp_bb, extent_selected = _get_dual_bboxes(winner_locus)
    pred_bbox = list(winner_locus['bbox'])
    extent_record: Optional[Dict[str, Any]] = None

    if enable_e2d:
        trig_ext, ext_meta = should_trigger_extent_selector(winner_locus)
        if trig_ext:
            ext_panel = os.path.join(out_img_dir, f'q{idx:03d}_{tag}_extent.jpg')
            ext_ok = render_dual_extent_panel(
                winner_locus, active_triples, info, axis, ext_panel,
                dep_cache=dep_cache, img_cache=img_cache,
            )
            if ext_ok:
                ext_prompt = build_dual_extent_prompt(target_cls, desc, winner_locus)
                content_ext = [
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{_encode_image_b64(ext_ok)}'}},
                    {'type': 'text', 'text': ext_prompt},
                ]
                saved_env = {
                    k: os.environ.get(k)
                    for k in ('TAB_THINKING', 'TAB_API_MAX_TOKENS', 'TAB_THINKING_BUDGET')
                }
                try:
                    os.environ['TAB_THINKING'] = '0'
                    os.environ['TAB_API_MAX_TOKENS'] = '256'
                    os.environ.pop('TAB_THINKING_BUDGET', None)
                    ext_raw = stage_call_fn(
                        'reason_api',
                        client.response,
                        [{'role': 'user', 'content': content_ext}],
                    )
                finally:
                    for k, v in saved_env.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                ext_parsed = parse_extent_response(ext_raw)
                chosen_ext = ext_parsed['extent']
                extent_selected = chosen_ext
                pred_bbox = list(comp_bb if (chosen_ext == 'complete' and comp_bb) else (atom_bb or winner_locus['bbox']))
                extent_record = {
                    'triggered': True,
                    'chosen': chosen_ext,
                    'prior_extent': str(_get_dual_bboxes(winner_locus)[2]),
                    'parse_mode': ext_parsed['parse_mode'],
                    'reason': ext_parsed['reason'][:200],
                    'meta': ext_meta,
                }
            else:
                extent_record = {'triggered': False, 'reason': 'panel_render_failed', 'meta': ext_meta}
        else:
            extent_record = {'triggered': False, 'reason': ext_meta.get('reason', 'skip'), 'meta': ext_meta}

    return {
        'status': 'ok',
        'finalists': finalist_ids,
        'pick': int(final_pick),
        'pass1_pick': int(p1_pick),
        'pass2_pick': p2_record['pick'] if (p2_record and p2_record.get('applied')) else None,
        'two_pass_used': bool(p2_record and p2_record.get('applied')),
        'p2_gate_reason': p2_gate_reason,
        'pred_bbox': pred_bbox,
        'extent_selected': extent_selected,
        'attr_verdict': final_attr,
        'rel_verdict': final_rel,
        'why': final_why,
        'p1_record': p1_record,
        'p2_record': p2_record,
        'extent_record': extent_record,
        'frame_disagreement_deg': dual_diag.get('frame_disagreement_deg', 0.0),
        'needs_frame_warning': bool(dual_diag.get('needs_frame_warning', False)),
        'mmr_meta': mmr_meta,
    }
