# -*- coding: utf-8 -*-
"""SPARF-3D Pillar III-B: Reference-Frame Aligned Canonical Visual Interface.

Pure numpy + PIL fast renderer (zero matplotlib scatter overhead/leaks):
  - PALETTE_5: 5 colorblind-safe high-contrast colors mapped 1-to-1 to Top-M (M<=5)
    finalists while PRESERVING original 1-based cluster IDs (#orig_id) everywhere.
  - render_canonical_bev: Rotates colored scene point cloud strictly so ref_frame['fwd_2d']
    points UP (12 o'clock), draws an explicit reference-frame banner, anchor dashed boxes,
    and Top-M finalist boxes + badges.
  - render_finalist_strip:
      * Offline Frozen-Pool mode: Renders a dedicated Z-buffered colored 3D oblique view
        for each finalist from a walkable interior camera clamped inside the room (with
        occlusion check & step-in fallback so even 1.8m bathrooms stay unoccluded!).
      * Online RGB mode (reserved for M2): Selects each finalist's optimal raw RGB frame.
  - crop_finalist_gallery: Deterministically crops ONLY the M finalist tiles from v6.3
    qXXX_gal.jpg (verifying exact (cols*200, rows*180+26) geometry) and repaints the
    outer border + top-left badge in PALETTE_5 + #<orig_id> for 1-to-1 alignment.
  - build_canonical_prompt / parse_canonical_response: Compact structured JSON output
    with strict ID validation (immune to numbers appearing in prose reasons).
"""
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 5 colorblind-safe high-contrast RGB tuples + names (zero modulo-8 collision!)
PALETTE_5: List[Tuple[int, int, int]] = [
    (214, 39, 40),    # Red
    (31, 119, 180),   # Blue
    (44, 160, 44),    # Green
    (230, 159, 0),    # Amber Gold
    (148, 103, 189),  # Purple
]
PALETTE_5_NAMES: List[str] = ['RED', 'BLUE', 'GREEN', 'GOLD', 'PURPLE']


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        r'C:\Windows\Fonts\arialbd.ttf',
        r'C:\Windows\Fonts\segoeui.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _normalize_colors_u8(cols: Optional[np.ndarray], n_pts: int) -> np.ndarray:
    if cols is None or len(cols) != n_pts or n_pts == 0:
        return np.full((n_pts, 3), 155, dtype=np.uint8)
    arr = np.asarray(cols, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return np.full((n_pts, 3), 155, dtype=np.uint8)
    arr = arr[:, :3]
    if float(np.nanmax(arr)) <= 1.05:
        arr = arr * 255.0
    return np.clip(np.nan_to_num(arr, nan=150.0), 0.0, 255.0).astype(np.uint8)


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: Tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
) -> None:
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    for x in range(x0, x1, dash * 2):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=width)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=width)
    for y in range(y0, y1, dash * 2):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=width)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=width)


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    text: str,
    color: Tuple[int, int, int],
    font: ImageFont.ImageFont,
    img_w: int,
    img_h: int,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 6, 3
    w, h = tw + 2 * pad_x, th + 2 * pad_y
    x0 = max(2, min(img_w - w - 2, int(cx - w // 2)))
    y0 = max(2, min(img_h - h - 2, int(cy - h // 2)))
    draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=5, fill=color, outline=(255, 255, 255), width=2)
    draw.text((x0 + pad_x, y0 + pad_y - 1), text, fill=(255, 255, 255), font=font)


def _bbox_corners_3d(bbox: Sequence[float]) -> np.ndarray:
    b = np.asarray(bbox, dtype=np.float64).reshape(6)
    c, h = b[:3], 0.5 * np.maximum(b[3:], 1e-3)
    signs = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1],  [1, -1, 1],  [1, 1, 1],  [-1, 1, 1],
    ], dtype=np.float64)
    return c[None, :] + signs * h[None, :]


BBOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def render_canonical_bev(
    pts_scene: np.ndarray,
    cols_scene: Optional[np.ndarray],
    finalists: Sequence[Dict[str, Any]],
    anchors_meta: Sequence[Dict[str, Any]],
    ref_frame: Dict[str, Any],
    out_path: str,
    canvas_size: int = 720,
    active_anchor_indices: Optional[Sequence[int]] = None,
) -> str:
    """Render Reference-Frame Aligned Canonical BEV (fwd_2d strictly UP, 5 distinct colors, original IDs)."""
    banner_h = 44
    footer_h = 34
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
    cols_u8 = _normalize_colors_u8(cols_scene[finite] if (cols_scene is not None and len(cols_scene) == len(finite)) else cols_scene, len(pts))

    # Subsample scene for crisp fast rendering (~30k points max)
    if len(pts) > 30000:
        step = max(1, len(pts) // 30000)
        pts = pts[::step]
        cols_u8 = cols_u8[::step]

    # Drop ceiling (>88th Z percentile if room is tall) so furniture inside room stays visible from above
    if len(pts) >= 50:
        z_hi = float(np.percentile(pts[:, 2], 88.0))
        z_lo = float(np.percentile(pts[:, 2], 2.0))
        if z_hi - z_lo > 1.8:
            keep = pts[:, 2] <= (z_lo + 2.15)
            if np.sum(keep) >= 50:
                pts = pts[keep]
                cols_u8 = cols_u8[keep]

    # Project into canonical (u = right, v = fwd) coordinates
    rel = pts[:, :2] - origin[None, :]
    u = rel @ right
    v = rel @ fwd

    # Include finalist corners in bounds so nothing clips
    all_u, all_v = [u], [v]
    for fin in finalists:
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

    # Sort points bottom-to-top (painter's algorithm by Z) so furniture sits over floor
    z_order = np.argsort(pts[:, 2])
    px_all, py_all = to_px(u[z_order], v[z_order])
    cols_ord = cols_u8[z_order]

    arr_img = np.asarray(img).copy()
    valid = (px_all >= 1) & (px_all < w - 1) & (py_all >= banner_h + 1) & (py_all < banner_h + h - 1)
    vx, vy, vc = px_all[valid], py_all[valid], cols_ord[valid]
    # 2x2 pixel splat for solid readable BEV
    for dx in (0, 1):
        for dy in (0, 1):
            arr_img[vy + dy, vx + dx] = vc
    img = Image.fromarray(arr_img)
    draw = ImageDraw.Draw(img)

    font_banner = _load_font(14)
    font_badge = _load_font(16)
    font_small = _load_font(12)

    # Top Reference-Frame Banner
    draw.rectangle([0, 0, w, banner_h], fill=(15, 23, 42))
    banner_txt = str(ref_frame.get('legend') or 'CANONICAL REFERENCE-FRAME BEV (UP = FORWARD)')
    draw.text((12, 12), banner_txt[:92], fill=(255, 255, 255), font=font_banner)

    # Compass arrow in top-right of BEV area
    cx_a, cy_a = w - 46, banner_h + 44
    draw.ellipse([cx_a - 24, cy_a - 24, cx_a + 24, cy_a + 24], fill=(255, 255, 255), outline=(15, 23, 42), width=2)
    draw.line([(cx_a, cy_a + 14), (cx_a, cy_a - 14)], fill=(29, 78, 216), width=3)
    draw.polygon([(cx_a, cy_a - 17), (cx_a - 6, cy_a - 7), (cx_a + 6, cy_a - 7)], fill=(29, 78, 216))
    draw.text((cx_a - 9, cy_a + 5), 'UP', fill=(15, 23, 42), font=font_small)

    # Draw active anchors (dashed cyan/teal boxes)
    act_set = set(active_anchor_indices) if active_anchor_indices is not None else set(range(len(anchors_meta or [])))
    prim_idx = ref_frame.get('primary_anchor_idx')
    for ai, am in enumerate(anchors_meta or []):
        if ai not in act_set:
            continue
        bbox = am.get('bbox')
        if not bbox or len(bbox) != 6:
            continue
        c8 = _bbox_corners_3d(bbox)[:, :2] - origin[None, :]
        au_i, av_i = c8 @ right, c8 @ fwd
        apx, apy = to_px(au_i, av_i)
        ax0, ax1 = int(np.min(apx)), int(np.max(apx))
        ay0, ay1 = int(np.min(apy)), int(np.max(apy))
        is_prim = (prim_idx is not None and ai == prim_idx)
        acol = (15, 118, 110) if is_prim else (71, 85, 105)
        _draw_dashed_rect(draw, ax0, ay0, ax1, ay1, acol, width=3 if is_prim else 2)
        albl = str(am.get('label', 'anchor'))[:14]
        draw.text((max(4, ax0), max(banner_h + 2, ay0 - 15)), f'[{albl}]', fill=acol, font=font_small)

    # Draw Top-M Finalists with PALETTE_5 + original 1-based cluster IDs!
    legend_parts = []
    for slot, fin in enumerate(finalists):
        color = PALETTE_5[slot % len(PALETTE_5)]
        cname = PALETTE_5_NAMES[slot % len(PALETTE_5_NAMES)]
        oid = int(fin['orig_id'])
        c8 = _bbox_corners_3d(fin['bbox'])[:, :2] - origin[None, :]
        fu, fv = c8 @ right, c8 @ fwd
        fpx, fpy = to_px(fu, fv)
        x0, x1 = int(np.min(fpx)), int(np.max(fpx))
        y0, y1 = int(np.min(fpy)), int(np.max(fpy))
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=5)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        _draw_badge(draw, (x0 + x1) // 2, (y0 + y1) // 2, f'#{oid}', color, font_badge, w, banner_h + h)
        legend_parts.append(f'#{oid}={cname}')

    # Footer color legend strip
    draw.rectangle([0, banner_h + h, w, total_h], fill=(241, 245, 249))
    draw.text((12, banner_h + h + 9), 'FINALISTS (ORIGINAL IDs): ' + '   '.join(legend_parts), fill=(15, 23, 42), font=font_small)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path, quality=92)
    return out_path


def _project_points_pinhole(
    pts: np.ndarray,
    cam_pos: np.ndarray,
    target_pos: np.ndarray,
    w: int,
    h: int,
    fov_deg: float = 60.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D world points into a virtual pinhole camera looking from cam_pos -> target_pos."""
    fwd = target_pos - cam_pos
    n_f = float(np.linalg.norm(fwd))
    if n_f < 1e-5:
        fwd = np.array([0.0, 1.0, -0.3], dtype=np.float64)
        n_f = float(np.linalg.norm(fwd))
    fwd = fwd / n_f
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_world)
    if float(np.linalg.norm(right)) < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / float(np.linalg.norm(right))
    up = np.cross(right, fwd)

    rel = pts - cam_pos[None, :]
    x_c = rel @ right
    y_c = -(rel @ up)  # Image y points downward
    z_c = rel @ fwd

    f = 0.5 * w / math.tan(math.radians(fov_deg) * 0.5)
    with np.errstate(divide='ignore', invalid='ignore'):
        u = f * (x_c / z_c) + 0.5 * w
        v = f * (y_c / z_c) + 0.5 * h
    return u, v, z_c


def _render_single_finalist_oblique(
    pts_scene: np.ndarray,
    cols_u8: np.ndarray,
    fin: Dict[str, Any],
    fin_pts: np.ndarray,
    color: Tuple[int, int, int],
    anchors_meta: Sequence[Dict[str, Any]],
    ref_frame: Dict[str, Any],
    tile_w: int = 320,
    tile_h: int = 280,
) -> Tuple[Image.Image, int]:
    """Render 1 Z-buffered colored 3D oblique card from an interior-clamped camera with occlusion guard."""
    hdr_h = 30
    body_h = tile_h - hdr_h
    ctr = np.asarray(fin['bbox'][:3], dtype=np.float64)
    sz = np.maximum(np.asarray(fin['bbox'][3:], dtype=np.float64), 0.10)
    c_free = np.asarray(ref_frame['c_free_xy'], dtype=np.float64)
    lo_xy = np.asarray(ref_frame['room_lo_xy'], dtype=np.float64)
    hi_xy = np.asarray(ref_frame['room_hi_xy'], dtype=np.float64)

    # Interior clamping margins (stay strictly inside 8%-92% room interior so walls never block view!)
    span_xy = np.maximum(hi_xy - lo_xy, 0.6)
    in_lo = lo_xy + 0.08 * span_xy
    in_hi = hi_xy - 0.08 * span_xy

    dir_xy = c_free - ctr[:2]
    if float(np.linalg.norm(dir_xy)) < 0.15:
        dir_xy = -np.asarray(ref_frame['fwd_2d'], dtype=np.float64)
    dir_xy = dir_xy / max(float(np.linalg.norm(dir_xy)), 1e-6)

    # Try distances from ideal medium-shot down to close-up until finalist points are clearly unoccluded
    obj_diag = float(np.linalg.norm(sz))
    base_d = max(1.35, min(2.35, 1.35 * obj_diag + 0.85))
    cand_dists = [base_d, max(0.95, base_d * 0.68), 0.70]

    # Pre-filter scene points to local 3.8m neighborhood around finalist for speed
    if len(pts_scene) > 0:
        d_loc = np.linalg.norm(pts_scene[:, :2] - ctr[:2][None, :], axis=1)
        loc_mask = d_loc <= 4.0
        pts_loc = pts_scene[loc_mask]
        cols_loc = cols_u8[loc_mask]
        if len(pts_loc) > 22000:
            st = max(1, len(pts_loc) // 22000)
            pts_loc = pts_loc[::st]
            cols_loc = cols_loc[::st]
    else:
        pts_loc = np.zeros((0, 3), dtype=np.float64)
        cols_loc = np.zeros((0, 3), dtype=np.uint8)

    fpts = np.asarray(fin_pts, dtype=np.float64)
    if fpts.ndim != 2 or fpts.shape[1] < 3 or len(fpts) == 0:
        fpts = _bbox_corners_3d(fin['bbox'])
    else:
        fpts = fpts[:, :3]
        fpts = fpts[np.isfinite(fpts).all(axis=1)]
        if len(fpts) > 1500:
            fpts = fpts[::max(1, len(fpts) // 1500)]

    best_render = None
    best_vis_px = -1
    best_cam_pos = None

    for dist in cand_dists:
        cam_xy = np.clip(ctr[:2] + dir_xy * dist, in_lo, in_hi)
        cam_z = float(ctr[2] + max(0.65, 0.55 * sz[2]) + 0.15 * dist)
        cam_pos = np.array([cam_xy[0], cam_xy[1], cam_z], dtype=np.float64)

        # Render Z-buffer of local scene + finalist points (finalist gets slight foreground tie-break)
        zbuf = np.full((body_h, tile_w), np.inf, dtype=np.float32)
        rgb = np.full((body_h, tile_w, 3), 245, dtype=np.uint8)

        if len(pts_loc) > 0:
            us, vs, zs = _project_points_pinhole(pts_loc, cam_pos, ctr, tile_w, body_h, fov_deg=62.0)
            m = (zs > 0.30) & np.isfinite(us) & np.isfinite(vs)
            ui = np.round(us[m]).astype(np.int32)
            vi = np.round(vs[m]).astype(np.int32)
            zv = zs[m].astype(np.float32)
            cv = cols_loc[m]
            inb = (ui >= 1) & (ui < tile_w - 1) & (vi >= 1) & (vi < body_h - 1)
            ui, vi, zv, cv = ui[inb], vi[inb], zv[inb], cv[inb]
            # Sort back-to-front so closer points overwrite farther points cleanly
            ord_s = np.argsort(-zv)
            ui, vi, zv, cv = ui[ord_s], vi[ord_s], zv[ord_s], cv[ord_s]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if abs(dx) + abs(dy) <= 1:
                        zbuf[vi + dy, ui + dx] = np.minimum(zbuf[vi + dy, ui + dx], zv)
                        rgb[vi + dy, ui + dx] = cv

        # Check finalist unoccluded pixel count & softly tint finalist points for instant visual pop
        uf, vf, zf = _project_points_pinhole(fpts, cam_pos, ctr, tile_w, body_h, fov_deg=62.0)
        mf = (zf > 0.25) & np.isfinite(uf) & np.isfinite(vf)
        ufi = np.round(uf[mf]).astype(np.int32)
        vfi = np.round(vf[mf]).astype(np.int32)
        zfv = zf[mf].astype(np.float32)
        inbf = (ufi >= 1) & (ufi < tile_w - 1) & (vfi >= 1) & (vfi < body_h - 1)
        ufi, vfi, zfv = ufi[inbf], vfi[inbf], zfv[inbf]
        vis_mask = zfv <= (zbuf[vfi, ufi] + 0.14)
        vis_px = int(np.sum(vis_mask))

        # Tint visible finalist pixels slightly with PALETTE_5 color (35% blend) while keeping original texture!
        if vis_px > 0:
            v_u, v_v = ufi[vis_mask], vfi[vis_mask]
            col_arr = np.asarray(color, dtype=np.float32)
            for dx in (0, 1):
                for dy in (0, 1):
                    orig_px = rgb[v_v + dy, v_u + dx].astype(np.float32)
                    rgb[v_v + dy, v_u + dx] = np.clip(0.62 * orig_px + 0.38 * col_arr, 0, 255).astype(np.uint8)

        if vis_px > best_vis_px:
            best_vis_px = vis_px
            best_render = rgb
            best_cam_pos = cam_pos
        if vis_px >= 35:
            break

    tile = Image.new('RGB', (tile_w, tile_h), (255, 255, 255))
    body_img = Image.fromarray(best_render)
    draw_b = ImageDraw.Draw(body_img)

    # Project 3D bounding box wireframe of finalist onto body_img
    c8 = _bbox_corners_3d(fin['bbox'])
    uc, vc, zc = _project_points_pinhole(c8, best_cam_pos, ctr, tile_w, body_h, fov_deg=62.0)
    for i0, i1 in BBOX_EDGES:
        if zc[i0] > 0.20 and zc[i1] > 0.20 and np.isfinite([uc[i0], vc[i0], uc[i1], vc[i1]]).all():
            draw_b.line([(float(uc[i0]), float(vc[i0])), (float(uc[i1]), float(vc[i1]))], fill=color, width=2)

    tile.paste(body_img, (0, hdr_h))
    draw_t = ImageDraw.Draw(tile)
    font_hdr = _load_font(14)
    draw_t.rectangle([0, 0, tile_w, hdr_h], fill=color)
    oid = int(fin['orig_id'])
    dist_txt = f"d={fin['primary_anchor_dist_m']:.1f}m" if fin.get('primary_anchor_dist_m') is not None else ''
    draw_t.text((8, 6), f"#{oid}  {dist_txt}  fg={fin['score']:.2f}", fill=(255, 255, 255), font=font_hdr)
    draw_t.rectangle([0, 0, tile_w - 1, tile_h - 1], outline=color, width=3)
    return tile, max(best_vis_px, 1 if np.any(zc > 0.20) else 0)


def render_finalist_strip(
    pts_scene: np.ndarray,
    cols_scene: Optional[np.ndarray],
    finalists: Sequence[Dict[str, Any]],
    finalists_pts: Sequence[np.ndarray],
    anchors_meta: Sequence[Dict[str, Any]],
    ref_frame: Dict[str, Any],
    out_path: str,
    tile_w: int = 300,
    tile_h: int = 260,
    raw_frames: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[int, int]]:
    """Render 1xM dedicated 100%-visible finalist multi-view strip (offline 3D oblique or M2 raw RGB)."""
    _ = raw_frames  # Online raw RGB frame hook reserved for Milestone 2
    n = len(finalists)
    if n == 0:
        img = Image.new('RGB', (tile_w, tile_h), (248, 250, 252))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        img.save(out_path, quality=90)
        return out_path, {}

    pts = np.asarray(pts_scene, dtype=np.float64)
    if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
        pts = pts[:, :3]
        fin_m = np.isfinite(pts).all(axis=1)
        pts = pts[fin_m]
        cols_u8 = _normalize_colors_u8(cols_scene[fin_m] if (cols_scene is not None and len(cols_scene) == len(fin_m)) else cols_scene, len(pts))
    else:
        pts = np.zeros((0, 3), dtype=np.float64)
        cols_u8 = np.zeros((0, 3), dtype=np.uint8)

    gap = 6
    strip = Image.new('RGB', (n * tile_w + (n - 1) * gap, tile_h), (241, 245, 249))
    vis_counts: Dict[int, int] = {}
    for slot, (fin, fpts) in enumerate(zip(finalists, finalists_pts)):
        color = PALETTE_5[slot % len(PALETTE_5)]
        tile, vpx = _render_single_finalist_oblique(
            pts, cols_u8, fin, fpts, color, anchors_meta, ref_frame, tile_w=tile_w, tile_h=tile_h
        )
        strip.paste(tile, (slot * (tile_w + gap), 0))
        vis_counts[int(fin['orig_id'])] = int(vpx)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    strip.save(out_path, quality=92)
    return out_path, vis_counts


def crop_finalist_gallery(
    gal_img_path: Optional[str],
    n_total_clusters: int,
    finalist_ids: Sequence[int],
    out_path: str,
) -> Optional[str]:
    """Deterministically crop ONLY the M finalist tiles from v6.3 qXXX_gal.jpg and repaint PALETTE_5 badges.

    Verified grid layout from e2e_harness_eval.py:530-605:
      cols = 4 if n_total >= 4 else n_total
      rows = ceil(n_total / cols)
      cell_w = 200, cell_h = 180, top_header = 26
    Returns None cleanly if gal_img is missing or geometry does not match (never passes unaligned gallery!).
    """
    if not gal_img_path or not os.path.exists(gal_img_path) or n_total_clusters <= 0 or not finalist_ids:
        return None
    cols = 4 if n_total_clusters >= 4 else n_total_clusters
    rows = int(math.ceil(n_total_clusters / float(cols)))
    cell_w, cell_h, hdr_h = 200, 180, 26
    exp_w, exp_h = cols * cell_w, rows * cell_h + hdr_h

    try:
        gal = Image.open(gal_img_path).convert('RGB')
    except Exception:
        return None
    if gal.size != (exp_w, exp_h):
        return None

    m = len(finalist_ids)
    gap = 6
    strip = Image.new('RGB', (m * cell_w + (m - 1) * gap, cell_h), (241, 245, 249))
    font_b = _load_font(16)

    for slot, oid in enumerate(finalist_ids):
        idx0 = int(oid) - 1
        if not (0 <= idx0 < n_total_clusters):
            return None
        r, c = divmod(idx0, cols)
        x0, y0 = c * cell_w, r * cell_h + hdr_h
        tile = gal.crop((x0, y0, x0 + cell_w, y0 + cell_h))
        draw = ImageDraw.Draw(tile)
        color = PALETTE_5[slot % len(PALETTE_5)]
        # Overpaint old yellow badge region (2, 2, 48, 32) and outer 4px border with PALETTE_5 + #<orig_id>
        draw.rectangle([0, 0, cell_w - 1, cell_h - 1], outline=color, width=4)
        lbl = f'#{int(oid)}'
        tb = draw.textbbox((0, 0), lbl, font=font_b)
        bw = max(46, (tb[2] - tb[0]) + 14)
        draw.rectangle([3, 3, 3 + bw, 31], fill=color, outline=(255, 255, 255), width=2)
        draw.text((10, 7), lbl, fill=(255, 255, 255), font=font_b)
        strip.paste(tile, (slot * (cell_w + gap), 0))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    strip.save(out_path, quality=92)
    return out_path


def render_online_rgb_finalist_strip(
    finalists: Sequence[Dict[str, Any]],
    finalists_pts: Sequence[np.ndarray],
    scan_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    out_path: str,
    tile_w: int = 360,
    tile_h: int = 280,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Image.Image]] = None,
    anchor_pts_primary: Optional[np.ndarray] = None,
    pad_frac: float = 0.95,
    rendered_ids: Optional[List[int]] = None,
    require_all: bool = False,
) -> Optional[str]:
    """Online RGB mode (M4): crisp multi-row high-res grid of per-finalist optimal RGB views with rich context.

    Uses 2-row grid (cols=3 when M>=4) so every tile stays crisp 360x280 without downscale blur,
    and pads 95% around the object so neighboring desks/beds/lamps/chairs remain clearly visible!
    """
    if not finalists or not scan_triples:
        return None
    from agent.tools.sparf_superpoints import _dual_project_points

    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)
    dcache = dep_cache if dep_cache is not None else {}
    icache = img_cache if img_cache is not None else {}

    m = len(finalists)
    cols = 3 if m >= 4 else m
    rows = int(math.ceil(m / float(cols)))
    gap = 6
    strip = Image.new('RGB', (cols * tile_w + (cols - 1) * gap, rows * tile_h + (rows - 1) * gap), (241, 245, 249))
    font_b = _load_font(16)
    visible_ids = []

    anc_sub = None
    if anchor_pts_primary is not None and len(anchor_pts_primary) > 0:
        arr_a = np.asarray(anchor_pts_primary, dtype=np.float64)
        anc_sub = arr_a[::max(1, len(arr_a) // 32)]

    for slot, (fin, fpts) in enumerate(zip(finalists, finalists_pts)):
        oid = int(fin['orig_id'])
        color = PALETTE_5[slot % len(PALETTE_5)]
        pts = np.asarray(fpts, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
            pts = _bbox_corners_3d(fin['bbox'])
        else:
            pts = pts[:, :3]
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts) > 256:
                pts = pts[::max(1, len(pts) // 256)]

        best_score = -1.0
        best_frame = None
        best_box_norm = None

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
            uv_u = proj['u_c'][vis] / max(cw_info, 1.0)
            uv_v = proj['v_c'][vis] / max(ch_info, 1.0)
            x0, x1 = float(uv_u.min()), float(uv_u.max())
            y0, y1 = float(uv_v.min()), float(uv_v.max())
            margin = min(x0, y0, 1.0 - x1, 1.0 - y1)
            border_w = 1.0 if margin >= 0.03 else 0.55
            anc_bonus = 1.0
            if anc_sub is not None:
                pa = _dual_project_points(anc_sub, T_d2w, axis_inv, info, dep_m)
                if int(np.sum(pa['visible'])) >= 2:
                    anc_bonus = 1.35
            sc = (float(n_vis) ** 0.65) * border_w * anc_bonus
            if sc > best_score:
                best_score = sc
                best_frame = rgb_p
                best_box_norm = (x0, y0, x1, y1)

        tile = Image.new('RGB', (tile_w, tile_h), (24, 24, 28))
        if best_frame is not None and best_box_norm is not None:
            im = icache.get(best_frame)
            if im is None:
                im = Image.open(best_frame).convert('RGB')
                if img_cache is not None and len(icache) < 64:
                    icache[best_frame] = im
            W, H = im.size
            x0 = int(best_box_norm[0] * W)
            y0 = int(best_box_norm[1] * H)
            x1 = int(best_box_norm[2] * W)
            y1 = int(best_box_norm[3] * H)
            bw, bh = max(24, x1 - x0), max(24, y1 - y0)
            px, py = int(bw * float(pad_frac)) + 48, int(bh * float(pad_frac)) + 36
            cx0, cy0 = max(0, x0 - px), max(0, y0 - py)
            cx1, cy1 = min(W, x1 + px), min(H, y1 + py)
            crop = im.crop((cx0, cy0, cx1, cy1))
            cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
            scale = min((tile_w - 8) / cw, (tile_h - 8) / ch)
            nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
            crop_rs = crop.resize((nw, nh), Image.BILINEAR)
            if any(lo != hi for lo, hi in crop_rs.getextrema()):
                visible_ids.append(oid)
            dc = ImageDraw.Draw(crop_rs)
            dc.rectangle(
                [int((x0 - cx0) * scale), int((y0 - cy0) * scale), int((x1 - cx0) * scale), int((y1 - cy0) * scale)],
                outline=color, width=3,
            )
            tile.paste(crop_rs, ((tile_w - nw) // 2, (tile_h - nh) // 2))

        dt = ImageDraw.Draw(tile)
        dt.rectangle([0, 0, tile_w - 1, tile_h - 1], outline=color, width=4)
        lbl = f'#{oid} ({int(fin.get("n_frames", 1))}v)'
        tb = dt.textbbox((0, 0), lbl, font=font_b)
        bw_lbl = max(56, (tb[2] - tb[0]) + 14)
        dt.rectangle([3, 3, 3 + bw_lbl, 31], fill=color, outline=(255, 255, 255), width=2)
        dt.text((10, 7), lbl, fill=(255, 255, 255), font=font_b)
        r_idx, c_idx = divmod(slot, cols)
        strip.paste(tile, (c_idx * (tile_w + gap), r_idx * (tile_h + gap)))

    if rendered_ids is not None:
        rendered_ids.extend(visible_ids)
    if not visible_ids or (require_all and len(visible_ids) != m):
        return None
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    strip.save(out_path, quality=92)
    return out_path


def render_pairwise_verification_strip(
    fin_a: Dict[str, Any],
    pts_a: np.ndarray,
    fin_b: Dict[str, Any],
    pts_b: np.ndarray,
    scan_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    out_path: str,
    tile_w: int = 540,
    tile_h: int = 400,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Image.Image]] = None,
    anchor_pts_primary: Optional[np.ndarray] = None,
    rendered_ids: Optional[List[int]] = None,
) -> Optional[str]:
    """Pillar III-C2: Side-by-side RGB FULL-RES 2-panel RGB comparison for focused Pass-2 binary verification (#A vs #B)."""
    return render_online_rgb_finalist_strip(
        [fin_a, fin_b], [pts_a, pts_b], scan_triples, info, axis, out_path,
        tile_w=tile_w, tile_h=tile_h, dep_cache=dep_cache, img_cache=img_cache,
        anchor_pts_primary=anchor_pts_primary, pad_frac=1.20, rendered_ids=rendered_ids, require_all=True,
    )


def build_pairwise_verification_prompt(
    description: str,
    target_cls: str,
    fin_a: Dict[str, Any],
    fin_b: Dict[str, Any],
    ref_frame: Dict[str, Any],
) -> str:
    """Focused binary verification prompt strictly comparing top-2 candidates (#A RED vs #B BLUE)."""
    id_a, id_b = int(fin_a['orig_id']), int(fin_b['orig_id'])
    lr_rel = f'#{id_a} is LEFT of #{id_b}' if fin_a['canon_right_m'] < fin_b['canon_right_m'] else f'#{id_b} is LEFT of #{id_a}'
    fb_rel = f'#{id_a} is FARTHER FORWARD than #{id_b}' if fin_a['canon_fwd_m'] > fin_b['canon_fwd_m'] else f'#{id_b} is FARTHER FORWARD than #{id_a}'
    anc_a = ', '.join(f'{k}:{v:.2f}m' for k, v in (fin_a.get('anchor_dists_m') or {}).items()) or 'none'
    anc_b = ', '.join(f'{k}:{v:.2f}m' for k, v in (fin_b.get('anchor_dists_m') or {}).items()) or 'none'
    sa, sb = fin_a['size_whd'], fin_b['size_whd']
    return (
        f'Focused Final Verification: strictly choose between ONLY TWO finalists: #{id_a} (LEFT panel, RED) vs #{id_b} (RIGHT panel, BLUE).\n'
        f'Query: "{description}"\n'
        f'Target class: {target_cls}\n'
        f'Reference frame: {ref_frame["mode"]} ({ref_frame["legend"]})\n\n'
        f'Visual inputs:\n'
        f'- Image 1: Canonical Reference-Frame BEV map (UP = forward, LEFT/RIGHT match human view).\n'
        f'- Image 2: High-resolution real RGB comparison showing #{id_a} (RED, left) and #{id_b} (BLUE, right) with surrounding context.\n\n'
        f'Exact 3D pairwise metrics:\n'
        f'- #{id_a} (RED): Views={int(fin_a.get("n_frames", 1))}v | Offset(R,F)=({fin_a["canon_right_m"]:+.2f},{fin_a["canon_fwd_m"]:+.2f})m | Size={sa[0]:.2f}x{sa[1]:.2f}x{sa[2]:.2f}m | FloorZ={fin_a["height_above_floor"]:.2f}m | Anchors=({anc_a}) | FactorScore={fin_a["score"]:.2f}\n'
        f'- #{id_b} (BLUE): Views={int(fin_b.get("n_frames", 1))}v | Offset(R,F)=({fin_b["canon_right_m"]:+.2f},{fin_b["canon_fwd_m"]:+.2f})m | Size={sb[0]:.2f}x{sb[1]:.2f}x{sb[2]:.2f}m | FloorZ={fin_b["height_above_floor"]:.2f}m | Anchors=({anc_b}) | FactorScore={fin_b["score"]:.2f}\n'
        f'- Direct 3D comparison: {lr_rel} (dx={abs(fin_a["canon_right_m"]-fin_b["canon_right_m"]):.2f}m); {fb_rel} (dy={abs(fin_a["canon_fwd_m"]-fin_b["canon_fwd_m"]):.2f}m).\n\n'
        f'Check EVERY clue in the query (exact color, material, shape, complete object vs partial fragment, pushed-in/pushed-out, left/right, nearest/farthest, neighboring objects) in the high-res RGB panels and BEV.\n'
        f'Output ONLY valid JSON with NO markdown fences:\n'
        f'{{"visual_check": "<under 18 words comparing #{id_a} vs #{id_b} in RGB>", "spatial_check": "<under 18 words verifying exact spatial/ordinal clue>", "pick": <{id_a} or {id_b}>, "attr_verdict": "match|uncertain|mismatch", "rel_verdict": "match|uncertain|mismatch"}}'
    )


def render_online_wide_rgb_context(
    finalists: Sequence[Dict[str, Any]],
    finalists_pts: Sequence[np.ndarray],
    scan_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    out_path: str,
    max_w: int = 768,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Image.Image]] = None,
    anchor_pts_primary: Optional[np.ndarray] = None,
    anchor_label: str = '',
) -> Optional[str]:
    """Pillar III-C: Render a single color-matched PALETTE_5 wide-angle real RGB room context frame.

    Selects the real RGB frame from scan_triples maximizing co-visible Top-M finalists (+ primary anchor)
    and draws ONLY those Top-M finalists in exact matching PALETTE_5[slot] colors + #<orig_id> badges.
    Zero color/ID mismatch with canonical BEV or finalist RGB strip!
    """
    if not finalists or not scan_triples:
        return None
    from agent.tools.sparf_superpoints import _dual_project_points

    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))
    cw_info = float(info.get('colorWidth', 1296.0) or 1296.0)
    ch_info = float(info.get('colorHeight', 968.0) or 968.0)
    dcache = dep_cache if dep_cache is not None else {}
    icache = img_cache if img_cache is not None else {}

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
    best_frame = None
    best_boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
    best_anc_box: Optional[Tuple[float, float, float, float]] = None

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

        # Guard against visibility bias: require >=3 co-visible finalists when M>=4 (or >=2 when M=2..3)
        min_covis = min(len(finalists), 3) if len(finalists) >= 4 else min(len(finalists), 2)
        if len(vis_boxes) < min_covis and not (len(finalists) == 1 and anc_vis):
            continue

        sc = (10.0 * len(vis_boxes)) + (4.5 if anc_vis else 0.0) + 0.35 * tot_vis_term
        if sc > best_score:
            best_score = sc
            best_frame = rgb_p
            best_boxes = vis_boxes
            best_anc_box = anc_box

    if best_frame is None or not best_boxes:
        return None

    im = icache.get(best_frame)
    if im is None:
        im = Image.open(best_frame).convert('RGB')
        if img_cache is not None and len(icache) < 64:
            icache[best_frame] = im

    W0, H0 = im.size
    scale = min(1.0, float(max_w) / max(float(W0), 1.0))
    W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
    im_rs = im.resize((W, H), Image.BILINEAR) if scale < 1.0 else im.copy()

    banner_h = 34
    canvas = Image.new('RGB', (W, H + banner_h), (15, 23, 42))
    canvas.paste(im_rs, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    font_b = _load_font(15)
    font_s = _load_font(13)

    shown_ids = [f"#{int(finalists[s]['orig_id'])}={PALETTE_5_NAMES[s % len(PALETTE_5_NAMES)]}" for s, _ in best_boxes]
    n_miss = len(finalists) - len(best_boxes)
    miss_note = f'  ({n_miss} others out-of-frame: check BEV & Crops!)' if n_miss > 0 else ''
    draw.text((10, 8), 'WIDE RGB: ' + ' '.join(shown_ids) + miss_note, fill=(255, 255, 255), font=font_s)

    if best_anc_box is not None:
        ax0, ay0 = int(best_anc_box[0] * W), banner_h + int(best_anc_box[1] * H)
        ax1, ay1 = int(best_anc_box[2] * W), banner_h + int(best_anc_box[3] * H)
        _draw_dashed_rect(draw, ax0, ay0, ax1, ay1, (20, 184, 166), width=2)
        if anchor_label:
            draw.text((max(4, ax0 + 3), max(banner_h + 2, ay0 + 2)), f'[{anchor_label[:14]}]', fill=(20, 184, 166), font=font_s)

    for slot, (x0n, y0n, x1n, y1n) in best_boxes:
        color = PALETTE_5[slot % len(PALETTE_5)]
        oid = int(finalists[slot]['orig_id'])
        x0, y0 = int(x0n * W), banner_h + int(y0n * H)
        x1, y1 = int(x1n * W), banner_h + int(y1n * H)
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=5)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        _draw_badge(draw, (x0 + x1) // 2, max(banner_h + 14, y0), f'#{oid}', color, font_b, W, H + banner_h)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, quality=92)
    return out_path


def build_canonical_prompt(
    description: str,
    target_cls: str,
    metric_table: str,
    finalist_ids: Sequence[int],
    has_cropped_gallery: bool = True,
    has_fp_overview: bool = False,
    has_wide_rgb: bool = False,
) -> str:
    """Build concise, coordinate-aligned single-pass VLM prompt with Reason-Before-Pick JSON schema."""
    id_list_str = ', '.join(f'#{int(i)}' for i in finalist_ids)
    color_map_str = ', '.join(
        f'#{int(cid)}={PALETTE_5_NAMES[slot % len(PALETTE_5_NAMES)]}'
        for slot, cid in enumerate(finalist_ids)
    )
    img2_note = (
        '- Image 2: Wide-angle real RGB room photo showing co-visible finalists in their true surroundings (desks, beds, neighboring objects) using the EXACT SAME #ID and colors.\n'
        if has_wide_rgb else
        '- Image 2: Dedicated 3D colored oblique views centered on each finalist individually (100% visible).\n'
    )
    img3_note = (
        '- Image 3: Cropped close-up real RGB photos for ONLY these finalists (thin inner box marks the 3D object projection; match strictly by top-left #ID and outer frame color).\n'
        if has_cropped_gallery else ''
    )
    return (
        f'You are grounding a 3D indoor object from multi-view RGB-D reconstructions.\n'
        f'Query: "{description}"\n'
        f'Target class: {target_cls}\n'
        f'Valid candidate IDs (original cluster IDs): [{id_list_str}] ({color_map_str})\n\n'
        f'Visual inputs:\n'
        f'- Image 1: Canonical Reference-Frame BEV map aligned explicitly to the query reference frame (see top banner; UP = forward, LEFT/RIGHT match human view).\n'
        f'{img2_note}'
        f'{img3_note}\n'
        f'Exact 3D spatial metrics (precomputed in the canonical reference frame):\n'
        f'{metric_table}\n\n'
        f'Instructions:\n'
        f'1. First inspect real RGB appearance (color, material, completeness, pushed-in/pushed-out state, surrounding objects) and compare ALL finalists.\n'
        f'2. Next verify spatial/ordinal relations (anchor surface distance, left/right, between, row order) using BOTH the wide RGB/BEV and the exact 3D metric table. When two overlapping boxes cover the same object, prefer the more complete multi-view candidate (higher Views) unless the query specifies a small sub-part.\n'
        f'3. Choose the SINGLE best candidate ID from [{id_list_str}]. Be honest in attr_verdict and rel_verdict: if NO finalist clearly matches the described appearance/class or spatial relation (or the candidate box is badly clipped/wrong), output "mismatch" or "uncertain" instead of "match".\n'
        f'4. Output ONLY a single valid JSON object with NO markdown fences (write visual_check and spatial_check BEFORE pick):\n'
        f'{{"visual_check": "<under 18 words>", "spatial_check": "<under 18 words>", "pick": <integer ID from {list(map(int, finalist_ids))}>, "runner_up": <2nd-best integer ID from {list(map(int, finalist_ids))} or null>, "confidence": "high|medium|low", "attr_verdict": "match|uncertain|mismatch", "rel_verdict": "match|uncertain|mismatch"}}'
    )


def parse_canonical_response(text: str, valid_ids: Sequence[int]) -> Dict[str, Any]:
    """Parse structured JSON response strictly against valid_ids (immune to prose numbers like '2 tables')."""
    valid_set = {int(v) for v in valid_ids}
    raw = str(text or '').strip()
    # Strip <think>...</think> if reasoning model emits chain-of-thought tags
    cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.S | re.I).strip()

    parsed_obj = None
    # 1. Try direct JSON or outermost {...} extraction
    for candidate_str in [cleaned] + re.findall(r'\{[^{}]*\}', cleaned):
        try:
            obj = json.loads(candidate_str)
            if isinstance(obj, dict) and 'pick' in obj:
                parsed_obj = obj
                break
        except Exception:
            continue

    pick_val: Optional[int] = None
    runner_up_val: Optional[int] = None
    confidence = 'medium'
    attr_v = 'uncertain'
    rel_v = 'uncertain'
    reason = ''
    parse_mode = 'invalid'

    if parsed_obj is not None:
        raw_p = parsed_obj.get('pick')
        if type(raw_p) is int and raw_p in valid_set:
            pick_val = raw_p
            parse_mode = 'json'
        elif isinstance(raw_p, str):
            m_num = re.fullmatch(r'\s*#?(\d{1,3})\s*', raw_p)
            if m_num and int(m_num.group(1)) in valid_set:
                pick_val = int(m_num.group(1))
                parse_mode = 'json'
        raw_ru = parsed_obj.get('runner_up')
        if type(raw_ru) is int and raw_ru in valid_set and raw_ru != pick_val:
            runner_up_val = raw_ru
        elif isinstance(raw_ru, str):
            m_ru = re.fullmatch(r'\s*#?(\d{1,3})\s*', raw_ru)
            if m_ru and int(m_ru.group(1)) in valid_set and int(m_ru.group(1)) != pick_val:
                runner_up_val = int(m_ru.group(1))
        cf = str(parsed_obj.get('confidence', 'medium')).strip().lower()
        if cf in ('high', 'medium', 'low'):
            confidence = cf
        av = str(parsed_obj.get('attr_verdict', 'uncertain')).strip().lower()
        rv = str(parsed_obj.get('rel_verdict', 'uncertain')).strip().lower()
        if av in ('match', 'uncertain', 'mismatch'):
            attr_v = av
        if rv in ('match', 'uncertain', 'mismatch'):
            rel_v = rv
        vc = str(parsed_obj.get('visual_check') or '').strip()
        sc = str(parsed_obj.get('spatial_check') or '').strip()
        if vc or sc:
            reason = f'{vc} | {sc}'.strip(' |')[:240]
        else:
            reason = str(parsed_obj.get('reason') or parsed_obj.get('analysis') or '')[:240]

    # 2. Safe explicit-key regex fallback ONLY (never grabs arbitrary numbers from reason/analysis text!)
    if parsed_obj is None:
        m_key = re.search(r'"?pick"?\s*[:=]\s*"?#?(\d{1,3})"?', cleaned, re.I)
        if m_key and int(m_key.group(1)) in valid_set:
            pick_val = int(m_key.group(1))
            parse_mode = 'regex_key'
        else:
            # Strip prose fields before searching for a lone explicit #ID
            stripped_prose = re.sub(r'"(?:analysis|reason|visual_check|spatial_check)"\s*:\s*"[^"]*"', '', cleaned, flags=re.I)
            hashes = [int(x) for x in re.findall(r'#(\d{1,3})\b', stripped_prose) if int(x) in valid_set]
            if len(hashes) == 1:
                pick_val = hashes[0]
                parse_mode = 'regex_hash'

    return {
        'pick': pick_val,
        'runner_up': runner_up_val if pick_val is not None else None,
        'confidence': confidence,
        'valid': pick_val is not None,
        'attr_verdict': attr_v,
        'rel_verdict': rel_v,
        'reason': reason,
        'parse_mode': parse_mode,
    }
