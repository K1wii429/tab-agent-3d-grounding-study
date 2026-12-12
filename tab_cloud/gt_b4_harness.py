# -*- coding: utf-8 -*-
"""实验 B4：3D Visual + Spatial Harness 后端升级消融套件
支持通过环境变量 B4_MODE 控制消融配置（全部与 B2-v2 / B3 严格配对 54 条零分样本）：
  - heading_bev : 图1第一人称 + 图2相机朝上 Heading-Up BEV（消除 180° 心智旋转）
  - full        : 图1第一人称 + 图2 Heading-Up BEV + 显式 3D 空间与高度/地标关系表（默认）
  - table_only  : 图1第一人称 + 显式 3D 空间与高度/地标关系表（不加 BEV，验证表与图的各自贡献）

额外修复 B3 暴露的工程缺陷：
  1. 彻底消除 pick=0：强容错 JSON / 正则提取 + 解析失败自动重试 1 次
  2. 相机朝上 BEV：旋转点云使第一人称相机水平前向恒指正上方（12 点钟方向），
     图左=相机左、图右=相机右、图上=相机前、图下=相机后
  3. 显式 3D 空间表：无任何 GT 目标泄露，纯几何计算每个候选 1..N 的
     相机系左右排序、距相机距离、三维尺寸、离地高度 z_min..z_max、最近 3 个非目标地标及距离
"""
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
B4_MODE = os.environ.get('B4_MODE', 'full').strip().lower()
OUT = os.environ.get('B4_OUT', f'/root/autodl-tmp/b4_results/results_b4_{B4_MODE}_54.jsonl')
IMGDIR = os.environ.get('B4_IMGDIR', f'/root/autodl-tmp/b4_results/imgs_{B4_MODE}')

sys.path.insert(0, TAB)
import open3d as o3d  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

COLORS = [
    (255, 40, 40), (0, 210, 0), (30, 140, 255), (255, 165, 0),
    (220, 0, 220), (0, 215, 215), (255, 235, 0), (160, 90, 255),
]

LANDMARK_KEYWORDS = {
    'door', 'doorway', 'window', 'bed', 'sofa', 'couch', 'table', 'desk', 'tv', 'television',
    'whiteboard', 'blackboard', 'chalkboard', 'refrigerator', 'fridge', 'sink', 'toilet',
    'bathtub', 'shower', 'stove', 'oven', 'kitchen', 'counter', 'bookshelf', 'bookcase',
    'cabinet', 'piano', 'wardrobe', 'closet', 'radiator', 'fire extinguisher', 'shelf',
    'monitor', 'computer', 'mirror', 'curtain', 'blinds', 'trash', 'pillow',
}


def load_font(size=18):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_scene_bundle(scene):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs_p = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg_p = os.path.join(DATA, scene, scene + '.aggregation.json')
    txt_p = os.path.join(DATA, scene, scene + '.txt')

    pc = o3d.io.read_point_cloud(ply)
    pts_raw = np.asarray(pc.points, dtype=np.float32)
    cols_raw = np.asarray(pc.colors, dtype=np.float32)
    if cols_raw.shape != pts_raw.shape:
        cols_raw = np.full_like(pts_raw, 0.65)
    cols_u8 = np.clip(cols_raw * 255.0, 0, 255).astype(np.uint8)

    from datasets.scanref import read_axis_alignment, align_axis
    from agent.tools.diag_candidates import _load_info
    axis = np.asarray(read_axis_alignment(txt_p), dtype=np.float64)
    pts_aligned = align_axis(pts_raw, axis).astype(np.float32)
    info = _load_info(txt_p)

    with open(segs_p) as f:
        seg_indices = np.array(json.load(f)['segIndices'])
    with open(agg_p) as f:
        agg = json.load(f)

    inst = {}
    for g in agg['segGroups']:
        segs = set(g.get('segments', []))
        if not segs:
            continue
        m = np.isin(seg_indices, list(segs))
        if m.sum() < 20:
            continue
        inst[int(g['objectId'])] = {
            'label': str(g.get('label', '')),
            'pts_raw': pts_raw[m],
            'pts_aligned': pts_aligned[m],
        }
    return {
        'pts_aligned': pts_aligned,
        'cols_u8': cols_u8,
        'axis': axis,
        'info': info,
        'inst': inst,
    }


def project_raw(pts_raw, T_d2w, info):
    T_w2d = np.linalg.inv(np.asarray(T_d2w, float))
    ph = np.hstack([pts_raw, np.ones((len(pts_raw), 1))])
    pd = (T_w2d @ ph.T).T[:, :3]
    if 'colorToDepthExtrinsics' in info.keys():
        T_c2d = np.asarray(info['colorToDepthExtrinsics'], float).reshape(4, 4)
        T_d2c = np.linalg.inv(T_c2d)
    else:
        T_d2c = np.eye(4)
    pc_ = (T_d2c @ np.hstack([pd, np.ones((len(pd), 1))]).T).T[:, :3]
    fx, fy = float(info['fx_color']), float(info['fy_color'])
    cx, cy = float(info['mx_color']), float(info['my_color'])
    z = pc_[:, 2]
    ok = z > 0.05
    u = pc_[:, 0] * fx / np.where(ok, z, 1) + cx
    v = pc_[:, 1] * fy / np.where(ok, z, 1) + cy
    W, H = int(info['colorWidth']), int(info['colorHeight'])
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u[ok], v[ok]


def compute_heading_basis(T_d2w, axis, info=None):
    """计算水平面相机朝向基向量（支持 colorToDepthExtrinsics 彩色相机齐次对齐与近竖直俯仰角兜底）：
    - cam_pos: 相机在对齐世界系中的 3D 位置
    - fwd_2d: 相机水平前向单位向量（映射为 Heading-Up BEV 的正上方 +Y）
    - right_2d: 相机水平右向单位向量（映射为 Heading-Up BEV 的正右方 +X，严格右手系 r = fwd x z_up）
    """
    T_pose = np.asarray(T_d2w, dtype=np.float64)
    if isinstance(info, dict) and 'colorToDepthExtrinsics' in info:
        try:
            T_c2d = np.asarray(info['colorToDepthExtrinsics'], dtype=np.float64).reshape(4, 4)
            if np.isfinite(T_c2d).all():
                T_pose = T_pose @ T_c2d
        except Exception:
            pass
    T_aligned = np.asarray(axis, dtype=np.float64) @ T_pose
    cam_pos = T_aligned[:3, 3]
    fwd = T_aligned[:3, 2].copy()
    fwd_xy = fwd[:2]
    norm = float(np.linalg.norm(fwd_xy))
    if norm < 1e-5:
        up_xy = -T_aligned[:2, 1]
        up_norm = float(np.linalg.norm(up_xy))
        if up_norm >= 1e-5:
            fwd_2d = up_xy / up_norm
        else:
            fwd_2d = np.array([0.0, 1.0], dtype=np.float64)
    else:
        fwd_2d = fwd_xy / norm
    # 右手系俯视：若 fwd_2d=(fx, fy) 指向屏幕上方，则屏幕右方为 fwd x z_up = (fy, -fx)
    right_2d = np.array([fwd_2d[1], -fwd_2d[0]], dtype=np.float64)
    return cam_pos, fwd_2d, right_2d


def to_heading_xy(pts_xy, cam_pos_xy, right_2d, fwd_2d):
    """将对齐世界系 XY 点投影到相机朝上平面坐标 (hx=右, hy=前)。"""
    d = pts_xy - cam_pos_xy[None, :]
    hx = d @ right_2d
    hy = d @ fwd_2d
    return np.stack([hx, hy], axis=-1)


def render_heading_bev(pts_aligned, cols_u8, inst, order, target_key, T_d2w, axis, size=800, badge_labels=None, highlight_ids=None, info=None, world_frame=False):
    """相机朝上（Heading-Up）正交俯视 BEV（world_frame=True 时保持世界坐标系方向不旋转，仅作视角箭头指示）：
    旋转整个房间使第一人称相机视线恒指正上方（12 点钟方向），彻底消除 VLM 的心智旋转负担。
    """
    cam_pos, cam_fwd_2d, _ = compute_heading_basis(T_d2w, axis, info=info)
    if world_frame:
        fwd_2d = np.array([0.0, 1.0], dtype=np.float64)
        right_2d = np.array([1.0, 0.0], dtype=np.float64)
    else:
        fwd_2d = cam_fwd_2d
        right_2d = np.array([fwd_2d[1], -fwd_2d[0]], dtype=np.float64)
    cam_xy = cam_pos[:2]

    pts_arr = np.asarray(pts_aligned, dtype=np.float32) if pts_aligned is not None and len(pts_aligned) > 0 else np.zeros((0, 3), dtype=np.float32)
    cols_arr = np.asarray(cols_u8, dtype=np.uint8) if cols_u8 is not None and len(cols_u8) > 0 else np.zeros((0, 3), dtype=np.uint8)
    if len(pts_arr) > 0:
        z_floor = float(np.percentile(pts_arr[:, 2], 2))
        z_ceil = z_floor + 2.15
        keep = pts_arr[:, 2] <= z_ceil
        pts = pts_arr[keep]
        cols = cols_arr[keep] if len(cols_arr) == len(pts_arr) else np.full((len(pts), 3), 180, dtype=np.uint8)
        if len(pts) < 100:
            pts = pts_arr
            cols = cols_arr if len(cols_arr) == len(pts_arr) else np.full((len(pts), 3), 180, dtype=np.uint8)
        if len(pts) > 250000:
            idx_sub = np.linspace(0, len(pts) - 1, 250000, dtype=int)
            pts, cols = pts[idx_sub], cols[idx_sub]
        hxy = to_heading_xy(pts[:, :2], cam_xy, right_2d, fwd_2d)
        xmin, ymin = float(np.percentile(hxy[:, 0], 0.5)), float(np.percentile(hxy[:, 1], 0.5))
        xmax, ymax = float(np.percentile(hxy[:, 0], 99.5)), float(np.percentile(hxy[:, 1], 99.5))
    else:
        pts = np.zeros((0, 3), dtype=np.float32)
        cols = np.zeros((0, 3), dtype=np.uint8)
        hxy = np.zeros((0, 2), dtype=np.float64)
        cand_xy = [inst[cid]['pts_aligned'][:, :2] for cid in order if cid in inst and len(inst[cid]['pts_aligned']) > 0]
        if cand_xy:
            ch = to_heading_xy(np.vstack(cand_xy), cam_xy, right_2d, fwd_2d)
            xmin, ymin = float(ch[:, 0].min()), float(ch[:, 1].min())
            xmax, ymax = float(ch[:, 0].max()), float(ch[:, 1].max())
        else:
            xmin, xmax, ymin, ymax = -2.0, 2.0, -2.0, 2.0
    pad = 0.40
    xmin -= pad; xmax += pad; ymin -= pad; ymax += pad
    span = max(xmax - xmin, ymax - ymin, 1.0)
    scale = (size - 56) / span
    ox = (size - (xmax - xmin) * scale) * 0.5
    oy = (size - (ymax - ymin) * scale) * 0.5

    def hxy_to_px(xy_h):
        px = np.round(ox + (xy_h[:, 0] - xmin) * scale).astype(int)
        py = np.round(size - oy - (xy_h[:, 1] - ymin) * scale).astype(int)
        return px, py

    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    if len(pts) > 0:
        z_ord = np.argsort(pts[:, 2])
        hxy_s, cols_s = hxy[z_ord], cols[z_ord]
        px, py = hxy_to_px(hxy_s)
        m = (px >= 1) & (px < size - 1) & (py >= 1) & (py < size - 1)
        px, py, cols_s = px[m], py[m], cols_s[m]
        for dx in (0, 1):
            for dy in (0, 1):
                canvas[py + dy, px + dx] = cols_s

    img = Image.fromarray(canvas, mode='RGB')
    over = img.copy()
    dr = ImageDraw.Draw(over)

    hi_set = set(highlight_ids) if highlight_ids is not None else None
    cand_centers = []
    for i, cid in enumerate(order):
        is_hi = (hi_set is None) or (cid in hi_set)
        c = COLORS[i % len(COLORS)] if is_hi else (135, 135, 135)
        cpts = inst[cid]['pts_aligned']
        chxy = to_heading_xy(cpts[:, :2], cam_xy, right_2d, fwd_2d)
        cpx, cpy = hxy_to_px(chxy)
        cm = (cpx >= 2) & (cpx < size - 2) & (cpy >= 2) & (cpy < size - 2)
        cpx, cpy = cpx[cm], cpy[cm]
        if len(cpx) == 0:
            cand_centers.append(None)
            continue
        if is_hi:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    dr.point(list(zip((cpx + dx).tolist(), (cpy + dy).tolist())), fill=c)
            x0, y0, x1, y1 = int(cpx.min()), int(cpy.min()), int(cpx.max()), int(cpy.max())
            dr.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=c, width=3)
        else:
            dr.point(list(zip(cpx.tolist(), cpy.tolist())), fill=c)
            x0, y0, x1, y1 = int(cpx.min()), int(cpy.min()), int(cpx.max()), int(cpy.max())
            dr.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=c, width=1)
        cand_centers.append((int(np.mean(cpx)), int(np.mean(cpy)), c, is_hi))

    img = Image.blend(img, over, 0.65)
    d2 = ImageDraw.Draw(img)
    f_badge = load_font(20)
    f_lm = load_font(14)

    # 标注最多 8 个主要非目标地标（开放词汇地标 <=15 个时全部保留，不被词表误过滤）
    landmarks = []
    order_set = set(order)
    non_target_cnt = sum(1 for oid_k in inst if oid_k not in order_set)
    allow_all_open_vocab = non_target_cnt <= 15
    target_key_norm = str(target_key or '').lower().strip()
    for oid_k, v in inst.items():
        if oid_k in order_set:
            continue
        lbl = v['label'].lower().strip()
        if target_key_norm and lbl == target_key_norm:
            continue
        if allow_all_open_vocab or any(kw in lbl for kw in LANDMARK_KEYWORDS):
            landmarks.append((len(v['pts_aligned']), lbl, v['pts_aligned']))
    landmarks.sort(key=lambda x: x[0], reverse=True)
    placed_lm = []
    lm_draw_items = []
    for _, lbl, lpts in landmarks:
        if len(placed_lm) >= 8:
            break
        lhxy = to_heading_xy(lpts[:, :2], cam_xy, right_2d, fwd_2d)
        lpx, lpy = hxy_to_px(lhxy)
        if len(lpx) == 0:
            continue
        cx_l, cy_l = int(np.mean(lpx)), int(np.mean(lpy))
        if any(abs(cx_l - ox_) < 52 and abs(cy_l - oy_) < 20 for ox_, oy_ in placed_lm):
            continue
        placed_lm.append((cx_l, cy_l))
        lx0, ly0, lx1, ly1 = int(lpx.min()), int(lpy.min()), int(lpx.max()), int(lpy.max())
        lm_draw_items.append((lbl, cx_l, cy_l, lx0, ly0, lx1, ly1))
    for _, _, _, lx0, ly0, lx1, ly1 in lm_draw_items:
        rx0, ry0 = max(0, lx0), max(0, ly0)
        rx1, ry1 = min(size - 1, lx1), min(size - 1, ly1)
        if rx1 > rx0 and ry1 > ry0:
            d2.rectangle([rx0, ry0, rx1, ry1], outline=(160, 210, 220), width=1)
    for lbl, cx_l, cy_l, _, _, _, _ in lm_draw_items:
        tw = max(8, len(lbl) * 8 + 8)
        d2.rectangle([cx_l - tw // 2, cy_l - 9, cx_l + tw // 2, cy_l + 9], fill=(20, 20, 20))
        d2.text((cx_l - tw // 2 + 4, cy_l - 8), lbl, fill=(220, 220, 220), font=f_lm)

    # 相机位置恒在 (0, 0)；Heading-Up 时朝向正上方，World-Frame 时按真实相机朝向绘制视锥箭头
    u_dir = cam_fwd_2d if world_frame else np.array([0.0, 1.0], dtype=np.float64)
    r_dir = np.array([u_dir[1], -u_dir[0]], dtype=np.float64)
    pts_cam_h = np.array([
        [0.0, 0.0],
        0.85 * u_dir,
        0.55 * u_dir - 0.35 * r_dir,
        0.55 * u_dir + 0.35 * r_dir,
    ], dtype=np.float64)
    cpx, cpy = hxy_to_px(pts_cam_h)
    x_p, y_p = int(cpx[0]), int(cpy[0])
    x_t, y_t = int(cpx[1]), int(cpy[1])
    x_l, y_l = int(cpx[2]), int(cpy[2])
    x_r, y_r = int(cpx[3]), int(cpy[3])
    d2.line([(x_p, y_p), (x_l, y_l)], fill=(0, 255, 255), width=2)
    d2.line([(x_p, y_p), (x_r, y_r)], fill=(0, 255, 255), width=2)
    d2.line([(x_p, y_p), (x_t, y_t)], fill=(0, 255, 255), width=4)
    d2.ellipse([x_p - 7, y_p - 7, x_p + 7, y_p + 7], fill=(0, 255, 255), outline=(0, 0, 0), width=2)
    d2.rectangle([x_p - 22, y_p + 10, x_p + 24, y_p + 27], fill=(0, 60, 70))
    d2.text((x_p - 18, y_p + 11), "CAM", fill=(0, 255, 255), font=f_lm)

    # 候选编号徽章（先画非决赛淡灰参照簇，再画高亮决赛簇，确保决赛编号绝不被遮挡）
    for draw_hi in (False, True):
        for i, center in enumerate(cand_centers):
            if center is None:
                continue
            cx_i, cy_i, c, is_hi = center
            if bool(is_hi) != draw_hi:
                continue
            cid_i = order[i]
            s_num = str(badge_labels[cid_i]) if badge_labels is not None and cid_i in badge_labels else str(i + 1)
            if is_hi:
                bw = 18 if len(s_num) >= 2 else 14
                dx_t = 12 if len(s_num) >= 2 else 7
                d2.rectangle([cx_i - bw, cy_i - 14, cx_i + bw, cy_i + 14], fill=(0, 0, 0), outline=c, width=2)
                d2.text((cx_i - dx_t, cy_i - 11), s_num, fill=(255, 255, 0), font=f_badge)
            else:
                bw = 12 if len(s_num) >= 2 else 9
                dx_t = 8 if len(s_num) >= 2 else 4
                d2.rectangle([cx_i - bw, cy_i - 9, cx_i + bw, cy_i + 9], fill=(40, 40, 40), outline=(145, 145, 145), width=1)
                d2.text((cx_i - dx_t, cy_i - 8), s_num, fill=(195, 195, 195), font=f_lm)

    # 四向对齐提示条
    d2.rectangle([0, 0, size, 26], fill=(15, 15, 15))
    banner_txt = (
        "World-Frame Top-Down BEV (+Y is UP; cyan arrow shows camera viewing direction)"
        if world_frame else
        "Heading-Up BEV (Camera faces UP: Image Left = Camera Left, Image Right = Camera Right)"
    )
    d2.text((10, 5), banner_txt, fill=(235, 235, 235), font=f_lm)
    return img


def build_spatial_table(pts_aligned, inst, order, target_key, T_d2w, axis, info=None):
    """构建无 GT 泄露的显式 3D 空间与地标关系表：
    每个候选 1..N 包含：
      - 相机朝上系左右排序（1=最左 .. N=最右）与距相机水平距离
      - 三维包围盒尺寸 (W x D x H) 与离地高度 (z_min..z_max)
      - 最近的 3 个非目标物体/地标及 3D 中心距离和相机系相对方位
    """
    cam_pos, fwd_2d, right_2d = compute_heading_basis(T_d2w, axis, info=info)
    cam_xy = cam_pos[:2]
    z_floor = float(np.percentile(pts_aligned[:, 2], 2)) if pts_aligned is not None and len(pts_aligned) > 0 else 0.0

    # 预计算所有非目标物体摘要
    order_set = set(order)
    others = []
    for oid_k, v in inst.items():
        if oid_k in order_set:
            continue
        lbl = v['label'].lower().strip()
        if not lbl or lbl in ('wall', 'floor', 'ceiling'):
            continue
        p = v['pts_aligned']
        mn, mx = p.min(axis=0), p.max(axis=0)
        ctr = (mn + mx) * 0.5
        hxy = to_heading_xy(ctr[:2][None, :], cam_xy, right_2d, fwd_2d)[0]
        others.append((lbl, ctr, mn, mx, hxy))

    cand_meta = []
    for i, cid in enumerate(order, 1):
        p = inst[cid]['pts_aligned']
        mn, mx = p.min(axis=0), p.max(axis=0)
        ctr = (mn + mx) * 0.5
        sz = mx - mn
        hxy = to_heading_xy(ctr[:2][None, :], cam_xy, right_2d, fwd_2d)[0]
        dist_cam = float(np.linalg.norm(ctr - cam_pos))
        z0 = max(0.0, float(mn[2] - z_floor))
        z1 = max(0.0, float(mx[2] - z_floor))

        # 计算最近 3 个不同地标（表面框距，比中心距更贴合“挨着桌子/在台面下”）
        near = []
        for lbl, octr, omn, omx, ohxy in others:
            # 3D AABB 最小表面距离
            gap = np.maximum(0.0, np.maximum(mn - omx, omn - mx))
            d_surf = float(np.linalg.norm(gap))
            d_ctr = float(np.linalg.norm(ctr - octr))
            # 相机系相对方位
            dx = float(hxy[0] - ohxy[0])
            dy = float(hxy[1] - ohxy[1])
            dz = float(ctr[2] - octr[2])
            dirs = []
            if abs(dx) > 0.25:
                dirs.append("right of" if dx > 0 else "left of")
            if abs(dy) > 0.25:
                dirs.append("behind" if dy > 0 else "in front of")
            if dz < -0.35 and d_surf < 0.35:
                dirs.append("under")
            elif dz > 0.35 and d_surf < 0.35:
                dirs.append("above")
            rel = "/".join(dirs) if dirs else "next to"
            near.append((d_surf, d_ctr, lbl, rel))
        near.sort(key=lambda x: (x[0], x[1]))
        top3 = []
        seen_lbl = {}
        for d_s, _, lbl, rel in near:
            if seen_lbl.get(lbl, 0) >= 2:
                continue
            seen_lbl[lbl] = seen_lbl.get(lbl, 0) + 1
            top3.append(f"{rel} {lbl} ({d_s:.2f}m)")
            if len(top3) >= 3:
                break

        cand_meta.append({
            'num': i,
            'hx': float(hxy[0]),
            'hy': float(hxy[1]),
            'dist_cam': dist_cam,
            'sz': sz,
            'z0': z0,
            'z1': z1,
            'near': top3,
        })

    # 相机系左右排序（hx 从小到大 = 从左到右）与从右到左排序
    lr_sorted = [m['num'] for m in sorted(cand_meta, key=lambda x: x['hx'])]
    rl_sorted = list(reversed(lr_sorted))
    fb_sorted = [m['num'] for m in sorted(cand_meta, key=lambda x: x['hy'])]
    lr_rank = {num: r for r, num in enumerate(lr_sorted, 1)}
    rl_rank = {num: r for r, num in enumerate(rl_sorted, 1)}

    lines = [
        f"3D Spatial Summary (Camera-Heading Frame; N={len(cand_meta)} candidates):",
        f"- Left-to-Right order from camera: {lr_sorted} (1st from left={lr_sorted[0]}, rightmost={lr_sorted[-1]})",
        f"- Right-to-Left order from camera: {rl_sorted} (1st from right={rl_sorted[0]}, 2nd from right={rl_sorted[1] if len(rl_sorted)>=2 else rl_sorted[0]})",
        f"- Near-to-Far order from camera: {fb_sorted} (closest={fb_sorted[0]}, farthest={fb_sorted[-1]})",
    ]
    for m in cand_meta:
        s = m['sz']
        floor_tag = " [on floor]" if m['z0'] < 0.12 else ""
        lines.append(
            f"- Candidate {m['num']}: {lr_rank[m['num']]} from LEFT / {rl_rank[m['num']]} from RIGHT (of {len(cand_meta)}), "
            f"cam_dist={m['dist_cam']:.2f}m, pos(right={m['hx']:+.2f}m, fwd={m['hy']:+.2f}m), "
            f"size={s[0]:.2f}x{s[1]:.2f}x{s[2]:.2f}m, height_above_floor={m['z0']:.2f}-{m['z1']:.2f}m{floor_tag}; "
            f"nearest: {', '.join(m['near']) if m['near'] else 'none'}"
        )
    return "\n".join(lines)


def parse_pick(out, max_id):
    """强容错解析：优先取最后一个 JSON 块，其次正则提取 "pick": k，杜绝误返 0。"""
    if not out:
        return 0, ''
    # 1) 尝试所有大括号块（从后往前，防思考过程里带大括号）
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', out, re.S))):
        try:
            d = json.loads(m.group(0))
            if 'pick' in d:
                p = int(d['pick'])
                if 1 <= p <= max_id:
                    return p, str(d.get('reason', ''))[:80]
        except Exception:
            continue
    # 2) 正则直接匹配 "pick": 3
    m = re.search(r'"?pick"?\s*[:=]\s*(\d{1,2})', out, re.I)
    if m:
        p = int(m.group(1))
        if 1 <= p <= max_id:
            return p, out.strip().replace('\n', ' ')[:80]
    # 3) 兜底：取最后出现的合法候选编号
    nums = [int(x) for x in re.findall(r'\b(\d{1,2})\b', out) if 1 <= int(x) <= max_id]
    if nums:
        return nums[-1], out.strip().replace('\n', ' ')[:80]
    return 0, ''


def ask_b4(client, fp_path, bev_path, spatial_table, desc, max_id, mode, gallery_path=None):
    if mode == 'full':
        if gallery_path and os.path.exists(gallery_path):
            sys_p = (
                "You are a precise 3D visual grounding verifier given:\n"
                "1) Image 1: First-person RGB view with candidates labeled 1..N.\n"
                "2) Image 2: Heading-Up Top-Down BEV map of the room rotated so the camera faces STRAIGHT UP "
                "(Image Left = Camera Left, Image Right = Camera Right). Numbers 1..N match Image 1.\n"
                "3) Image 3: Unmasked Close-Up Gallery showing each candidate 1..N from its clearest RGB frame "
                "WITHOUT color overlay, so you can verify exact true color, material, shape, and nearby/attached items "
                "(e.g., backpack, cushion, screen content) even if a candidate is occluded or outside Image 1.\n"
                "4) A metric 3D Spatial Summary listing each candidate's exact camera-frame left-to-right rank, "
                "dimensions, height above floor, and nearest 3D landmarks.\n"
                "Combine true appearance (Image 3), global view (Image 1), room layout (Image 2), and 3D metrics (Spatial Summary) "
                "to pick the single candidate matching the description.\n"
                "Reply with ONLY a compact JSON object (keep reason under 15 words): {\"pick\": <int>, \"reason\": \"<short>\"}"
            )
            content = [
                {'type': 'text', 'text': 'Image 1 (First-Person Camera View):'},
                {'type': 'image', 'image': fp_path},
                {'type': 'text', 'text': 'Image 2 (Heading-Up BEV Map, Camera Faces UP):'},
                {'type': 'image', 'image': bev_path},
                {'type': 'text', 'text': 'Image 3 (Unmasked True-Color Close-Up Gallery of Candidates 1..N):'},
                {'type': 'image', 'image': gallery_path},
                {'type': 'text', 'text': spatial_table + f'\n\nTarget Description: "{desc}"\nReturn ONLY JSON: {{"pick": <1..{max_id}>, "reason": "<short>"}}'},
            ]
        else:
            sys_p = (
                "You are a precise 3D visual grounding verifier given:\n"
                "1) Image 1: First-person RGB view with candidates labeled 1..N in distinct colors.\n"
                "2) Image 2: Heading-Up Top-Down BEV map of the room rotated so the camera faces STRAIGHT UP "
                "(Image Left = Camera Left, Image Right = Camera Right). Numbers 1..N match Image 1.\n"
                "3) A metric 3D Spatial Summary listing each candidate's exact camera-frame left-to-right rank, "
                "dimensions, height above floor, and nearest 3D landmarks.\n"
                "Combine visual appearance (Image 1), room layout (Image 2), and exact 3D metrics (Spatial Summary) "
                "to pick the single candidate matching the description.\n"
                "Reply with ONLY a compact JSON object (keep reason under 15 words): {\"pick\": <int>, \"reason\": \"<short>\"}"
            )
            content = [
                {'type': 'text', 'text': 'Image 1 (First-Person Camera View):'},
                {'type': 'image', 'image': fp_path},
                {'type': 'text', 'text': 'Image 2 (Heading-Up BEV Map, Camera Faces UP):'},
                {'type': 'image', 'image': bev_path},
                {'type': 'text', 'text': spatial_table + f'\n\nTarget Description: "{desc}"\nReturn ONLY JSON: {{"pick": <1..{max_id}>, "reason": "<short>"}}'},
            ]
    elif mode == 'heading_bev':
        sys_p = (
            "You are a precise 3D visual grounding verifier given TWO synchronized views:\n"
            "1) Image 1: First-person RGB view with candidates labeled 1..N in distinct colors.\n"
            "2) Image 2: Heading-Up Top-Down BEV map rotated so the camera faces STRAIGHT UP "
            "(Image Left = Camera Left, Image Right = Camera Right). Numbers 1..N match Image 1.\n"
            "Reply with ONLY a compact JSON object (keep reason under 15 words): {\"pick\": <int>, \"reason\": \"<short>\"}"
        )
        content = [
            {'type': 'text', 'text': 'Image 1 (First-Person Camera View):'},
            {'type': 'image', 'image': fp_path},
            {'type': 'text', 'text': 'Image 2 (Heading-Up BEV Map, Camera Faces UP):'},
            {'type': 'image', 'image': bev_path},
            {'type': 'text', 'text': f'Target Description: "{desc}"\nReturn ONLY JSON: {{"pick": <1..{max_id}>, "reason": "<short>"}}'},
        ]
    elif mode == 'table_only':
        sys_p = (
            "You are a precise 3D visual grounding verifier given a first-person RGB image with candidates 1..N "
            "and a metric 3D Spatial Summary (exact left-to-right rank, dimensions, height above floor, nearest landmarks).\n"
            "Reply with ONLY a compact JSON object (keep reason under 15 words): {\"pick\": <int>, \"reason\": \"<short>\"}"
        )
        content = [
            {'type': 'image', 'image': fp_path},
            {'type': 'text', 'text': spatial_table + f'\n\nTarget Description: "{desc}"\nReturn ONLY JSON: {{"pick": <1..{max_id}>, "reason": "<short>"}}'},
        ]
    else:  # fp_only (B2-v2 baseline)
        sys_p = (
            "You are a precise 3D visual grounding verifier given a first-person RGB image with candidates labeled 1..N.\n"
            "Pick the single candidate matching the target description.\n"
            "Reply with ONLY a compact JSON object (keep reason under 15 words): {\"pick\": <int>, \"reason\": \"<short>\"}"
        )
        content = [
            {'type': 'image', 'image': fp_path},
            {'type': 'text', 'text': f'Target Description: "{desc}"\nReturn ONLY JSON: {{"pick": <1..{max_id}>, "reason": "<short>"}}'},
        ]

    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': content},
    ]
    for attempt in range(2):
        out = client.response(msgs)
        pick, why = parse_pick(out, max_id)
        if 1 <= pick <= max_id:
            return pick, why
        msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': out or ''}]})
        msgs.append({'role': 'user', 'content': [{'type': 'text', 'text': f'Output ONLY {{"pick": <integer between 1 and {max_id}>, "reason": "short"}}'}]})
    return 0, ''


def ask_b4_ablation(client, fp_path, bev_path, spatial_table, desc, max_id, gallery_path=None, bev_mode='heading', use_table=True):
    """受控 2x2 后端消融接口（World BEV vs Heading-Up BEV × Spatial Table OFF vs ON），锁定图像与提示格式。"""
    has_gal = bool(gallery_path and os.path.exists(gallery_path))
    if bev_mode == 'world':
        bev_desc = (
            "2) Image 2: World-Frame Top-Down BEV map (+Y is UP; cyan arrow shows the camera's viewing direction). "
            "Numbers 1..N match Image 1.\n"
        )
        bev_hdr = "Image 2 (World-Frame BEV Map, Cyan Arrow = Camera Direction):"
    else:
        bev_desc = (
            "2) Image 2: Heading-Up Top-Down BEV map of the room rotated so the camera faces STRAIGHT UP "
            "(Image Left = Camera Left, Image Right = Camera Right). Numbers 1..N match Image 1.\n"
        )
        bev_hdr = "Image 2 (Heading-Up BEV Map, Camera Faces UP):"

    idx_next = 3
    gal_desc = ""
    if has_gal:
        gal_desc = (
            f"{idx_next}) Image {idx_next}: Unmasked Close-Up Gallery showing each candidate 1..N from its clearest RGB frame "
            "WITHOUT color overlay.\n"
        )
        idx_next += 1

    if use_table:
        tbl_desc = (
            f"{idx_next}) A metric 3D Spatial Summary listing each candidate's exact camera-frame left-to-right rank, "
            "dimensions, height above floor, and nearest 3D landmarks.\n"
        )
        tbl_text = spatial_table
    else:
        tbl_desc = f"{idx_next}) Neutral candidate ID list (no 3D metric table provided).\n"
        tbl_text = f"Candidate IDs present: 1..{max_id} (no 3D metric table provided)."

    sys_p = (
        "You are a precise 3D visual grounding verifier given:\n"
        "1) Image 1: First-person RGB view with candidates labeled 1..N.\n"
        + bev_desc + gal_desc + tbl_desc +
        "Pick the single candidate matching the target description.\n"
        "Reply with ONLY a compact JSON object (keep reason under 15 words): {\"pick\": <int>, \"reason\": \"<short>\"}"
    )
    content = [
        {'type': 'text', 'text': 'Image 1 (First-Person Camera View):'},
        {'type': 'image', 'image': fp_path},
        {'type': 'text', 'text': bev_hdr},
        {'type': 'image', 'image': bev_path},
    ]
    if has_gal:
        content.append({'type': 'text', 'text': 'Image 3 (Unmasked True-Color Close-Up Gallery of Candidates 1..N):'})
        content.append({'type': 'image', 'image': gallery_path})
    content.append({
        'type': 'text',
        'text': tbl_text + f'\n\nTarget Description: "{desc}"\nReturn ONLY JSON: {{"pick": <1..{max_id}>, "reason": "<short>"}}',
    })
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': content},
    ]
    for _ in range(2):
        out = client.response(msgs)
        pick, why = parse_pick(out, max_id)
        if 1 <= pick <= max_id:
            return pick, why
        msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': out or ''}]})
        msgs.append({'role': 'user', 'content': [{'type': 'text', 'text': f'Output ONLY {{"pick": <integer between 1 and {max_id}>, "reason": "short"}}'}]})
    return 0, ''


def parse_shortlist(out, max_id, max_k=3):
    """解析第一轮粗筛输出的 top_candidates 列表、主选 pick 与置信度。"""
    if not out:
        return [], 0, 'medium', ''
    top_cands = []
    pick = 0
    conf = 'medium'
    reason = ''
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', out, re.S))):
        try:
            d = json.loads(m.group(0))
            if 'top_candidates' in d or 'pick' in d:
                raw_top = d.get('top_candidates') or []
                for x in raw_top:
                    try:
                        xi = int(x)
                    except Exception:
                        continue
                    if 1 <= xi <= max_id and xi not in top_cands:
                        top_cands.append(xi)
                if 'pick' in d:
                    try:
                        p = int(d['pick'])
                        if 1 <= p <= max_id:
                            pick = p
                    except Exception:
                        pass
                c_val = str(d.get('confidence', 'medium')).strip().lower()
                if c_val in ('high', 'medium', 'low'):
                    conf = c_val
                reason = str(d.get('reason', ''))[:80]
                break
        except Exception:
            continue

    if pick == 0:
        pick, fallback_why = parse_pick(out, max_id)
        if not reason:
            reason = fallback_why
    if 1 <= pick <= max_id:
        if pick in top_cands:
            top_cands = [pick] + [x for x in top_cands if x != pick]
        else:
            top_cands = [pick] + top_cands
    elif top_cands:
        pick = top_cands[0]
    return top_cands[:max_k], pick, conf, reason


def ask_b4_shortlist(client, fp_path, bev_path, spatial_table, desc, max_id, gallery_path=None, max_k=3):
    """Stage 2 Pass 1：全局初筛并给出最多 max_k 名决赛候选及置信度。"""
    eff_k = min(int(max_id), max(1, int(max_k)))
    if int(max_id) >= 5 and eff_k >= 4:
        multi_hint = (
            f"Because N >= 5 candidates exist, you MUST output ALL {eff_k} distinct most plausible finalist IDs in \"top_candidates\" "
            "(never stop at just 2 IDs) and set \"confidence\": \"medium\". Include candidates near mentioned landmarks and both ends/sides when spatial wording is subtle, "
            "so the zoomed 2-view judge can verify fine attributes, landmark adjacency, and global ordinal ranks.\n"
        )
    elif int(max_id) >= 3:
        multi_hint = (
            f"Because N >= 3 candidates exist, select 2 to {eff_k} most plausible finalists in \"top_candidates\" ranked best-first. "
            "Set \"confidence\": \"high\" ONLY if one candidate is unmistakably unique with zero ambiguity; otherwise set \"confidence\": \"medium\" "
            "so a zoomed multi-view judge can verify fine attributes, landmark adjacency, and global row/ordinal ranks.\n"
        )
    else:
        multi_hint = "Select the plausible finalist IDs in \"top_candidates\" ranked best-first.\n"
    sys_p = (
        "You are a precise 3D visual grounding screener given:\n"
        "1) Image 1: First-person RGB view with candidates labeled 1..N.\n"
        "2) Image 2: Heading-Up Top-Down BEV map rotated so the camera faces STRAIGHT UP "
        "(Image Left = Camera Left, Image Right = Camera Right). Numbers 1..N match Image 1.\n"
        "3) Image 3: Unmasked Close-Up Gallery showing each candidate 1..N from its clearest frame.\n"
        "4) A metric 3D Spatial Summary listing camera-frame ranks, sizes, heights, and nearest landmarks.\n"
        + multi_hint +
        "Keep internal reasoning concise and decisive. "
        "Reply ONLY JSON: {\"top_candidates\": [<int>, ...], \"pick\": <int>, \"confidence\": \"high|medium|low\", \"reason\": \"<short>\"}"
    )
    content = [
        {'type': 'text', 'text': 'Image 1 (First-Person Camera View):'},
        {'type': 'image', 'image': fp_path},
        {'type': 'text', 'text': 'Image 2 (Heading-Up BEV Map, Camera Faces UP):'},
        {'type': 'image', 'image': bev_path},
    ]
    if gallery_path and os.path.exists(gallery_path):
        content.append({'type': 'text', 'text': 'Image 3 (Unmasked True-Color Close-Up Gallery of Candidates 1..N):'})
        content.append({'type': 'image', 'image': gallery_path})
    content.append({
        'type': 'text',
        'text': spatial_table + f'\n\nTarget Description: "{desc}"\nReturn ONLY JSON with top_candidates (1..{max_id}, max {eff_k}), pick, confidence, reason.',
    })
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': content},
    ]
    for _ in range(2):
        out = client.response(msgs)
        top_cands, pick, conf, why = parse_shortlist(out, max_id, max_k=eff_k)
        if 1 <= pick <= max_id and top_cands:
            return top_cands, pick, conf, why
        msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': out or ''}]})
        msgs.append({'role': 'user', 'content': [{'type': 'text', 'text': f'Output ONLY JSON with "top_candidates" in 1..{max_id} and "pick".'}]})
    return ([1] if max_id >= 1 else []), 0, 'low', ''


def build_pairwise_finalist_table(pts_aligned, inst, finalist_cids, target_key, T_d2w, axis, all_order=None, info=None):
    """构建针对决赛候选的全局排名 + 精密 3D 空间与两两差值对照表。"""
    cam_pos, fwd_2d, right_2d = compute_heading_basis(T_d2w, axis, info=info)
    cam_xy = cam_pos[:2]
    z_floor = float(np.percentile(pts_aligned[:, 2], 2)) if pts_aligned is not None and len(pts_aligned) > 0 else 0.0

    global_ranks = {}
    n_all = len(all_order) if all_order else 0
    if all_order and n_all > len(finalist_cids):
        g_meta = []
        for ocid in all_order:
            if ocid not in inst or len(inst[ocid]['pts_aligned']) == 0:
                continue
            op = inst[ocid]['pts_aligned']
            omn, omx = op.min(axis=0), op.max(axis=0)
            octr = (omn + omx) * 0.5
            ohxy = to_heading_xy(octr[:2][None, :], cam_xy, right_2d, fwd_2d)[0]
            g_meta.append((int(ocid), float(ohxy[0]), float(ohxy[1])))
        if g_meta:
            g_lr = {x[0]: rk for rk, x in enumerate(sorted(g_meta, key=lambda t: t[1]), 1)}
            g_rl = {x[0]: rk for rk, x in enumerate(sorted(g_meta, key=lambda t: -t[1]), 1)}
            g_fb = {x[0]: rk for rk, x in enumerate(sorted(g_meta, key=lambda t: t[2]), 1)}
            n_all = len(g_meta)
            for ocid, _, _ in g_meta:
                global_ranks[ocid] = (g_lr[ocid], g_rl[ocid], g_fb[ocid])

    final_set = set(finalist_cids)
    others = []
    for oid_k, v in inst.items():
        if oid_k in final_set or int(oid_k) < 100:
            continue
        lbl = v['label'].lower().strip()
        if not lbl or lbl in ('wall', 'floor', 'ceiling'):
            continue
        p = v['pts_aligned']
        if len(p) == 0:
            continue
        mn, mx = p.min(axis=0), p.max(axis=0)
        ctr = (mn + mx) * 0.5
        hxy = to_heading_xy(ctr[:2][None, :], cam_xy, right_2d, fwd_2d)[0]
        others.append((lbl, ctr, mn, mx, hxy))

    meta = []
    for cid in finalist_cids:
        p = inst[cid]['pts_aligned']
        mn, mx = p.min(axis=0), p.max(axis=0)
        ctr = (mn + mx) * 0.5
        sz = mx - mn
        hxy = to_heading_xy(ctr[:2][None, :], cam_xy, right_2d, fwd_2d)[0]
        dist_cam = float(np.linalg.norm(ctr - cam_pos))
        z0 = max(0.0, float(mn[2] - z_floor))
        z1 = max(0.0, float(mx[2] - z_floor))

        near = []
        lm_dists = {}
        for lbl, octr, omn, omx, ohxy in others:
            gap = np.maximum(0.0, np.maximum(mn - omx, omn - mx))
            d_surf = float(np.linalg.norm(gap))
            d_ctr = float(np.linalg.norm(ctr - octr))
            dx = float(hxy[0] - ohxy[0])
            dy = float(hxy[1] - ohxy[1])
            dz = float(ctr[2] - octr[2])
            dirs = []
            if abs(dx) > 0.25:
                dirs.append("right of" if dx > 0 else "left of")
            if abs(dy) > 0.25:
                dirs.append("behind" if dy > 0 else "in front of")
            if dz < -0.35 and d_surf < 0.35:
                dirs.append("under")
            elif dz > 0.35 and d_surf < 0.35:
                dirs.append("above")
            rel = "/".join(dirs) if dirs else "next to"
            near.append((d_surf, d_ctr, lbl, rel))
            if lbl not in lm_dists or d_surf < lm_dists[lbl]:
                lm_dists[lbl] = d_surf
        near.sort(key=lambda x: (x[0], x[1]))
        top3 = [f"{rel} {lbl} ({d_s:.2f}m)" for d_s, _, lbl, rel in near[:3]]
        meta.append({
            'id': int(cid),
            'ctr': ctr,
            'hx': float(hxy[0]),
            'hy': float(hxy[1]),
            'dist_cam': dist_cam,
            'sz': sz,
            'z0': z0,
            'z1': z1,
            'near': top3,
            'lm_dists': lm_dists,
        })

    lr_sorted = [m['id'] for m in sorted(meta, key=lambda x: x['hx'])]
    fb_sorted = [m['id'] for m in sorted(meta, key=lambda x: x['hy'])]
    lines = [
        f"Focused 3D Finalist Comparison (Camera-Heading Frame; Finalists={finalist_cids}):",
        f"- Left-to-Right among finalists: {lr_sorted}",
        f"- Near-to-Far among finalists: {fb_sorted}",
    ]
    for m in meta:
        s = m['sz']
        gr = global_ranks.get(m['id'])
        gr_txt = f"global_rank={gr[0]}/{n_all} from LEFT, {gr[1]}/{n_all} from RIGHT, {gr[2]}/{n_all} near-to-far; " if gr else ""
        lines.append(
            f"- Candidate #{m['id']}: {gr_txt}cam_dist={m['dist_cam']:.2f}m, pos(right={m['hx']:+.2f}m, fwd={m['hy']:+.2f}m), "
            f"size={s[0]:.2f}x{s[1]:.2f}x{s[2]:.2f}m, height={m['z0']:.2f}-{m['z1']:.2f}m; "
            f"nearest landmarks: {', '.join(m['near']) if m['near'] else 'none'}"
        )

    lines.append("Pairwise 3D Differences:")
    shared_lms = sorted({lbl for m in meta for lbl in m['lm_dists']})[:6]
    for i in range(len(meta)):
        for j in range(i + 1, len(meta)):
            a, b = meta[i], meta[j]
            dx = a['hx'] - b['hx']
            dy = a['hy'] - b['hy']
            dz = float(a['ctr'][2] - b['ctr'][2])
            sep = float(np.linalg.norm(a['ctr'] - b['ctr']))
            lr_txt = f"#{a['id']} is {abs(dx):.2f}m {'right' if dx >= 0 else 'left'} of #{b['id']}"
            fb_txt = f"{abs(dy):.2f}m {'farther' if dy >= 0 else 'closer'}"
            ud_txt = f"{abs(dz):.2f}m {'higher' if dz >= 0 else 'lower'}"
            lm_notes = []
            for lbl in shared_lms:
                da = a['lm_dists'].get(lbl, None)
                db = b['lm_dists'].get(lbl, None)
                if da is not None and db is not None:
                    lm_notes.append(f"dist to {lbl}: #{a['id']}={da:.2f}m vs #{b['id']}={db:.2f}m")
            extra = ("; " + "; ".join(lm_notes)) if lm_notes else ""
            lines.append(f"- #{a['id']} vs #{b['id']} (sep={sep:.2f}m): {lr_txt}, {fb_txt}, {ud_txt}{extra}")
    return "\n".join(lines)


def ask_b4_finalists(client, wide_ctx_path, focused_bev_path, pairwise_table, desc, finalist_ids, fp_path=None, alt_fp_path=None, return_quality=False):
    """Stage 2 Pass 2：纯净空间终审裁决（已剥离 match_quality 自评干扰，仅专注多目标几何与外观判别）。"""
    ask_b4_finalists._last_match_quality = (desc, 'strong')
    id_str = ", ".join(str(x) for x in finalist_ids)
    has_fp = bool(fp_path and os.path.exists(fp_path))
    has_alt_fp = bool(alt_fp_path and os.path.exists(alt_fp_path))
    if has_fp and has_alt_fp:
        img3_desc = (
            "3) Image 3: Primary first-person full-room RGB view with candidates labeled 1..N for global visual alignment.\n"
            "4) Image 4: Complementary first-person RGB view from a distinct camera angle with matching candidate IDs 1..N to resolve occlusions.\n"
            "5) Global + Pairwise 3D Comparison metrics (each finalist's global left-to-right/near-to-far rank across ALL N candidates, plus pairwise deltas and shared landmark distances).\n"
        )
    elif has_fp:
        img3_desc = (
            "3) Image 3: First-person full-room RGB view with candidates labeled 1..N for global visual alignment.\n"
            "4) Global + Pairwise 3D Comparison metrics (each finalist's global left-to-right/near-to-far rank across ALL N candidates, plus pairwise deltas and shared landmark distances).\n"
        )
    else:
        img3_desc = (
            "3) Global + Pairwise 3D Comparison metrics (each finalist's global left-to-right/near-to-far rank across ALL N candidates, plus pairwise deltas and shared landmark distances).\n"
        )
    sys_p = (
        f"You are a high-precision 3D visual grounding judge choosing between ONLY the {len(finalist_ids)} finalist candidates [{id_str}].\n"
        "You are given:\n"
        "1) Image 1: 2-View Wide-Context True-Color HD crops showing each finalist #k in 2 diverse angles labeled #k V1 and #k V2, "
        "preserving exact textures, color, attached items, and surrounding furniture/walls WITHOUT color overlay.\n"
        "2) Image 2: Full-Context Heading-Up BEV map highlighting finalists in vivid colors while showing all other same-class candidates in muted gray for global row/ordinal context (Camera faces UP: Image Left = Camera Left, Image Right = Camera Right).\n"
        + img3_desc +
        f"Carefully verify every spatial relation, ordinal position (e.g., 2nd from right), landmark adjacency, and fine visual attribute in the description and choose ONE ID from [{id_str}]. "
        "Inspect ALL finalists equally without assuming the first listed ID is best. "
        "If two finalists are adjacent/overlapping fragments of the same single object (e.g. one bathtub, couch, or table split in two), prefer the larger, more complete 3D bounding box matching the whole object. "
        "Keep reasoning concise and decisive.\n"
        "Reply ONLY JSON: {\"pick\": <exact finalist integer ID>, \"reason\": \"<short>\"}"
    )
    content = [
        {'type': 'text', 'text': f'Image 1 (2-View 2.2x Wide-Context True-Color HD Crops of Finalists [{id_str}]):'},
        {'type': 'image', 'image': wide_ctx_path},
        {'type': 'text', 'text': 'Image 2 (Full-Context Focused Heading-Up BEV Map, Vivid=Finalists, Gray=Siblings, Camera Faces UP):'},
        {'type': 'image', 'image': focused_bev_path},
    ]
    if has_fp:
        content.append({'type': 'text', 'text': 'Image 3 (First-Person Full-Room RGB View):'})
        content.append({'type': 'image', 'image': fp_path})
        if has_alt_fp:
            content.append({'type': 'text', 'text': 'Image 4 (Complementary First-Person RGB View from Distinct Angle):'})
            content.append({'type': 'image', 'image': alt_fp_path})
    content.append({
        'type': 'text',
        'text': pairwise_table + f'\n\nTarget Description: "{desc}"\nChoose ONE integer ID from [{id_str}]. Return ONLY JSON: {{"pick": <id>, "reason": "<short>"}}',
    })
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': content},
    ]
    max_id = max(finalist_ids) if finalist_ids else 1
    valid_set = set(finalist_ids)
    for _ in range(2):
        out = client.response(msgs)
        pick, why = parse_pick(out, max_id)
        if pick in valid_set:
            ask_b4_finalists._last_match_quality = (desc, 'strong')
            return (pick, why, 'strong') if return_quality else (pick, why)
        msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': out or ''}]})
        msgs.append({'role': 'user', 'content': [{'type': 'text', 'text': f'Invalid ID. Pick ONLY one integer from [{id_str}]. Output ONLY JSON: {{"pick": <id>, "reason": "<short>"}}'}]})
    return (finalist_ids[0], 'fallback_first_finalist', 'strong') if return_quality else (finalist_ids[0], 'fallback_first_finalist')


def ask_single_cluster_verify(client, wide_ctx_path, desc, cand_id=1):
    """独立无偏误二元核验（关思考快速核验）：仅看胜出候选 #cand_id 的 2 视角原色广角特写，严格核对类别、颜色、关键外观与近邻地标，明显不符时返回 mismatch 触发 Pillar 2 救援。"""
    sys_p = (
        f"You are an independent, strict quality-control verifier inspecting ONLY the single boxed candidate #{cand_id} in this 2-view wide-context true-color crop.\n"
        "You did NOT make this selection; be skeptical and check whether the boxed object truly matches ALL key facts in the Target Description:\n"
        "1) Object category/type (e.g. bookshelf vs cabinet, pillow vs chair, end table vs desk, door vs wall).\n"
        "2) Explicit color, material, or distinctive visual attributes.\n"
        "3) Immediate surrounding context/landmarks visible in the wide crop.\n"
        "Output \"match_quality\": \"mismatch\" if the boxed object clearly fails ANY of (1)-(3) (meaning the initial detector missed or mis-segmented the true target).\n"
        "Output \"match_quality\": \"strong\" ONLY if the boxed object genuinely matches the description.\n"
        "Reply ONLY JSON: {\"match_quality\": \"strong|mismatch\", \"reason\": \"<short>\"}"
    )
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': [
            {'type': 'image', 'image': wide_ctx_path},
            {'type': 'text', 'text': f'Target Description: "{desc}"\nDoes the boxed object #{cand_id} truly match? Return ONLY JSON: {{"match_quality": "strong|mismatch", "reason": "<short>"}}'},
        ]},
    ]
    old_think = os.environ.get('TAB_THINKING')
    old_max = os.environ.get('TAB_API_MAX_TOKENS')
    try:
        os.environ['TAB_THINKING'] = '0'
        os.environ['TAB_API_MAX_TOKENS'] = '128'
        out = client.response(msgs)
    finally:
        if old_think is None:
            os.environ.pop('TAB_THINKING', None)
        else:
            os.environ['TAB_THINKING'] = old_think
        if old_max is None:
            os.environ.pop('TAB_API_MAX_TOKENS', None)
        else:
            os.environ['TAB_API_MAX_TOKENS'] = old_max
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', out or '', re.S))):
        try:
            d = json.loads(m.group(0))
            mq = str(d.get('match_quality', 'strong')).strip().lower()
            if mq in ('strong', 'mismatch'):
                return mq, str(d.get('reason', ''))[:80]
        except Exception:
            continue
    return 'strong', ''


def ask_rescue_frames(client, contact_sheet_path, desc, n_tiles=16):
    """v5.0 Pillar 2 主动视觉救援第一步：让 VLM 审阅 16 宫格全房间缩略图，选出最可能看清目标的 1..3 帧索引及更准的 2D 分割名词。"""
    sys_p = (
        f"You are a 3D active visual search agent inspecting a {n_tiles}-tile Room Contact Sheet labeled F1..F{n_tiles}.\n"
        "The initial fast 3D candidate pool missed or mis-segmented the target object described below.\n"
        f"1) Pick up to 3 tile numbers (1..{n_tiles}, best-first) where the described target object and its landmarks are MOST clearly visible.\n"
        "2) Also suggest a clean 1-2 word open-vocabulary noun \"seg_prompt\" best suited to detect the exact target in those frames.\n"
        "Keep reasoning concise.\n"
        f"Reply ONLY JSON: {{\"frames\": [<int 1..{n_tiles}>, ...], \"seg_prompt\": \"<clean 1-2 word noun>\", \"reason\": \"<short>\"}}"
    )
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': [
            {'type': 'image', 'image': contact_sheet_path},
            {'type': 'text', 'text': f'Target Description: "{desc}"\nReturn ONLY JSON: {{"frames": [<1..{n_tiles}>, ...], "seg_prompt": "<noun>", "reason": "<short>"}}'},
        ]},
    ]
    out = client.response(msgs)
    frames, seg_p, why = [], '', ''
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', out or '', re.S))):
        try:
            d = json.loads(m.group(0))
            for x in (d.get('frames') or []):
                try:
                    xi = int(re.sub(r'[^0-9]', '', str(x)))
                except Exception:
                    continue
                if 1 <= xi <= int(n_tiles) and xi not in frames:
                    frames.append(xi)
            seg_p = str(d.get('seg_prompt', '') or '').strip().lower()
            why = str(d.get('reason', ''))[:80]
            if frames or seg_p:
                break
        except Exception:
            continue
    if not frames:
        for num in re.findall(r'F?(\d{1,2})\b', out or ''):
            xi = int(num)
            if 1 <= xi <= int(n_tiles) and xi not in frames:
                frames.append(xi)
    return frames[:3], seg_p, why


def ask_rescue_mask_pick(client, boxed_img_path, desc, n_boxes):
    """v5.0 Pillar 2 主动视觉救援第二步：让 VLM 在高分辨率单帧无遮挡框选图 #1..#M 中确认哪个框精确框住目标（0=不在本帧）。"""
    sys_p = (
        f"You are verifying candidate bounding boxes #1..#{n_boxes} in a single full-resolution RGB view.\n"
        "Pick the SINGLE box number that tightly matches the described target object and its spatial/attribute constraints.\n"
        "If none of the boxes shows the target (or it is not visible in this view), return \"pick\": 0.\n"
        f"Reply ONLY JSON: {{\"pick\": <0..{n_boxes}>, \"reason\": \"<short>\"}}"
    )
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': [
            {'type': 'image', 'image': boxed_img_path},
            {'type': 'text', 'text': f'Target Description: "{desc}"\nReturn ONLY JSON: {{"pick": <0..{n_boxes}>, "reason": "<short>"}}'},
        ]},
    ]
    out = client.response(msgs)
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', out or '', re.S))):
        try:
            d = json.loads(m.group(0))
            if 'pick' in d:
                p = int(d['pick'])
                if 0 <= p <= int(n_boxes):
                    return p, str(d.get('reason', ''))[:80]
        except Exception:
            continue
    m = re.search(r'"?pick"?\s*[:=]\s*(\d{1,2})', out or '', re.I)
    if m:
        p = int(m.group(1))
        if 0 <= p <= int(n_boxes):
            return p, ''
    return 0, ''


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    from agent.client import Client
    from agent.tools.sub_tools import load_extrinsics
    client = Client(os.environ.get('RC_MODEL', 'api:qwen3.5-35b-a3b'))

    os.makedirs(IMGDIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    done.add(int(json.loads(line)['idx']))
    idx_list.sort(key=lambda i: (anno[i]['scene_id'], i))
    print(f"[b4:{B4_MODE}] total={len(idx_list)}, skipped_done={len(done)}", flush=True)
    fout = open(OUT, 'a', encoding='utf-8')
    cache = {}
    f_badge = load_font(22)

    for n, idx in enumerate(idx_list, 1):
        if idx in done:
            continue
        for _att in range(3):
            try:
                a = anno[idx]
                scene, oid, desc = a['scene_id'], int(a['object_id']), a['description']
                if scene not in cache:
                    cache.clear()
                    cache[scene] = load_scene_bundle(scene)
                sb = cache[scene]
                inst, info, axis = sb['inst'], sb['info'], sb['axis']
                if oid not in inst:
                    rec_sk = {'idx': idx, 'skip': 'oid_missing'}
                    if 'easy_or_hard' in a:
                        rec_sk['easy_or_hard'] = a['easy_or_hard']
                    if 'dep_or_indep' in a:
                        rec_sk['dep_or_indep'] = a['dep_or_indep']
                    fout.write(json.dumps(rec_sk, ensure_ascii=False) + '\n')
                    fout.flush()
                    break

                key = inst[oid]['label'].lower().split()[0]
                siblings = [i for i, v in inst.items() if i != oid and v['label'].lower().split()[0] == key]
                cand_ids = sorted([oid] + siblings[:7])
                if len(cand_ids) < 2:
                    rec_sk = {'idx': idx, 'skip': 'single_instance'}
                    if 'easy_or_hard' in a:
                        rec_sk['easy_or_hard'] = a['easy_or_hard']
                    if 'dep_or_indep' in a:
                        rec_sk['dep_or_indep'] = a['dep_or_indep']
                    fout.write(json.dumps(rec_sk, ensure_ascii=False) + '\n')
                    fout.flush()
                    break

                frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
                step = max(1, len(frames) // 24)
                best = None
                for f in frames[::step][:24]:
                    ext = f.replace('.jpg', '.txt')
                    if not os.path.exists(ext):
                        continue
                    T = load_extrinsics(ext)
                    if hasattr(T, 'cpu'):
                        T = T.cpu().numpy()
                    T = np.asarray(T, float)
                    if not np.isfinite(T).all():
                        continue
                    projs, vis, tot = {}, 0, 0
                    for cid in cand_ids:
                        u, v = project_raw(inst[cid]['pts_raw'], T, info)
                        projs[cid] = (u, v)
                        if len(u) >= 30:
                            vis += 1
                        tot += min(len(u), 400)
                    if len(projs[oid][0]) < 30:
                        continue
                    if best is None or (vis, tot) > (best['vis'], best['tot']):
                        best = {'f': f, 'T': T, 'projs': projs, 'vis': vis, 'tot': tot}

                if best is None or best['vis'] < 2:
                    rec_sk = {'idx': idx, 'skip': 'gt_not_rendered'}
                    if 'easy_or_hard' in a:
                        rec_sk['easy_or_hard'] = a['easy_or_hard']
                    if 'dep_or_indep' in a:
                        rec_sk['dep_or_indep'] = a['dep_or_indep']
                    fout.write(json.dumps(rec_sk, ensure_ascii=False) + '\n')
                    fout.flush()
                    break

                base = Image.open(best['f']).convert('RGB')
                over = base.copy()
                dr = ImageDraw.Draw(over)
                order = []
                for cid in cand_ids:
                    u, v = best['projs'][cid]
                    if len(u) < 30:
                        continue
                    order.append(cid)
                    c = COLORS[(len(order) - 1) % len(COLORS)]
                    for du in range(-1, 2):
                        for dv in range(-1, 2):
                            dr.point(list(zip((u + du).astype(int), (v + dv).astype(int))), fill=c)
                    dr.rectangle([int(u.min()), int(v.min()), int(u.max()), int(v.max())], outline=c, width=3)

                if len(order) < 2 or oid not in order:
                    rec_sk = {'idx': idx, 'skip': 'gt_not_rendered'}
                    if 'easy_or_hard' in a:
                        rec_sk['easy_or_hard'] = a['easy_or_hard']
                    if 'dep_or_indep' in a:
                        rec_sk['dep_or_indep'] = a['dep_or_indep']
                    fout.write(json.dumps(rec_sk, ensure_ascii=False) + '\n')
                    fout.flush()
                    break

                fp_img = Image.blend(base, over, 0.55)
                d2 = ImageDraw.Draw(fp_img)
                for i, cid in enumerate(order):
                    u, v = best['projs'][cid]
                    tx, ty = float(u.mean()), float(np.percentile(v, 5))
                    d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
                    d2.text((tx - 8, ty - 12), str(i + 1), fill=(255, 255, 0), font=f_badge)

                fp_path = os.path.join(IMGDIR, f'q{idx:03d}_fp.jpg')
                fp_img.save(fp_path, quality=92)

                bev_path = None
                if B4_MODE in ('heading_bev', 'full'):
                    bev_img = render_heading_bev(
                        sb['pts_aligned'], sb['cols_u8'], inst, order, key, best['T'], axis, size=800
                    )
                    bev_path = os.path.join(IMGDIR, f'q{idx:03d}_hbev.jpg')
                    bev_img.save(bev_path, quality=92)

                spatial_table = ''
                if B4_MODE in ('table_only', 'full'):
                    spatial_table = build_spatial_table(
                        sb['pts_aligned'], inst, order, key, best['T'], axis
                    )

                pick, why = ask_b4(client, fp_path, bev_path, spatial_table, desc, len(order), B4_MODE)
                gt_pos = order.index(oid) + 1
                ok = (pick == gt_pos)
                rec = {
                    'idx': idx,
                    'mode': B4_MODE,
                    'cls': inst[oid]['label'],
                    'frame': os.path.basename(best['f']),
                    'n_cand': len(order),
                    'random_p': round(1.0 / len(order), 4),
                    'pick': pick,
                    'gt_pos': gt_pos,
                    'ok': bool(ok),
                    'why': why,
                }
                if 'easy_or_hard' in a:
                    rec['easy_or_hard'] = a['easy_or_hard']
                if 'dep_or_indep' in a:
                    rec['dep_or_indep'] = a['dep_or_indep']
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fout.flush()
                print(f"[b4:{B4_MODE}] {n}/{len(idx_list)} idx={idx} 候选={len(order)} 选={pick} GT={gt_pos} "
                      f"{'✅' if ok else '❌'} | {why[:42]}", flush=True)
                if n > 5:
                    for p_rm in (fp_path, bev_path):
                        if p_rm:
                            try:
                                os.remove(p_rm)
                            except Exception:
                                pass
                break
            except Exception as e:
                import traceback
                print(f'[b4:{B4_MODE}] idx={idx} attempt={_att+1} 异常: {e}', flush=True)
                if _att < 2:
                    time.sleep(5)
                else:
                    traceback.print_exc()

    fout.close()
    print(f'[b4:{B4_MODE}] DONE', flush=True)


if __name__ == '__main__':
    main()
