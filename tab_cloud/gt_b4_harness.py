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


def compute_heading_basis(T_d2w, axis):
    """计算水平面相机朝向基向量：
    - cam_pos_xy: 相机在对齐世界系中的 XY 位置
    - fwd_2d: 相机水平前向单位向量（映射为 Heading-Up BEV 的正上方 +Y）
    - right_2d: 相机水平右向单位向量（映射为 Heading-Up BEV 的正右方 +X）
    """
    T_aligned = axis @ np.asarray(T_d2w, dtype=np.float64)
    cam_pos = T_aligned[:3, 3]
    fwd = T_aligned[:3, 2].copy()
    fwd_xy = fwd[:2]
    norm = float(np.linalg.norm(fwd_xy))
    if norm < 1e-5:
        fwd_2d = np.array([0.0, 1.0], dtype=np.float64)
    else:
        fwd_2d = fwd_xy / norm
    # 右手系俯视：若 fwd_2d=(fx, fy) 指向屏幕上方，则屏幕右方为 (fy, -fx)
    right_2d = np.array([fwd_2d[1], -fwd_2d[0]], dtype=np.float64)
    return cam_pos, fwd_2d, right_2d


def to_heading_xy(pts_xy, cam_pos_xy, right_2d, fwd_2d):
    """将对齐世界系 XY 点投影到相机朝上平面坐标 (hx=右, hy=前)。"""
    d = pts_xy - cam_pos_xy[None, :]
    hx = d @ right_2d
    hy = d @ fwd_2d
    return np.stack([hx, hy], axis=-1)


def render_heading_bev(pts_aligned, cols_u8, inst, order, target_key, T_d2w, axis, size=800):
    """相机朝上（Heading-Up）正交俯视 BEV：
    旋转整个房间使第一人称相机视线恒指正上方（12 点钟方向），彻底消除 VLM 的心智旋转负担。
    """
    cam_pos, fwd_2d, right_2d = compute_heading_basis(T_d2w, axis)
    cam_xy = cam_pos[:2]

    z_floor = float(np.percentile(pts_aligned[:, 2], 2))
    z_ceil = z_floor + 2.15
    keep = pts_aligned[:, 2] <= z_ceil
    pts = pts_aligned[keep]
    cols = cols_u8[keep]
    if len(pts) < 100:
        pts, cols = pts_aligned, cols_u8
    if len(pts) > 250000:
        idx_sub = np.linspace(0, len(pts) - 1, 250000, dtype=int)
        pts, cols = pts[idx_sub], cols[idx_sub]

    hxy = to_heading_xy(pts[:, :2], cam_xy, right_2d, fwd_2d)
    xmin, ymin = float(np.percentile(hxy[:, 0], 0.5)), float(np.percentile(hxy[:, 1], 0.5))
    xmax, ymax = float(np.percentile(hxy[:, 0], 99.5)), float(np.percentile(hxy[:, 1], 99.5))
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

    cand_centers = []
    for i, cid in enumerate(order):
        c = COLORS[i % len(COLORS)]
        cpts = inst[cid]['pts_aligned']
        chxy = to_heading_xy(cpts[:, :2], cam_xy, right_2d, fwd_2d)
        cpx, cpy = hxy_to_px(chxy)
        cm = (cpx >= 2) & (cpx < size - 2) & (cpy >= 2) & (cpy < size - 2)
        cpx, cpy = cpx[cm], cpy[cm]
        if len(cpx) == 0:
            cand_centers.append(None)
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                dr.point(list(zip((cpx + dx).tolist(), (cpy + dy).tolist())), fill=c)
        x0, y0, x1, y1 = int(cpx.min()), int(cpy.min()), int(cpx.max()), int(cpy.max())
        dr.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=c, width=3)
        cand_centers.append((int(np.mean(cpx)), int(np.mean(cpy)), c))

    img = Image.blend(img, over, 0.65)
    d2 = ImageDraw.Draw(img)
    f_badge = load_font(20)
    f_lm = load_font(14)

    # 标注最多 8 个主要非目标地标（开放词汇地标 <=15 个时全部保留，不被词表误过滤）
    landmarks = []
    order_set = set(order)
    non_target_cnt = sum(1 for oid_k in inst if oid_k not in order_set)
    allow_all_open_vocab = non_target_cnt <= 15
    for oid_k, v in inst.items():
        if oid_k in order_set:
            continue
        lbl = v['label'].lower().strip()
        first_w = lbl.split()[0] if lbl else ''
        if first_w == target_key:
            continue
        if allow_all_open_vocab or any(kw in lbl for kw in LANDMARK_KEYWORDS):
            landmarks.append((len(v['pts_aligned']), lbl, v['pts_aligned']))
    landmarks.sort(key=lambda x: x[0], reverse=True)
    placed_lm = []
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
        tw = len(lbl) * 8 + 8
        d2.rectangle([cx_l - tw // 2, cy_l - 9, cx_l + tw // 2, cy_l + 9], fill=(20, 20, 20))
        d2.text((cx_l - tw // 2 + 4, cy_l - 8), lbl, fill=(220, 220, 220), font=f_lm)

    # 相机位置恒在 (0, 0)，朝向恒指正上方 (0, +0.85)
    pts_cam_h = np.array([
        [0.0, 0.0],
        [0.0, 0.85],
        [-0.35, 0.55],
        [0.35, 0.55],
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

    # 候选编号徽章
    for i, center in enumerate(cand_centers):
        if center is None:
            continue
        cx_i, cy_i, c = center
        s_num = str(i + 1)
        bw = 18 if len(s_num) >= 2 else 14
        dx_t = 12 if len(s_num) >= 2 else 7
        d2.rectangle([cx_i - bw, cy_i - 14, cx_i + bw, cy_i + 14], fill=(0, 0, 0), outline=c, width=2)
        d2.text((cx_i - dx_t, cy_i - 11), s_num, fill=(255, 255, 0), font=f_badge)

    # 四向对齐提示条
    d2.rectangle([0, 0, size, 26], fill=(15, 15, 15))
    d2.text((10, 5), "Heading-Up BEV (Camera faces UP: Image Left = Camera Left, Image Right = Camera Right)",
            fill=(235, 235, 235), font=f_lm)
    return img


def build_spatial_table(pts_aligned, inst, order, target_key, T_d2w, axis):
    """构建无 GT 泄露的显式 3D 空间与地标关系表：
    每个候选 1..N 包含：
      - 相机朝上系左右排序（1=最左 .. N=最右）与距相机水平距离
      - 三维包围盒尺寸 (W x D x H) 与离地高度 (z_min..z_max)
      - 最近的 3 个非目标物体/地标及 3D 中心距离和相机系相对方位
    """
    cam_pos, fwd_2d, right_2d = compute_heading_basis(T_d2w, axis)
    cam_xy = cam_pos[:2]
    z_floor = float(np.percentile(pts_aligned[:, 2], 2))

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
