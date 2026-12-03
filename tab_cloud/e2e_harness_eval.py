# -*- coding: utf-8 -*-
"""完全免训练、零 GT 泄露的端到端 3D Visual + Spatial Harness 评测管线（主会完整方法）

完整流程（不读任何 ScanNet 真值网格 .ply、真值实例 .segs/.aggregation 或真值类别名）：
  1. Query Parse（1 次纯文本 VLM）：从自然语言描述提取 target_class 与最多 2 个关键参照地标 anchor_classes。
  2. 多帧 SAM3 扫描（K=24 帧，fp16）：
     - 对 target_class 在 24 帧上切出全部 2D 候选掩码并反投影 3D；
     - 对 anchor_classes 在 8 帧上切出参照地标 3D 点云（用于无 GT 的 BEV 地标与空间关系表）。
  3. 前端视角共识 3D 实例聚类（view_consensus.py）：
     - 通过共视帧视角共识率把跨视角不同表面的 2D 掩码合并为统一的 3D 实例候选 1..N（最多保留 8 个）。
  4. 无 GT 最佳观测帧选择 + 纯 RGB-D 场景点云融合：
     - 从 24 帧中挑选能同时清晰看见最多聚类实例的第一人称 RGB 帧；
     - 直接从 24 帧原始 RGB-D 深度图融合场景彩色点云（同场景缓存复用），渲染相机朝上 Heading-Up BEV。
  5. 后端 B6 思考决策：
     - 输入：第一人称整帧 + Heading-Up BEV + 双向排名 3D 空间与开放地标表；
     - 输出：选中实例的 3D AABB 包围盒，并与 GT 计算 3D IoU（同时记录前端聚类神谕上界 oracle_iou）。
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
sys.path.insert(0, TAB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.tools.view_consensus import (  # noqa: E402
    build_frame_label_map,
    cluster_masks_view_consensus,
    fuse_rgbd_scene_cloud,
    project_aligned_to_frame,
)
from gt_b4_harness import (  # noqa: E402
    COLORS,
    load_font,
    render_heading_bev,
    build_spatial_table,
    ask_b4,
)


def iou_3d(g, p):
    g = np.asarray(g, dtype=float).reshape(-1)
    p = np.asarray(p, dtype=float).reshape(-1)
    if g.size != 6 or p.size != 6:
        return 0.0
    gmin, gmax = g[:3] - g[3:] / 2.0, g[:3] + g[3:] / 2.0
    pmin, pmax = p[:3] - p[3:] / 2.0, p[:3] + p[3:] / 2.0
    inter = np.maximum(0.0, np.minimum(gmax, pmax) - np.maximum(gmin, pmin))
    vi = float(inter.prod())
    if vi <= 0:
        return 0.0
    vg, vp = float(g[3:].prod()), float(p[3:].prod())
    den = vg + vp - vi
    return vi / den if den > 0 else 0.0


_BAD_ANCHORS = {
    'room', 'floor', 'wall', 'walls', 'corner', 'side', 'area', 'ground',
    'ceiling', 'middle', 'center', 'left', 'right', 'front', 'back', 'top',
    'bottom', 'end', 'row', 'line', 'other', 'object', 'space',
}


def parse_query_targets(client, description):
    """用 1 次纯文本调用从描述中提取目标类别名与最多 2 个可分割参照物体类别名（零 GT 依赖）。"""
    sys_p = (
        "Extract the main target object noun phrase and up to 2 distinct segmentable spatial anchor object nouns from a 3D grounding query. "
        "Keep phrases short and simple for open-vocabulary segmentation (e.g., 'chair', 'office chair', 'monitor', 'table', 'door', 'whiteboard', 'couch', 'bed', 'window', 'cabinet'). "
        "NEVER output generic structural words like 'room', 'wall', 'floor', 'corner', 'side', 'middle' as anchors. "
        "Return ONLY JSON: {\"target_class\": \"<short noun>\", \"anchors\": [\"<noun1>\", \"<noun2>\"]}"
    )
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': [{'type': 'text', 'text': f'Query: "{description}"'}]},
    ]
    old_think = os.environ.get('TAB_THINKING')
    old_max = os.environ.get('TAB_API_MAX_TOKENS')
    try:
        os.environ['TAB_THINKING'] = '0'
        os.environ['TAB_API_MAX_TOKENS'] = '256'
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
            tc = str(d.get('target_class', '')).strip().lower()
            raw_anc = [str(x).strip().lower() for x in (d.get('anchors') or []) if str(x).strip()]
            anc = [x for x in raw_anc if x not in _BAD_ANCHORS and x != tc]
            if not anc:
                anc = [x for x in ('table', 'door') if x != tc]
            if tc:
                return tc, anc[:2]
        except Exception:
            continue
    # 简单兜底
    return 'object', ['table', 'door']


def render_candidate_gallery(clusters, frames_meta, axis_inv, info, img_cache, out_path):
    """为每个候选实例 1..N 挑出自身可见像素最多的最佳帧，裁出无颜色掩码遮挡的原色高清特写拼图。"""
    n = len(clusters)
    if n == 0:
        return None
    cols = 4 if n >= 4 else n
    rows = (n + cols - 1) // cols
    cell_w, cell_h = 200, 180
    canvas = Image.new('RGB', (cols * cell_w, rows * cell_h + 26), (18, 18, 18))
    d_top = ImageDraw.Draw(canvas)
    f_hdr = load_font(14)
    f_tag = load_font(20)
    d_top.text(
        (8, 5),
        "Candidate True-Color Close-Up Gallery (Unmasked RGB crops from each candidate's clearest view)",
        fill=(235, 235, 235),
        font=f_hdr,
    )

    for idx_c, c in enumerate(clusters):
        pts = c['pts_aligned']
        best_crop = None
        best_cnt = -1
        best_box = None
        best_rgb_p = None
        for fm in frames_meta:
            u, v, _ = project_aligned_to_frame(pts, fm['T_d2w'], axis_inv, info, depth_m=fm['depth_m'])
            if len(u) > best_cnt:
                best_cnt = len(u)
                best_rgb_p = fm['rgb_path']
                if len(u) >= 5:
                    best_box = (int(u.min()), int(v.min()), int(u.max()), int(v.max()))

        r_i, c_i = divmod(idx_c, cols)
        ox, oy = c_i * cell_w, r_i * cell_h + 26
        border_col = COLORS[idx_c % len(COLORS)]

        if best_rgb_p is not None and best_box is not None:
            im = img_cache.get(best_rgb_p)
            if im is None:
                im = Image.open(best_rgb_p).convert('RGB')
            W, H = im.size
            x0, y0, x1, y1 = best_box
            bw, bh = max(20, x1 - x0), max(20, y1 - y0)
            pad_x, pad_y = int(bw * 0.35) + 16, int(bh * 0.35) + 16
            cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            cx1, cy1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
            crop = im.crop((cx0, cy0, cx1, cy1))
            # 画细框标出目标位置（不遮挡内部原色）
            cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
            scale = min((cell_w - 6) / cw, (cell_h - 6) / ch)
            nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
            crop_rs = crop.resize((nw, nh), Image.BILINEAR)
            bx0 = int((x0 - cx0) * scale)
            by0 = int((y0 - cy0) * scale)
            bx1 = int((x1 - cx0) * scale)
            by1 = int((y1 - cy0) * scale)
            dc = ImageDraw.Draw(crop_rs)
            dc.rectangle([bx0, by0, bx1, by1], outline=border_col, width=2)
            best_crop = crop_rs

        if best_crop is not None:
            px = ox + (cell_w - best_crop.size[0]) // 2
            py = oy + (cell_h - best_crop.size[1]) // 2
            canvas.paste(best_crop, (px, py))

        d_cell = ImageDraw.Draw(canvas)
        d_cell.rectangle([ox + 1, oy + 1, ox + cell_w - 2, oy + cell_h - 2], outline=border_col, width=2)
        tag = f"#{idx_c + 1}"
        tw = 36 if idx_c + 1 >= 10 else 28
        d_cell.rectangle([ox + 3, oy + 3, ox + 3 + tw, oy + 29], fill=(0, 0, 0), outline=border_col, width=2)
        d_cell.text((ox + 7, oy + 5), tag, fill=(255, 255, 0), font=f_tag)

    canvas.save(out_path, quality=92)
    return out_path


def scan_class_clusters(
    proc, model, frame_paths, frames_rgb_dep_ext, info, axis,
    cls_name, thresh=0.45, tau_vc=0.55, min_covis=2, max_clusters=8,
    sc_data=None,
):
    """对给定类别名扫描指定帧列表，执行 SAM3 分割 + 反投影 + 视角共识 3D 实例聚类（支持同场景缓存）。"""
    from agent.tools.diag_candidates import _mask_to_np
    from agent.tools.sub_tools import segment_mask

    cache_key = (cls_name, len(frames_rgb_dep_ext), round(thresh, 3), round(tau_vc, 3), min_covis, max_clusters)
    if sc_data is not None and cache_key in sc_data['cls_cache']:
        return sc_data['cls_cache'][cache_key]

    W_c, H_c = int(info['colorWidth']), int(info['colorHeight'])
    mask_nodes = []
    frames_meta = []
    fp_cache = sc_data['fp_cache'] if sc_data is not None else {}
    dep_cache = sc_data['dep_cache'] if sc_data is not None else {}
    img_cache = sc_data['img_cache'] if sc_data is not None else {}

    for f_i, (rgb_p, dep_p, T_d2w) in enumerate(frames_rgb_dep_ext):
        img = img_cache.get(rgb_p)
        if img is None:
            img = Image.open(rgb_p).convert('RGB')
            if sc_data is not None:
                img_cache[rgb_p] = img
        _, res = segment_mask(proc, model, img, cls_name, thresh)
        ms = res.get('masks') if isinstance(res, dict) else None
        sc = res.get('scores') if isinstance(res, dict) else None

        if rgb_p in dep_cache:
            dep_m = dep_cache[rgb_p]
        else:
            dep_m = None
            if os.path.exists(dep_p):
                d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
                if d_raw is not None:
                    dep_m = d_raw.astype(np.float32) / 1000.0
            if sc_data is not None:
                dep_cache[rgb_p] = dep_m

        local_masks = []
        if ms is not None and len(ms) > 0:
            if rgb_p in fp_cache:
                fp = fp_cache[rgb_p]
            else:
                fp = _safe_frame_points(rgb_p, dep_p, T_d2w, info, axis)
                if sc_data is not None:
                    fp_cache[rgb_p] = fp
            if fp is not None:
                pts_w, ui, vi, ch, cw = fp
                for sid in range(len(ms)):
                    m = _mask_to_np(ms[sid])
                    if m is None or m.sum() < 50:
                        continue
                    if m.shape[0] != ch or m.shape[1] != cw:
                        m = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                    sel = m[vi, ui]
                    if sel.sum() < 20:
                        continue
                    pts = pts_w[sel]
                    score = float(sc[sid]) if sc is not None and len(sc) > sid else 0.5
                    local_id = len(local_masks)
                    local_masks.append(m)
                    mask_nodes.append({
                        'frame_idx': f_i,
                        'local_id': local_id,
                        'pts': pts.astype(np.float32),
                        'score': score,
                    })

        lmap = build_frame_label_map(local_masks, H_c, W_c)
        frames_meta.append({
            'T_d2w': T_d2w,
            'label_map': lmap,
            'depth_m': dep_m,
            'rgb_path': rgb_p,
        })

    clusters = cluster_masks_view_consensus(
        mask_nodes, frames_meta, axis, info,
        tau_vc=tau_vc,
        min_covis=min_covis,
        min_cluster_frames=1,
    )
    # 候选较多时优先保留多视角稳健实例（>=2 帧），过滤单帧碎片噪声
    if len(clusters) > 6:
        multi_view = [c for c in clusters if int(c.get('n_frames', 1)) >= 2]
        if len(multi_view) >= 4:
            clusters = multi_view
    res_pair = (clusters[:max_clusters], frames_meta)
    if sc_data is not None:
        sc_data['cls_cache'][cache_key] = res_pair
    return res_pair


def _safe_frame_points(rgb_p, dep_p, T_d2w, info, axis, depth_scale=1000.0):
    """纯基于 rgb/depth/T_d2w/info/axis 的安全反投影，返回 (pts_aligned, u_c, v_c, H_c, W_c)。"""
    if not os.path.exists(dep_p):
        return None
    dep = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
    if dep is None:
        return None
    T_d2w = np.asarray(T_d2w, dtype=np.float64)
    if not np.isfinite(T_d2w).all():
        return None
    z = dep.astype(np.float32) / depth_scale
    H_d, W_d = z.shape
    ys, xs = np.mgrid[0:H_d, 0:W_d]
    valid = (z > 0.1) & (z < 8.0)
    if valid.sum() < 50:
        return None
    xv, yv, zv = xs[valid].astype(np.float64), ys[valid].astype(np.float64), z[valid].astype(np.float64)
    fx_d, fy_d = float(info['fx_depth']), float(info['fy_depth'])
    cx_d, cy_d = float(info['mx_depth']), float(info['my_depth'])
    pts_d = np.stack([(xv - cx_d) * zv / fx_d, (yv - cy_d) * zv / fy_d, zv, np.ones_like(zv)], axis=-1)

    if 'colorToDepthExtrinsics' in info:
        T_d2c = np.linalg.inv(np.asarray(info['colorToDepthExtrinsics'], dtype=np.float64).reshape(4, 4))
    else:
        T_d2c = np.eye(4, dtype=np.float64)
    pts_c = (T_d2c @ pts_d.T).T[:, :3]
    zc = pts_c[:, 2]
    fx_c, fy_c = float(info['fx_color']), float(info['fy_color'])
    cx_c, cy_c = float(info['mx_color']), float(info['my_color'])
    W_c, H_c = int(info['colorWidth']), int(info['colorHeight'])
    uc = np.round(pts_c[:, 0] * fx_c / np.where(zc > 0.05, zc, 1.0) + cx_c).astype(int)
    vc = np.round(pts_c[:, 1] * fy_c / np.where(zc > 0.05, zc, 1.0) + cy_c).astype(int)
    ok = (zc > 0.05) & (uc >= 0) & (uc < W_c) & (vc >= 0) & (vc < H_c)
    if ok.sum() < 30:
        return None
    pts_w = (T_d2w @ pts_d[ok].T).T[:, :3]
    pts_h = np.hstack([pts_w, np.ones((len(pts_w), 1), dtype=np.float64)])
    pts_al = (np.asarray(axis, dtype=np.float64) @ pts_h.T).T[:, :3].astype(np.float32)
    return pts_al, uc[ok], vc[ok], H_c, W_c


def run_single_query_e2e(
    idx, scene, desc, gt_bbox,
    proc, model, client,
    scene_dir, frames_root, out_img_dir,
    scene_cache, k_frames=24, thresh=0.45, tau_vc=0.55,
    max_clusters=14, use_gallery=True,
):
    from agent.tools.diag_candidates import _load_info
    from agent.tools.sub_tools import load_extrinsics
    from datasets.scanref import read_axis_alignment

    t0 = time.time()
    txt_p = os.path.join(scene_dir, scene, scene + '.txt')
    if scene not in scene_cache:
        scene_cache.clear()
        info = _load_info(txt_p)
        axis = np.asarray(read_axis_alignment(txt_p), dtype=np.float64)
        jpgs = sorted(glob.glob(os.path.join(frames_root, scene, '*.jpg')))
        step = max(1, len(jpgs) // k_frames)
        picked = jpgs[::step][:k_frames]
        triples = []
        for f in picked:
            ext = f.replace('.jpg', '.txt')
            dep = f.replace('.jpg', '.png')
            if not (os.path.exists(ext) and os.path.exists(dep)):
                continue
            T = load_extrinsics(ext)
            if hasattr(T, 'cpu'):
                T = T.cpu().numpy()
            T = np.asarray(T, dtype=np.float64)
            if np.isfinite(T).all():
                triples.append((f, dep, T))
        pts_scene, cols_scene = fuse_rgbd_scene_cloud(triples, info, axis, max_points=180000)
        scene_cache[scene] = {
            'info': info,
            'axis': axis,
            'triples': triples,
            'pts_scene': pts_scene,
            'cols_scene': cols_scene,
            'fp_cache': {},
            'dep_cache': {},
            'img_cache': {},
            'cls_cache': {},
        }

    sc_data = scene_cache[scene]
    info, axis, triples = sc_data['info'], sc_data['axis'], sc_data['triples']
    axis_inv = np.linalg.inv(axis)

    # 1) 纯文本 Query Parse（无 GT 类别名）
    target_cls, anchor_classes = parse_query_targets(client, desc)

    # 2) 前端 SAM3 + 视角共识 3D 实例聚类
    clusters, frames_meta = scan_class_clusters(
        proc, model, [t[0] for t in triples], triples, info, axis,
        target_cls, thresh=thresh, tau_vc=tau_vc, min_covis=2, max_clusters=max_clusters,
        sc_data=sc_data,
    )
    # 若阈值 0.45 没切出，自动降阈值 0.30 兜底
    if not clusters:
        clusters, frames_meta = scan_class_clusters(
            proc, model, [t[0] for t in triples], triples, info, axis,
            target_cls, thresh=0.30, tau_vc=0.45, min_covis=1, max_clusters=max_clusters,
            sc_data=sc_data,
        )
    if not clusters:
        return {
            'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
            'n_clusters': 0, 'oracle_iou': 0.0, 'pred_iou': 0.0,
            'pred_bbox': None, 'elapsed_s': round(time.time() - t0, 1),
            'error': 'no_clusters',
        }

    # 记录前端聚类上界（仅用于评估分析，绝不传入决策）
    cluster_ious = [iou_3d(gt_bbox, c['bbox']) for c in clusters]
    oracle_iou = float(max(cluster_ious))

    # 仅 1 个候选实例时直接输出，无需再调 VLM
    if len(clusters) == 1:
        pred_bbox = clusters[0]['bbox']
        return {
            'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
            'n_clusters': 1, 'pick': 1, 'oracle_iou': round(oracle_iou, 4),
            'pred_iou': round(cluster_ious[0], 4), 'pred_bbox': pred_bbox,
            'why': 'single_cluster', 'elapsed_s': round(time.time() - t0, 1),
        }

    # 3) 可选：在稀疏 8 帧上切出参照地标（无 GT）供 BEV 与 3D 空间表使用
    inst_dict = {}
    order = []
    for i, c in enumerate(clusters, 1):
        inst_dict[i] = {'label': target_cls, 'pts_aligned': c['pts_aligned']}
        order.append(i)

    anchor_triples = triples[::max(1, len(triples) // 12)][:12]
    next_id = 100
    for acls in anchor_classes:
        if acls == target_cls:
            continue
        aclusters, _ = scan_class_clusters(
            proc, model, [t[0] for t in anchor_triples], anchor_triples, info, axis,
            acls, thresh=0.40, tau_vc=0.50, min_covis=1, max_clusters=4,
            sc_data=sc_data,
        )
        for ac in aclusters:
            inst_dict[next_id] = {'label': acls, 'pts_aligned': ac['pts_aligned']}
            next_id += 1

    # 4) 无 GT 最佳观测帧选择：挑选能同时无遮挡看见最多聚类实例的第一人称帧
    best_frame = None
    for fm in frames_meta:
        T_d2w = fm['T_d2w']
        dep_m = fm['depth_m']
        projs, vis_cnt, tot_pts = {}, 0, 0
        for cid in order:
            u, v, _ = project_aligned_to_frame(inst_dict[cid]['pts_aligned'], T_d2w, axis_inv, info, depth_m=dep_m)
            projs[cid] = (u, v)
            if len(u) >= 20:
                vis_cnt += 1
            tot_pts += min(len(u), 300)
        if best_frame is None or (vis_cnt, tot_pts) > (best_frame['vis'], best_frame['tot']):
            best_frame = {'rgb_path': fm['rgb_path'], 'T': T_d2w, 'projs': projs, 'vis': vis_cnt, 'tot': tot_pts}

    # 渲染第一人称整帧 + Heading-Up BEV（均使用纯 RGB-D 融合点云与聚类实例）
    f_badge = load_font(22)
    base = Image.open(best_frame['rgb_path']).convert('RGB')
    over = base.copy()
    dr = ImageDraw.Draw(over)
    for i, cid in enumerate(order):
        u, v = best_frame['projs'][cid]
        if len(u) < 20:
            continue
        c = COLORS[i % len(COLORS)]
        for du in range(-1, 2):
            for dv in range(-1, 2):
                dr.point(list(zip((u + du).tolist(), (v + dv).tolist())), fill=c)
        dr.rectangle([int(u.min()), int(v.min()), int(u.max()), int(v.max())], outline=c, width=3)
    fp_img = Image.blend(base, over, 0.55)
    d2 = ImageDraw.Draw(fp_img)
    for i, cid in enumerate(order):
        u, v = best_frame['projs'][cid]
        if len(u) < 20:
            continue
        tx, ty = float(u.mean()), float(np.percentile(v, 5))
        d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
        d2.text((tx - 8, ty - 12), str(i + 1), fill=(255, 255, 0), font=f_badge)

    os.makedirs(out_img_dir, exist_ok=True)
    fp_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_fp.jpg')
    bev_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_hbev.jpg')
    gal_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_gal.jpg')
    fp_img.save(fp_path, quality=92)

    bev_img = render_heading_bev(
        sc_data['pts_scene'], sc_data['cols_scene'],
        inst_dict, order, target_cls.split()[0], best_frame['T'], axis, size=800,
    )
    bev_img.save(bev_path, quality=92)

    if use_gallery:
        render_candidate_gallery(clusters, frames_meta, axis_inv, info, sc_data['img_cache'], gal_path)
    else:
        gal_path = None

    spatial_table = build_spatial_table(
        sc_data['pts_scene'], inst_dict, order, target_cls.split()[0], best_frame['T'], axis,
    )

    # 5) 后端 B6 思考决策（三视图：FP + Heading-Up BEV + True-Color Candidate Gallery）
    pick, why = ask_b4(client, fp_path, bev_path, spatial_table, desc, len(order), mode='full', gallery_path=gal_path)
    chosen_idx = (pick - 1) if 1 <= pick <= len(clusters) else 0
    pred_bbox = clusters[chosen_idx]['bbox']
    pred_iou = float(cluster_ious[chosen_idx])

    return {
        'idx': idx,
        'scene_id': scene,
        'target_cls': target_cls,
        'anchors': anchor_classes,
        'n_clusters': len(clusters),
        'pick': pick,
        'oracle_iou': round(oracle_iou, 4),
        'pred_iou': round(pred_iou, 4),
        'pred_bbox': pred_bbox,
        'why': why,
        'elapsed_s': round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anno', default='/root/anno_250_with_gt.json')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--frames_dir', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--sam_path', default='/root/autodl-tmp/models/sam3')
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    ap.add_argument('--only_idx', default='')
    ap.add_argument('--out', default='/root/autodl-tmp/e2e_results/results_e2e.jsonl')
    ap.add_argument('--img_dir', default='/root/autodl-tmp/e2e_results/imgs')
    ap.add_argument('--k_frames', type=int, default=24)
    ap.add_argument('--thresh', type=float, default=0.45)
    ap.add_argument('--tau_vc', type=float, default=0.55)
    ap.add_argument('--max_clusters', type=int, default=14)
    ap.add_argument('--no_gallery', action='store_true')
    args = ap.parse_args()

    import torch
    from transformers import Sam3Processor, Sam3Model
    from agent.client import Client

    anno_list = json.load(open(args.anno, encoding='utf-8'))
    if args.only_idx:
        keep = {int(x) for x in args.only_idx.replace(' ', '').split(',') if x}
        anno_list = [a for a in anno_list if int(a['idx']) in keep]
    # 按场景分组排序，最大化同场景点云/反投影/SAM3 类别聚类缓存命中率
    anno_list.sort(key=lambda a: (a['scene_id'], int(a['idx'])))

    # 断点续跑
    done = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    done.add(int(json.loads(line)['idx']))
    print(f"[e2e] 目标={len(anno_list)} 条，已完成跳过={len(done)} 条", flush=True)

    proc = Sam3Processor.from_pretrained(args.sam_path)
    model = Sam3Model.from_pretrained(args.sam_path, dtype=torch.float16).to('cuda:0').eval()
    client = Client(args.model)

    scene_cache = {}
    fout = open(args.out, 'a', encoding='utf-8')
    for n, a in enumerate(anno_list, 1):
        idx = int(a['idx'])
        if idx in done:
            continue
        for _attempt in range(3):
            try:
                rec = run_single_query_e2e(
                    idx, a['scene_id'], a['description'], a['gt_bbox'],
                    proc, model, client,
                    args.scene_dir, args.frames_dir, args.img_dir,
                    scene_cache, k_frames=args.k_frames, thresh=args.thresh, tau_vc=args.tau_vc,
                    max_clusters=args.max_clusters, use_gallery=(not args.no_gallery),
                )
                rec['type'] = a.get('type', 'unknown')
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fout.flush()
                print(
                    f"[e2e] {n}/{len(anno_list)} idx={idx:3d} cls={rec['target_cls']:12s} "
                    f"簇={rec['n_clusters']} 选={rec.get('pick',0)} IoU={rec['pred_iou']:.3f} "
                    f"(神谕={rec['oracle_iou']:.3f}) {rec['elapsed_s']}s",
                    flush=True,
                )
                if n > 12:
                    for suf in ('_fp.jpg', '_hbev.jpg', '_gal.jpg'):
                        p_rm = os.path.join(args.img_dir, f'e2e_q{idx:03d}{suf}')
                        if os.path.exists(p_rm):
                            try:
                                os.remove(p_rm)
                            except Exception:
                                pass
                break
            except Exception as e:
                import traceback
                print(f"[e2e] idx={idx} 第{_attempt+1}次异常: {e}", flush=True)
                if _attempt < 2:
                    time.sleep(5)
                else:
                    traceback.print_exc()

    fout.close()
    print("[e2e] DONE", flush=True)


if __name__ == '__main__':
    main()
