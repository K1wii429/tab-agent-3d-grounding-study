# -*- coding: utf-8 -*-
"""免训练视角共识 3D 实例聚类模块（View-Consensus 3D Instance Clustering）

核心思想（借鉴 CVPR MaskClustering 视角共识图，纯 NumPy/Open3D 实现，零 3D 训练、零 MinkowskiEngine）：
  此前体素并查集（mask_consolidate.py）在 93 个掩码上只能聚成 45-70 簇，根因在于：
  同一物理物体在不同视角下看到的是不同表面（正面 vs 侧面），原始 3D 点云体素几乎不重叠。

  本模块通过“共视帧视角共识率（View-Consensus Rate）”桥接不同表面：
  1. 对每个 2D 掩码 m_i，反投影得到其对齐世界系 3D 点集 P_i（并做轻度下采样）。
  2. 将 P_i 投影到所有其他已扫描帧 f_k 上（结合帧 f_k 的深度图做遮挡检测 |z_proj - z_depth| < delta_z），
     记录 P_i 在帧 f_k 上可见的点落入了哪个 2D 掩码（若无则记为背景 -1）。
  3. 对任意一对来自不同帧的掩码 (m_i, m_j)：
     - 统计同时观测到 P_i 和 P_j 的共视帧集合 V_ij；
     - 若某共视帧 f_k 中，P_i 与 P_j 的可见投影点主归属指向**同一个 2D 掩码**，则 f_k 投“赞成合并”一票；
     - 视角共识率 vc(i, j) = 赞成票数 / 共视帧数（结合 3D 空间邻近门控防止远处误并）。
  4. 按共识率构建加权图并执行层次凝聚聚类（平均连结，防止链式误合并相邻同类物体），
     融合每个簇的 3D 点云并做 SOR + DBSCAN 去噪，输出干净的 3D 实例候选列表（含 AABB、点云、观测帧集合）。
"""
import os
from collections import Counter

import cv2
import numpy as np


def _align_points(pts, axis):
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    return (axis @ pts_h.T).T[:, :3]


def _unalign_points(pts_aligned, axis_inv):
    pts_h = np.hstack([pts_aligned, np.ones((len(pts_aligned), 1), dtype=np.float64)])
    return (axis_inv @ pts_h.T).T[:, :3]


def project_aligned_to_frame(pts_aligned, T_d2w, axis_inv, info, depth_m=None, z_tol=0.15):
    """将对齐世界系 3D 点投影到指定帧的彩色图像素坐标，并可选用深度图过滤被遮挡点。

    返回:
      u_int, v_int, visible_mask (bool array of len(pts_aligned))
    """
    n = len(pts_aligned)
    if n == 0:
        return np.empty(0, int), np.empty(0, int), np.zeros(0, dtype=bool)

    pts_raw = _unalign_points(pts_aligned, axis_inv)
    T_w2d = np.linalg.inv(np.asarray(T_d2w, dtype=np.float64))
    ph = np.hstack([pts_raw, np.ones((n, 1), dtype=np.float64)])
    pd = (T_w2d @ ph.T).T[:, :3]

    if 'colorToDepthExtrinsics' in info:
        T_c2d = np.asarray(info['colorToDepthExtrinsics'], dtype=np.float64).reshape(4, 4)
        T_d2c = np.linalg.inv(T_c2d)
    else:
        T_d2c = np.eye(4, dtype=np.float64)

    pc = (T_d2c @ np.hstack([pd, np.ones((n, 1), dtype=np.float64)]).T).T[:, :3]
    z_c = pc[:, 2]
    ok = z_c > 0.1

    fx_c, fy_c = float(info['fx_color']), float(info['fy_color'])
    cx_c, cy_c = float(info['mx_color']), float(info['my_color'])
    W_c, H_c = int(info['colorWidth']), int(info['colorHeight'])

    z_safe = np.where(ok, z_c, 1.0)
    u = np.round(pc[:, 0] * fx_c / z_safe + cx_c).astype(int)
    v = np.round(pc[:, 1] * fy_c / z_safe + cy_c).astype(int)
    ok &= (u >= 0) & (u < W_c) & (v >= 0) & (v < H_c)

    # 深度遮挡检查（使用深度相机坐标系 pd 与 depth_m）
    if depth_m is not None and ok.any():
        H_d, W_d = depth_m.shape[:2]
        fx_d, fy_d = float(info['fx_depth']), float(info['fy_depth'])
        cx_d, cy_d = float(info['mx_depth']), float(info['my_depth'])
        z_d = pd[:, 2]
        zd_safe = np.where(z_d > 0.1, z_d, 1.0)
        ud = np.round(pd[:, 0] * fx_d / zd_safe + cx_d).astype(int)
        vd = np.round(pd[:, 1] * fy_d / zd_safe + cy_d).astype(int)
        in_d = ok & (z_d > 0.1) & (ud >= 0) & (ud < W_d) & (vd >= 0) & (vd < H_d)
        vis_d = np.zeros(n, dtype=bool)
        if in_d.any():
            d_obs = depth_m[vd[in_d], ud[in_d]]
            # 若深度图该像素有效（>0.1m），则投影点深度不得显著落后于观测深度（否则被前景遮挡）
            unoccluded = (d_obs <= 0.05) | ((z_d[in_d] - d_obs) <= z_tol)
            vis_d[in_d] = unoccluded
        ok &= vis_d

    return u[ok], v[ok], ok


def build_frame_label_map(masks_list, H, W):
    """将单帧内多个二值掩码压成单张整数标签图 (-1=背景, 0..M-1=局部掩码下标)。
    小掩码后画，避免大背景掩码覆盖小前景掩码。
    """
    lmap = np.full((H, W), -1, dtype=np.int32)
    indexed = sorted(enumerate(masks_list), key=lambda kv: int(kv[1].sum()), reverse=True)
    for local_id, m in indexed:
        if m.shape[0] != H or m.shape[1] != W:
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        lmap[m] = local_id
    return lmap


def compute_view_consensus_matrix(
    mask_nodes,
    frames_meta,
    axis,
    info,
    contain_thresh=0.45,
    max_center_gap=0.45,
    z_tol=0.18,
):
    """计算全部 2D 掩码节点两两之间的视角共识率矩阵。

    参数:
      mask_nodes: list of dict, 每项含:
        - 'frame_idx': int (对应 frames_meta 下标)
        - 'local_id': int (该帧内局部掩码编号)
        - 'pts': np.ndarray (N, 3) 对齐世界系 3D 点云（建议已下采样至 <= 300 点加速）
        - 'score': float (SAM 置信度)
      frames_meta: list of dict, 每项含:
        - 'T_d2w': 4x4 外参矩阵
        - 'label_map': (H, W) int32 局部掩码图 (-1=背景)
        - 'depth_m': 可选 (Hd, Wd) float32 深度图（米）
      contain_thresh: 某节点投影到帧 f 的可见点中，至少该比例落入同一局部掩码，才视为“该帧观测到该节点归属该掩码”
      max_center_gap: 3D AABB 最小表面间距上限（米），超过该间距的两个掩码直接不连边，防止跨房间误合并

    返回:
      vc_mat: (M, M) float32 视角共识率矩阵 [0, 1]
      covis_mat: (M, M) int32 共视帧数矩阵
    """
    M = len(mask_nodes)
    F = len(frames_meta)
    if M == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.int32)

    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))

    # 预计算每个节点的 3D AABB 与采样点
    mins = np.zeros((M, 3), dtype=np.float64)
    maxs = np.zeros((M, 3), dtype=np.float64)
    sample_pts = []
    for i, nd in enumerate(mask_nodes):
        pts = np.asarray(nd['pts'], dtype=np.float64)
        mins[i] = pts.min(axis=0)
        maxs[i] = pts.max(axis=0)
        if len(pts) > 256:
            idx = np.linspace(0, len(pts) - 1, 256, dtype=int)
            sample_pts.append(pts[idx])
        else:
            sample_pts.append(pts)

    # obs_label[i, f] = 节点 i 在帧 f 上归属的局部掩码 ID（>=0），-1 表示在背景中可见，-2 表示不可见/未落入
    obs_label = np.full((M, F), -2, dtype=np.int32)

    for f_idx, fm in enumerate(frames_meta):
        T_d2w = fm['T_d2w']
        lmap = fm['label_map']
        depth_m = fm.get('depth_m', None)
        for i in range(M):
            if mask_nodes[i]['frame_idx'] == f_idx:
                obs_label[i, f_idx] = mask_nodes[i]['local_id']
                continue
            pts = sample_pts[i]
            u, v, vis = project_aligned_to_frame(pts, T_d2w, axis_inv, info, depth_m=depth_m, z_tol=z_tol)
            if len(u) < max(6, int(0.15 * len(pts))):
                continue
            vals = lmap[v, u]
            fg = vals[vals >= 0]
            if len(fg) >= int(contain_thresh * len(vals)):
                top_lbl, top_cnt = Counter(fg.tolist()).most_common(1)[0]
                if top_cnt >= int(contain_thresh * len(vals)):
                    obs_label[i, f_idx] = top_lbl
                else:
                    obs_label[i, f_idx] = -1
            else:
                obs_label[i, f_idx] = -1

    # 计算两两视角共识率（同帧不同掩码强制共识率=0，互斥约束防止合并同帧相邻同类物体）
    vc_mat = np.zeros((M, M), dtype=np.float32)
    covis_mat = np.zeros((M, M), dtype=np.int32)

    for i in range(M):
        vc_mat[i, i] = 1.0
        for j in range(i + 1, M):
            # 同帧互斥约束：同一帧内的两个不同掩码绝不直接合并
            if mask_nodes[i]['frame_idx'] == mask_nodes[j]['frame_idx']:
                continue
            # 3D 表面间距门控
            gap = np.maximum(0.0, np.maximum(mins[i] - maxs[j], mins[j] - maxs[i]))
            if float(np.linalg.norm(gap)) > max_center_gap:
                continue

            li, lj = obs_label[i], obs_label[j]
            # 共视帧：两节点在该帧均被有效观测（>= -1），且至少一方落入前景掩码（>= 0）
            covis = (li >= -1) & (lj >= -1) & ((li >= 0) | (lj >= 0))
            n_covis = int(covis.sum())
            if n_covis == 0:
                continue
            agree = int(((li >= 0) & (li == lj) & covis).sum())
            rate = agree / float(n_covis)
            vc_mat[i, j] = vc_mat[j, i] = rate
            covis_mat[i, j] = covis_mat[j, i] = n_covis

    return vc_mat, covis_mat


def cluster_masks_view_consensus(
    mask_nodes,
    frames_meta,
    axis,
    info,
    tau_vc=0.55,
    min_covis=2,
    contain_thresh=0.45,
    max_center_gap=0.45,
    min_cluster_frames=1,
):
    """迭代平均连结视角共识聚类（Average-Linkage Agglomerative Clustering）：
    比单连结并查集更严格，要求两簇跨帧对的平均共识率 >= tau_vc 且不违反同帧互斥冲突，
    彻底避免把紧挨着的两把椅子通过噪声桥接粘成一个大簇。

    返回:
      clusters: list of dict, 按支持帧数与置信度降序排列，每项含:
        - 'node_ids': list[int]
        - 'frame_ids': list[int]
        - 'pts_aligned': np.ndarray (K, 3) 融合去噪后的 3D 实例点云
        - 'bbox': list[float] [cx, cy, cz, dx, dy, dz]
        - 'mean_score': float
        - 'n_frames': int
    """
    M = len(mask_nodes)
    if M == 0:
        return []

    vc_mat, covis_mat = compute_view_consensus_matrix(
        mask_nodes, frames_meta, axis, info,
        contain_thresh=contain_thresh,
        max_center_gap=max_center_gap,
    )

    # 初始化每个节点为一个簇
    clusters = [[i] for i in range(M)]
    cluster_frames = [{mask_nodes[i]['frame_idx']} for i in range(M)]

    while len(clusters) > 1:
        best_pair = None
        best_sim = tau_vc - 1e-6

        n_c = len(clusters)
        for a in range(n_c):
            fa = cluster_frames[a]
            na = clusters[a]
            for b in range(a + 1, n_c):
                # 同帧互斥：若两簇在同一帧里各自包含不同掩码，禁止合并
                if not fa.isdisjoint(cluster_frames[b]):
                    continue
                nb = clusters[b]
                sims = []
                max_cv = 0
                for i in na:
                    for j in nb:
                        cv = int(covis_mat[i, j])
                        if cv > 0:
                            sims.append(float(vc_mat[i, j]))
                            if cv > max_cv:
                                max_cv = cv
                if not sims or max_cv < min_covis:
                    continue
                avg_sim = float(np.mean(sims))
                if avg_sim > best_sim:
                    best_sim = avg_sim
                    best_pair = (a, b)

        if best_pair is None:
            break
        a, b = best_pair
        clusters[a] = clusters[a] + clusters[b]
        cluster_frames[a] = cluster_frames[a] | cluster_frames[b]
        del clusters[b]
        del cluster_frames[b]

    # 融合每个簇的 3D 点云并做轻度离群点过滤
    out = []
    for c_nodes in clusters:
        f_ids = sorted({mask_nodes[i]['frame_idx'] for i in c_nodes})
        if len(f_ids) < min_cluster_frames:
            continue
        all_pts = np.vstack([np.asarray(mask_nodes[i]['pts'], dtype=np.float32) for i in c_nodes])
        if len(all_pts) < 20:
            continue
        # 5%-95% 鲁棒包络剔除深度飞点，避免单个噪点把 3D 框拉胖
        pts_clean = _clean_instance_points(all_pts)
        if len(pts_clean) < 15:
            pts_clean = all_pts
        mn, mx = pts_clean.min(axis=0), pts_clean.max(axis=0)
        bbox = np.concatenate([(mn + mx) * 0.5, mx - mn]).astype(float).tolist()
        mean_score = float(np.mean([mask_nodes[i].get('score', 0.5) for i in c_nodes]))
        out.append({
            'node_ids': c_nodes,
            'frame_ids': f_ids,
            'pts_aligned': pts_clean,
            'bbox': bbox,
            'mean_score': mean_score,
            'n_frames': len(f_ids),
        })

    out.sort(key=lambda x: (x['n_frames'], x['mean_score'], len(x['pts_aligned'])), reverse=True)
    return out


def _clean_instance_points(pts, max_pts=6000):
    """对融合后的实例 3D 点云做体素下采样 + 统计/分位去噪（优先 Open3D SOR+DBSCAN，兜底分位裁剪）。"""
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, max_pts, dtype=int)
        pts = pts[idx]
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        pcd = pcd.voxel_down_sample(voxel_size=0.02)
        if len(pcd.points) >= 35:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
        if len(pcd.points) >= 20:
            labels = np.array(pcd.cluster_dbscan(eps=0.10, min_points=10, print_progress=False))
            if labels.size > 0 and labels.max() >= 0:
                counts = np.bincount(labels[labels >= 0])
                best_lbl = int(np.argmax(counts))
                pts_out = np.asarray(pcd.points, dtype=np.float32)[labels == best_lbl]
                if len(pts_out) >= 15:
                    return pts_out
        return np.asarray(pcd.points, dtype=np.float32)
    except Exception:
        lo = np.percentile(pts, 2, axis=0)
        hi = np.percentile(pts, 98, axis=0)
        m = np.all((pts >= lo) & (pts <= hi), axis=1)
        return pts[m] if m.sum() >= 15 else pts


def fuse_rgbd_scene_cloud(frames_rgb_depth_ext, info, axis, max_points=180000, depth_scale=1000.0):
    """完全不依赖 ScanNet 真值网格（.ply），直接从多帧原始 RGB-D 流融合场景彩色点云，用于无 GT 的 Heading-Up BEV 渲染。

    参数:
      frames_rgb_depth_ext: list of (rgb_path, depth_path, T_d2w)
    返回:
      pts_aligned (N, 3) float32, cols_u8 (N, 3) uint8
    """
    fx_d, fy_d = float(info['fx_depth']), float(info['fy_depth'])
    cx_d, cy_d = float(info['mx_depth']), float(info['my_depth'])
    fx_c, fy_c = float(info['fx_color']), float(info['fy_color'])
    cx_c, cy_c = float(info['mx_color']), float(info['my_color'])
    W_c, H_c = int(info['colorWidth']), int(info['colorHeight'])
    if 'colorToDepthExtrinsics' in info:
        T_d2c = np.linalg.inv(np.asarray(info['colorToDepthExtrinsics'], dtype=np.float64).reshape(4, 4))
    else:
        T_d2c = np.eye(4, dtype=np.float64)

    all_pts, all_cols = [], []
    per_frame_cap = max(2000, max_points // max(1, len(frames_rgb_depth_ext)))

    for rgb_p, dep_p, T_d2w in frames_rgb_depth_ext:
        if not (os.path.exists(rgb_p) and os.path.exists(dep_p)):
            continue
        T_d2w = np.asarray(T_d2w, dtype=np.float64)
        if not np.isfinite(T_d2w).all():
            continue
        dep = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
        rgb = cv2.imread(rgb_p, cv2.IMREAD_COLOR)
        if dep is None or rgb is None:
            continue
        rgb = rgb[:, :, ::-1]  # BGR -> RGB
        z = dep.astype(np.float32) / depth_scale
        H_d, W_d = z.shape
        # 步长采样提速
        ys, xs = np.mgrid[0:H_d:2, 0:W_d:2]
        zv = z[ys, xs]
        valid = (zv > 0.15) & (zv < 8.0)
        if valid.sum() < 50:
            continue
        xs_v, ys_v, zv_v = xs[valid].astype(np.float64), ys[valid].astype(np.float64), zv[valid].astype(np.float64)
        if len(zv_v) > per_frame_cap:
            sub = np.linspace(0, len(zv_v) - 1, per_frame_cap, dtype=int)
            xs_v, ys_v, zv_v = xs_v[sub], ys_v[sub], zv_v[sub]

        x_d = (xs_v - cx_d) * zv_v / fx_d
        y_d = (ys_v - cy_d) * zv_v / fy_d
        pts_d = np.stack([x_d, y_d, zv_v, np.ones_like(zv_v)], axis=-1)

        pts_c = (T_d2c @ pts_d.T).T[:, :3]
        zc = pts_c[:, 2]
        uc = np.round(pts_c[:, 0] * fx_c / np.where(zc > 0.05, zc, 1.0) + cx_c).astype(int)
        vc = np.round(pts_c[:, 1] * fy_c / np.where(zc > 0.05, zc, 1.0) + cy_c).astype(int)
        in_c = (zc > 0.05) & (uc >= 0) & (uc < W_c) & (vc >= 0) & (vc < H_c)
        if in_c.sum() < 20:
            continue

        pts_w = (T_d2w @ pts_d[in_c].T).T[:, :3]
        pts_al = _align_points(pts_w, np.asarray(axis, dtype=np.float64)).astype(np.float32)
        cols = rgb[vc[in_c], uc[in_c]].astype(np.uint8)
        all_pts.append(pts_al)
        all_cols.append(cols)

    if not all_pts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    pts_cat = np.vstack(all_pts)
    cols_cat = np.vstack(all_cols)
    if len(pts_cat) > max_points:
        sub = np.linspace(0, len(pts_cat) - 1, max_points, dtype=int)
        pts_cat, cols_cat = pts_cat[sub], cols_cat[sub]
    return pts_cat, cols_cat
