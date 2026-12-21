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
import math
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


def project_aligned_to_frame(pts_aligned, T_d2w, axis_inv, info, depth_m=None, z_tol=0.15, two_sided_depth=False):
    """将对齐世界系 3D 点投影到指定帧的彩色图像素坐标，并可选用深度图过滤被遮挡点。

    当 two_sided_depth=True 时执行严格双侧深度表面一致性检查（必须有有效 depth_m 且 |z_d - d_obs| <= z_tol）。
    返回:
      u_int, v_int, visible_mask (bool array of len(pts_aligned))
    """
    n = len(pts_aligned)
    if n == 0 or (two_sided_depth and depth_m is None):
        return np.empty(0, int), np.empty(0, int), np.zeros(n, dtype=bool)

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

    # 深度遮挡与表面一致性检查（使用深度相机坐标系 pd 与 depth_m）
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
            if two_sided_depth:
                unoccluded = (d_obs > 0.05) & (np.abs(z_d[in_d] - d_obs) <= z_tol)
            else:
                # 旧默认：单侧遮挡检查，缺失深度时不过滤
                unoccluded = (d_obs <= 0.05) | ((z_d[in_d] - d_obs) <= z_tol)
            vis_d[in_d] = unoccluded
        ok &= vis_d
    elif two_sided_depth:
        return np.empty(0, int), np.empty(0, int), np.zeros(n, dtype=bool)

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
    two_sided_depth=False,
    distinct_pixels=False,
    min_vis_px=6,
    use_mutex=True,
    use_depth_buffer=True,
    consensus_mode='label_map',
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
      two_sided_depth: 是否开启双侧深度表面一致性检查（M1）
      distinct_pixels: 是否对投影像素去重按独立像素计票并使用 ceil 阈值（M1）

    返回:
      vc_mat: (M, M) float32 视角共识率矩阵 [0, 1]
      covis_mat: (M, M) int32 共视帧数矩阵
    """
    if consensus_mode not in ('label_map', 'containment'):
        raise ValueError(f"Invalid consensus_mode: {consensus_mode!r}")
    M = len(mask_nodes)
    F = len(frames_meta)
    if M == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.int32)

    axis_inv = np.linalg.inv(np.asarray(axis, dtype=np.float64))
    W_c = int(info.get('colorWidth', 640))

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
    # In containment mode a projection can meet the threshold for more
    # than one source mask. Keep those hits even if a different label wins.
    contained = {} if consensus_mode == 'containment' else None

    for f_idx, fm in enumerate(frames_meta):
        T_d2w = fm['T_d2w']
        lmap = fm['label_map']
        depth_m = fm.get('depth_m', None) if use_depth_buffer else None
        for i in range(M):
            if mask_nodes[i]['frame_idx'] == f_idx:
                obs_label[i, f_idx] = mask_nodes[i]['local_id']
                continue
            pts = sample_pts[i]
            u, v, vis = project_aligned_to_frame(
                pts, T_d2w, axis_inv, info, depth_m=depth_m, z_tol=z_tol,
                two_sided_depth=use_depth_buffer and two_sided_depth,
            )
            if distinct_pixels:
                if len(u) == 0:
                    continue
                pix_keys = v * W_c + u
                _, uniq_idx = np.unique(pix_keys, return_index=True)
                u_u, v_u = u[uniq_idx], v[uniq_idx]
                if len(u_u) < max(int(min_vis_px), 8):
                    continue
                vals = lmap[v_u, u_u]
                req = math.ceil(float(contain_thresh) * len(vals))
            else:
                if len(u) < max(int(min_vis_px), int(0.15 * len(pts))):
                    continue
                vals = lmap[v, u]
                req = int(contain_thresh * len(vals))
            fg = vals[vals >= 0]
            if len(fg) >= req:
                counts = Counter(fg.tolist())
                if contained is not None:
                    contained[i, f_idx] = {label for label, count in counts.items() if count >= req}
                top_lbl, top_cnt = counts.most_common(1)[0]
                if top_cnt >= req:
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
            if use_mutex and mask_nodes[i]['frame_idx'] == mask_nodes[j]['frame_idx']:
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
            if consensus_mode == 'label_map':
                agree = int(((li >= 0) & (li == lj) & covis).sum())
            else:
                # Each supporting frame gets one vote. In a source view only
                # the other node's projection can establish containment.
                fi, fj = mask_nodes[i]['frame_idx'], mask_nodes[j]['frame_idx']
                mi, mj = mask_nodes[i]['local_id'], mask_nodes[j]['local_id']
                hits = (li == mj) | (lj == mi) | ((li >= 0) & (li == lj))
                hits[fi] = mi in contained.get((j, fi), ())
                hits[fj] = mj in contained.get((i, fj), ())
                agree = int((hits & covis).sum())
            rate = agree / float(n_covis)
            vc_mat[i, j] = vc_mat[j, i] = rate
            covis_mat[i, j] = covis_mat[j, i] = n_covis

    return vc_mat, covis_mat


def compute_robust_aabb(
    pts,
    q_low=2.0,
    q_high=98.0,
    min_pts_for_quantile=20,
    tail_jump_ratio=0.30,
):
    """计算抗深度飞点的尾跳门控分位数紧致 3D AABB 包围盒，避免干净物体无谓缩框。"""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) == 0:
        return [0.0, 0.0, 0.0, 1e-3, 1e-3, 1e-3], pts.astype(np.float32)

    mn_raw, mx_raw = pts.min(axis=0), pts.max(axis=0)
    if (q_low > 0.0 or q_high < 100.0) and len(pts) >= int(min_pts_for_quantile):
        q_lo_v = np.percentile(pts, q_low, axis=0)
        q_hi_v = np.percentile(pts, q_high, axis=0)
        if tail_jump_ratio > 0.0:
            core_span = np.maximum(q_hi_v - q_lo_v, 0.05)
            mn = np.where((q_lo_v - mn_raw) > float(tail_jump_ratio) * core_span, q_lo_v, mn_raw)
            mx = np.where((mx_raw - q_hi_v) > float(tail_jump_ratio) * core_span, q_hi_v, mx_raw)
        else:
            mn, mx = q_lo_v, q_hi_v

        for k in range(3):
            if mx[k] <= mn[k] + 1e-4:
                mn[k] = float(mn_raw[k])
                mx[k] = float(mx_raw[k])
        in_env = np.all((pts >= mn) & (pts <= mx), axis=1)
        pts_env = pts[in_env] if int(in_env.sum()) >= 15 else pts
    else:
        mn, mx = mn_raw, mx_raw
        pts_env = pts

    extent = np.maximum(mx - mn, 1e-3)
    bbox = np.concatenate([(mn + mx) * 0.5, extent]).astype(float).tolist()
    return bbox, pts_env.astype(np.float32)


def select_coarse_to_fine_indices(
    total_frames,
    coarse_indices,
    coarse_scores,
    k_fine=32,
    min_window_pad_ratio=1.0,
    bg_ratio=0.15,
    global_backbone_ratio=0.75,
):
    """全局均匀骨架 + 粗扫局部高频窗口密集采样的混合两阶段视角选择，防止窄窗丢失侧面视角。"""
    if total_frames <= 0:
        return [], {'windows': [], 'cov_ratio': 0.0, 'n_hits': 0}

    k_target = min(max(1, int(k_fine)), int(total_frames))
    coarse_indices = [int(i) for i in (coarse_indices or [])]
    coarse_scores = [float(s) for s in (coarse_scores or [])]

    if total_frames <= k_target:
        n_hits = int(sum(s > 0 for s in coarse_scores))
        return list(range(total_frames)), {
            'windows': [(0, total_frames - 1, float(sum(coarse_scores)))],
            'cov_ratio': 1.0,
            'n_hits': n_hits,
        }

    def _uniform_pick(pool, count):
        if count <= 0 or not pool:
            return []
        if len(pool) <= count:
            return list(pool)
        pos_u = np.round(np.linspace(0, len(pool) - 1, count)).astype(int).tolist()
        seen_u = set()
        res_u = []
        for p in pos_u:
            val = pool[int(p)]
            if val not in seen_u:
                seen_u.add(val)
                res_u.append(val)
        for val in pool:
            if len(res_u) >= count:
                break
            if val not in seen_u:
                seen_u.add(val)
                res_u.append(val)
        return res_u[:count]

    if len(coarse_indices) == 0 or len(coarse_scores) == 0 or max(coarse_scores) <= 0.0:
        picked = _uniform_pick(list(range(total_frames)), k_target)
        return sorted(picked), {'windows': [], 'cov_ratio': 0.0, 'n_hits': 0}

    # 1D 归一化加权平滑，抑制单帧偶发误检/漏检抖动
    kernel = [0.2, 0.5, 1.0, 0.5, 0.2]
    m_c = len(coarse_scores)
    smoothed = []
    for i in range(m_c):
        num = 0.0
        den = 0.0
        for offset, w in zip((-2, -1, 0, 1, 2), kernel):
            j = i + offset
            if 0 <= j < m_c:
                num += w * coarse_scores[j]
                den += w
        smoothed.append(num / den if den > 0 else coarse_scores[i])

    pos = [i for i, s in enumerate(coarse_scores) if s > 0.0]
    runs = []
    cur_start = pos[0]
    cur_end = pos[0]
    for p in pos[1:]:
        if p - cur_end <= 2:  # 桥接最多 1 帧中间漏检
            cur_end = p
        else:
            runs.append((cur_start, cur_end))
            cur_start = cur_end = p
    runs.append((cur_start, cur_end))

    stride = max(1, int(round(total_frames / max(1, m_c))))
    pad = max(1, int(round(stride * float(min_window_pad_ratio))))
    raw_windows = []
    for r0, r1 in runs:
        a = max(0, int(coarse_indices[r0]) - pad)
        b = min(total_frames - 1, int(coarse_indices[r1]) + pad)
        w_score = float(sum(smoothed[r0:r1 + 1]))
        raw_windows.append((a, b, w_score))

    raw_windows.sort(key=lambda x: x[0])
    windows = []
    for a, b, sc in raw_windows:
        if windows and a <= windows[-1][1] + 1:
            pa, pb, psc = windows[-1]
            windows[-1] = (pa, max(pb, b), psc + sc)
        else:
            windows.append((a, b, sc))

    in_win = np.zeros(total_frames, dtype=bool)
    for a, b, _ in windows:
        in_win[a:b + 1] = True
    win_union_len = int(in_win.sum())
    cov_ratio = win_union_len / float(total_frames)

    # 1) 固定保留全局均匀骨架帧，保证全房间大视角覆盖永不退化
    n_global = min(total_frames, max(0, int(round(k_target * float(global_backbone_ratio)))))
    selected_set = set(_uniform_pick(list(range(total_frames)), n_global))

    # 2) 将剩余名额密集注入各粗扫高命中窗口（跳过已在全局骨架中的帧）
    n_local_budget = k_target - len(selected_set)
    win_avails = [
        [idx for idx in range(a, b + 1) if idx not in selected_set]
        for a, b, _ in windows
    ]
    caps = [len(av) for av in win_avails]
    n_local = min(n_local_budget, sum(caps))

    if n_local > 0:
        n_w = len(windows)
        quotas = [0] * n_w
        weights = [
            math.sqrt(max(sc, 1e-6)) * math.sqrt(max(b - a + 1, 1))
            for (a, b, sc) in windows
        ]
        rem = n_local
        for j in sorted(range(n_w), key=lambda idx: weights[idx], reverse=True):
            if rem <= 0:
                break
            give = min(2, caps[j], rem)
            quotas[j] += give
            rem -= give

        while rem > 0:
            avail_j = [j for j in range(n_w) if quotas[j] < caps[j]]
            if not avail_j:
                break
            w_sum = sum(weights[j] for j in avail_j)
            if w_sum <= 0:
                for j in avail_j:
                    if rem <= 0:
                        break
                    quotas[j] += 1
                    rem -= 1
                continue
            rems = []
            added = 0
            for j in avail_j:
                exact = rem * (weights[j] / w_sum)
                floor_add = min(caps[j] - quotas[j], int(math.floor(exact)))
                quotas[j] += floor_add
                added += floor_add
                rems.append((exact - floor_add, weights[j], j))
            rem -= added
            if rem > 0:
                rems.sort(key=lambda x: (x[0], x[1]), reverse=True)
                progressed = False
                for _, _, j in rems:
                    if rem <= 0:
                        break
                    if quotas[j] < caps[j]:
                        quotas[j] += 1
                        rem -= 1
                        progressed = True
                if not progressed:
                    break

        for av, q in zip(win_avails, quotas):
            if q > 0 and av:
                selected_set.update(_uniform_pick(av, q))

    # 3) 若窗口内未选帧不足，从全场景剩余帧均匀补齐至 k_target
    if len(selected_set) < k_target:
        all_rem = [idx for idx in range(total_frames) if idx not in selected_set]
        selected_set.update(_uniform_pick(all_rem, k_target - len(selected_set)))

    selected = sorted(selected_set)[:k_target]
    return selected, {
        'windows': windows,
        'cov_ratio': round(cov_ratio, 4),
        'n_hits': int(len(pos)),
    }


def _aabb_eff_dist(box_a, box_b):
    """计算两个 3D AABB 之间的表面最短距与轻量中心距加权，避免细长地标中心距偏大。"""
    a = np.asarray(box_a, dtype=np.float64)
    b = np.asarray(box_b, dtype=np.float64)
    amn, amx = a[:3] - a[3:] * 0.5, a[:3] + a[3:] * 0.5
    bmn, bmx = b[:3] - b[3:] * 0.5, b[:3] + b[3:] * 0.5
    gap = np.maximum(0.0, np.maximum(amn - bmx, bmn - amx))
    return float(np.linalg.norm(gap)) + 0.05 * float(np.linalg.norm(a[:3] - b[:3]))


def _rob_key(c):
    """与 v2.1 严格一致的纯多视角稳健度排序键。"""
    return (int(c.get('n_frames', 1)), float(c.get('mean_score', 0.0)), len(c.get('pts_aligned', [])))


def rank_clusters_with_landmarks(
    clusters,
    anchor_clusters_by_cls=None,
    max_clusters=10,
    landmark_weight=0.55,
    dist_sigma=1.5,
    reserve_robust=None,
):
    """稳健保底 + 显式开放词汇地标挽回的均衡候选排序与截断（绝不修改原 dict）。"""
    if not clusters:
        return []

    max_nf = max(1, max(int(c.get('n_frames', 1)) for c in clusters))
    anchor_groups = [alist for alist in (anchor_clusters_by_cls or {}).values() if alist]

    scored = []
    for c in clusters:
        nf = int(c.get('n_frames', 1))
        conf = float(np.clip(c.get('mean_score', 0.5), 0.0, 1.0))
        r_frames = math.log1p(nf) / math.log1p(max_nf)
        mv_mult = 1.0 if nf >= 2 else 0.45
        r_score = mv_mult * (0.60 * r_frames + 0.40 * conf)

        if anchor_groups:
            proxs = []
            for alist in anchor_groups:
                d_min = min(_aabb_eff_dist(c['bbox'], a['bbox']) for a in alist)
                proxs.append(math.exp(-d_min / max(float(dist_sigma), 1e-3)))
            l_score = float(np.mean(proxs))
            rank_score = (1.0 - float(landmark_weight)) * r_score + float(landmark_weight) * l_score
        else:
            l_score = 0.0
            rank_score = r_score

        c_copy = dict(c)
        c_copy['robust_score'] = float(r_score)
        c_copy['landmark_score'] = float(l_score)
        c_copy['rank_score'] = float(rank_score)
        scored.append(c_copy)

    cap = int(max_clusters) if max_clusters is not None and int(max_clusters) > 0 else len(scored)
    if not anchor_groups:
        scored.sort(key=_rob_key, reverse=True)
        return scored[:cap]

    if len(scored) <= cap:
        scored.sort(
            key=lambda x: (x['rank_score'], x['robust_score'], int(x.get('n_frames', 1)), float(x.get('mean_score', 0.0))),
            reverse=True,
        )
        return scored

    # 均衡分配：先按 v2.1 稳健度锁住前 r_slots 个主候选（默认一半），再用剩余名额做地标挽回
    r_slots = max(1, cap // 2) if reserve_robust is None else min(max(0, int(reserve_robust)), max(0, cap - 1))
    by_rob = sorted(range(len(scored)), key=lambda i: _rob_key(scored[i]), reverse=True)
    picked_ids = by_rob[:r_slots]
    picked_set = set(picked_ids)

    lm_slots = cap - len(picked_ids)
    if lm_slots > 0:
        by_rank = sorted(
            [i for i in range(len(scored)) if i not in picked_set],
            key=lambda i: (scored[i]['rank_score'], scored[i]['robust_score'], int(scored[i].get('n_frames', 1)), float(scored[i].get('mean_score', 0.0))),
            reverse=True,
        )
        picked_ids.extend(by_rank[:lm_slots])

    out = [scored[i] for i in picked_ids]
    out.sort(
        key=lambda x: (x['rank_score'], x['robust_score'], int(x.get('n_frames', 1)), float(x.get('mean_score', 0.0))),
        reverse=True,
    )
    return out[:cap]


def rank_clusters_monotonic_augment(
    clusters,
    anchor_clusters_by_cls=None,
    base_keep=10,
    max_clusters=14,
    landmark_weight=0.55,
    dist_sigma=1.5,
):
    """单调零回退候选排序：前 base_keep 槽严格锁定 v2.1 稳健度排序（零逐出），额外槽位挂载近显式地标候选。"""
    if not clusters:
        return []

    cap = int(max_clusters) if max_clusters is not None and int(max_clusters) > 0 else len(clusters)
    n_base = min(cap, max(0, int(base_keep)))

    max_nf = max(1, max(int(c.get('n_frames', 1)) for c in clusters))
    anchor_groups = [alist for alist in (anchor_clusters_by_cls or {}).values() if alist]

    scored = []
    for c in clusters:
        nf = int(c.get('n_frames', 1))
        conf = float(np.clip(c.get('mean_score', 0.5), 0.0, 1.0))
        r_frames = math.log1p(nf) / math.log1p(max_nf)
        mv_mult = 1.0 if nf >= 2 else 0.45
        r_score = mv_mult * (0.60 * r_frames + 0.40 * conf)

        if anchor_groups:
            proxs = []
            for alist in anchor_groups:
                d_min = min(_aabb_eff_dist(c['bbox'], a['bbox']) for a in alist)
                proxs.append(math.exp(-d_min / max(float(dist_sigma), 1e-3)))
            l_score = float(np.mean(proxs))
            rank_score = (1.0 - float(landmark_weight)) * r_score + float(landmark_weight) * l_score
        else:
            l_score = 0.0
            rank_score = r_score

        c_copy = dict(c)
        c_copy['robust_score'] = float(r_score)
        c_copy['landmark_score'] = float(l_score)
        c_copy['rank_score'] = float(rank_score)
        scored.append(c_copy)

    # 先按 v2.1 稳健度锁定前 n_base 个槽位（绝不驱逐原有主候选）
    by_rob = sorted(range(len(scored)), key=lambda i: _rob_key(scored[i]), reverse=True)
    picked_ids = by_rob[:n_base]
    picked_set = set(picked_ids)

    # 额外扩展槽位优先放显式地标邻近度最高的候选
    extra_slots = cap - len(picked_ids)
    if extra_slots > 0 and len(picked_ids) < len(scored):
        rem_ids = [i for i in range(len(scored)) if i not in picked_set]
        if anchor_groups:
            rem_ids.sort(
                key=lambda i: (scored[i]['rank_score'], scored[i]['robust_score'], _rob_key(scored[i])),
                reverse=True,
            )
        else:
            rem_ids.sort(key=lambda i: _rob_key(scored[i]), reverse=True)
        picked_ids.extend(rem_ids[:extra_slots])

    return [scored[i] for i in picked_ids[:cap]]


def select_diverse_target_views(
    target_bbox,
    all_triples,
    axis,
    info,
    k_views=12,
    min_dist=0.45,
    max_dist=5.5,
    border_margin=0.05,
):
    """针对单个锁定 3D 目标，按绕物体方位角最大分散度在全场景帧中挑选无裁切多视角（侧面/背面补全）。"""
    b = np.asarray(target_bbox, dtype=np.float64).reshape(-1)
    if b.size != 6 or not all_triples:
        return [], {'n_valid': 0, 'azimuth_span_deg': 0.0}

    ctr = b[:3]
    half = np.maximum(b[3:] * 0.5, 0.05)
    signs = np.array([
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [ 1, -1, -1], [ 1, -1, 1], [ 1, 1, -1], [ 1, 1, 1],
    ], dtype=np.float64)
    corners = ctr[None, :] + signs * half[None, :]
    pts_probe = np.vstack([ctr[None, :], corners])  # (9, 3)

    axis = np.asarray(axis, dtype=np.float64)
    axis_inv = np.linalg.inv(axis)
    W_c, H_c = int(info['colorWidth']), int(info['colorHeight'])
    fx_c, fy_c = float(info['fx_color']), float(info['fy_color'])
    cx_c, cy_c = float(info['mx_color']), float(info['my_color'])
    if 'colorToDepthExtrinsics' in info:
        T_d2c = np.linalg.inv(np.asarray(info['colorToDepthExtrinsics'], dtype=np.float64).reshape(4, 4))
    else:
        T_d2c = np.eye(4, dtype=np.float64)

    pts_raw_h = np.hstack([_unalign_points(pts_probe, axis_inv), np.ones((9, 1), dtype=np.float64)])

    valid_cands = []
    for f_i, (_, _, T_d2w) in enumerate(all_triples):
        T_d2w = np.asarray(T_d2w, dtype=np.float64)
        if not np.isfinite(T_d2w).all():
            continue
        T_w2d = np.linalg.inv(T_d2w)
        pc = (T_d2c @ ((T_w2d @ pts_raw_h.T))).T[:, :3]
        z_ctr = float(pc[0, 2])
        if not (min_dist <= z_ctr <= max_dist):
            continue
        u_ctr = pc[0, 0] * fx_c / z_ctr + cx_c
        v_ctr = pc[0, 1] * fy_c / z_ctr + cy_c
        if not (border_margin * W_c <= u_ctr <= (1.0 - border_margin) * W_c and
                border_margin * H_c <= v_ctr <= (1.0 - border_margin) * H_c):
            continue

        z_cor = pc[1:, 2]
        ok_cor = z_cor > 0.25
        u_cor = pc[1:, 0] * fx_c / np.where(ok_cor, z_cor, 1.0) + cx_c
        v_cor = pc[1:, 1] * fy_c / np.where(ok_cor, z_cor, 1.0) + cy_c
        in_cor = int((ok_cor & (u_cor >= 0) & (u_cor < W_c) & (v_cor >= 0) & (v_cor < H_c)).sum())
        if in_cor < 4:
            continue

        T_al = axis @ T_d2w
        cam_pos = T_al[:3, 3]
        az = float(math.atan2(cam_pos[1] - ctr[1], cam_pos[0] - ctr[0]))
        dist_3d = float(np.linalg.norm(cam_pos - ctr))
        seed_score = float(in_cor) - 0.35 * abs(dist_3d - 1.8)
        valid_cands.append({
            'idx': f_i,
            'az': az,
            'seed_score': seed_score,
        })

    n_valid = len(valid_cands)
    if n_valid == 0:
        return [], {'n_valid': 0, 'azimuth_span_deg': 0.0}

    k_target = min(max(1, int(k_views)), n_valid)
    best_seed = max(range(n_valid), key=lambda i: valid_cands[i]['seed_score'])
    chosen = [best_seed]
    chosen_set = {best_seed}

    while len(chosen) < k_target:
        best_i = None
        best_score = -1e9
        for i in range(n_valid):
            if i in chosen_set:
                continue
            az_i = valid_cands[i]['az']
            min_ang = min(
                abs((az_i - valid_cands[j]['az'] + math.pi) % (2.0 * math.pi) - math.pi)
                for j in chosen
            )
            sc = min_ang + 0.02 * valid_cands[i]['seed_score']
            if sc > best_score:
                best_score = sc
                best_i = i
        if best_i is None:
            break
        chosen.append(best_i)
        chosen_set.add(best_i)

    picked_indices = sorted(valid_cands[i]['idx'] for i in chosen)
    if len(chosen) >= 2:
        azs = sorted(valid_cands[i]['az'] for i in chosen)
        gaps = [azs[k + 1] - azs[k] for k in range(len(azs) - 1)]
        gaps.append((azs[0] + 2.0 * math.pi) - azs[-1])
        span_deg = math.degrees(2.0 * math.pi - max(gaps))
    else:
        span_deg = 0.0

    return picked_indices, {'n_valid': n_valid, 'azimuth_span_deg': round(span_deg, 1)}


def fuse_and_refine_target_points(
    orig_pts,
    orig_bbox,
    extra_pts_list,
    q_low=0.0,
    q_high=100.0,
    tail_jump_ratio=0.0,
    min_new_views=2,
    min_ov_orig=0.55,
    min_vol_ratio=0.75,
    max_vol_ratio=1.65,
):
    """对已选中的目标执行严格 3D 实例锁定的两遍递进多视角点云融合与几何精修（单面片视角也能补全缺侧表面，绝不漂移吞并邻居）。"""
    orig_b = np.asarray(orig_bbox, dtype=np.float64).reshape(6)
    orig_pts_arr = np.asarray(orig_pts, dtype=np.float32) if orig_pts is not None and len(orig_pts) > 0 else np.zeros((0, 3), dtype=np.float32)
    orig_min = orig_b[:3] - orig_b[3:] * 0.5
    orig_max = orig_b[:3] + orig_b[3:] * 0.5
    orig_ext = np.maximum(orig_b[3:], 0.10)
    orig_vol = max(float(np.prod(np.maximum(orig_b[3:], 1e-3))), 1e-4)
    max_ext_step = np.maximum(0.45, 0.90 * orig_ext)

    cands = []
    for pm in (extra_pts_list or []):
        if pm is None or len(pm) < 20:
            continue
        p = np.asarray(pm, dtype=np.float64)
        pmn, pmx = p.min(axis=0), p.max(axis=0)
        pbox = np.concatenate([(pmn + pmx) * 0.5, np.maximum(pmx - pmn, 1e-3)])
        vol_r = float(np.prod(pbox[3:])) / orig_vol
        if vol_r > 2.5:
            continue
        # 不允许单视角点云相对初始框向任何一侧伸出过大距离（防大背景/隔壁物体）
        if np.any((pmn < orig_min - max_ext_step) | (pmx > orig_max + max_ext_step)):
            # 若超出仅来自极少数噪点，改用内嵌率门控；若主体超出则直接拒绝
            pass
        cands.append((p, pmn, pmx, pbox))

    cur_min = orig_min.copy()
    cur_max = orig_max.copy()
    accepted = []
    used = [False] * len(cands)

    # 两遍递进锁定：Pass 1 收纳紧贴初始框的侧面/顶面视角并延展包络；Pass 2 收纳通过侧面桥接连通的背面视角
    for _pass in range(2):
        added_this_pass = []
        for idx_c, (p, pmn, pmx, pbox) in enumerate(cands):
            if used[idx_c]:
                continue
            exp_min = cur_min - 0.15
            exp_max = cur_max + 0.15
            in_exp = np.all((p >= exp_min) & (p <= exp_max), axis=1)
            ov_frac = float(in_exp.mean())
            in_cnt = int(in_exp.sum())
            gap_cur = float(np.linalg.norm(np.maximum(0.0, np.maximum(cur_min - pmx, pmn - cur_max))))
            # 也要求大部分点在初始框合理延展半径内，绝不跨过空隙吞并邻居
            in_bound = float(np.all((p >= orig_min - max_ext_step) & (p <= orig_max + max_ext_step), axis=1).mean())
            aabb_iou = _bbox_iou_3d(orig_b, pbox)
            if in_bound >= 0.70 and gap_cur <= 0.15 and (ov_frac >= 0.40 or (in_cnt >= 35 and ov_frac >= 0.25) or aabb_iou >= 0.30):
                used[idx_c] = True
                accepted.append(p.astype(np.float32))
                added_this_pass.append((p, exp_min, exp_max))
        if not added_this_pass:
            break
        for p, _, _ in added_this_pass:
            lo_p = np.percentile(p, 5, axis=0)
            hi_p = np.percentile(p, 95, axis=0)
            cur_min = np.minimum(cur_min, np.maximum(lo_p, orig_min - max_ext_step))
            cur_max = np.maximum(cur_max, np.minimum(hi_p, orig_max + max_ext_step))

    if len(accepted) < int(min_new_views):
        return orig_b.astype(float).tolist(), orig_pts_arr, {
            'refined': False, 'reason': 'insufficient_views', 'n_accepted': len(accepted),
        }

    parts = [orig_pts_arr] + accepted if len(orig_pts_arr) >= 15 else accepted
    fused = np.vstack(parts)
    if len(fused) > 12000:
        idx_sub = np.linspace(0, len(fused) - 1, 12000, dtype=int)
        fused = fused[idx_sub]

    pts_kept = fused
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(fused.astype(np.float64))
        pcd = pcd.voxel_down_sample(voxel_size=0.02)
        if len(pcd.points) >= 35:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.8)
        pts_o3d = np.asarray(pcd.points, dtype=np.float32)
        if len(pts_o3d) >= 20:
            labels = np.array(pcd.cluster_dbscan(eps=0.12, min_points=8, print_progress=False))
            if labels.size > 0 and labels.max() >= 0:
                box_mn = orig_min - 0.08
                box_mx = orig_max + 0.08
                keep_mask = np.zeros(len(pts_o3d), dtype=bool)
                for lbl in range(int(labels.max()) + 1):
                    cm = labels == lbl
                    if not cm.any():
                        continue
                    cpts = pts_o3d[cm]
                    in_orig = float(np.all((cpts >= box_mn) & (cpts <= box_mx), axis=1).mean())
                    if in_orig >= 0.10:
                        keep_mask |= cm
                if keep_mask.sum() >= 15:
                    pts_kept = pts_o3d[keep_mask]
                else:
                    counts = np.bincount(labels[labels >= 0])
                    best_lbl = int(np.argmax(counts))
                    cand_p = pts_o3d[labels == best_lbl]
                    if len(cand_p) >= 15:
                        pts_kept = cand_p
            else:
                pts_kept = pts_o3d
        else:
            pts_kept = pts_o3d
    except Exception:
        pts_kept = fused

    if len(pts_kept) < 15:
        pts_kept = fused

    refined_bbox, pts_final = compute_robust_aabb(
        pts_kept, q_low=q_low, q_high=q_high, tail_jump_ratio=tail_jump_ratio,
    )
    ov_orig = _bbox_iou_3d(orig_b, refined_bbox)
    new_vol = max(float(np.prod(np.maximum(np.asarray(refined_bbox[3:], dtype=np.float64), 1e-3))), 1e-4)
    vol_ratio_final = new_vol / orig_vol
    if ov_orig < float(min_ov_orig) or vol_ratio_final < float(min_vol_ratio) or vol_ratio_final > float(max_vol_ratio):
        return orig_b.astype(float).tolist(), orig_pts_arr, {
            'refined': False,
            'reason': 'guard_reject',
            'n_accepted': len(accepted),
            'ov_orig': round(ov_orig, 4),
            'vol_ratio': round(vol_ratio_final, 3),
        }

    return refined_bbox, pts_final, {
        'refined': True,
        'n_accepted': len(accepted),
        'ov_orig': round(ov_orig, 4),
        'vol_ratio': round(vol_ratio_final, 3),
    }


def extract_core_seed_points(orig_pts, orig_bbox, max_pts=64):
    """提取紧贴目标真实表面的 3D 核心种子点（[15%, 85%] 内核子集 + 中位点），供全场景无遮挡 2D 掩码锁定使用。"""
    pts = np.asarray(orig_pts, dtype=np.float64) if orig_pts is not None and len(orig_pts) > 0 else np.zeros((0, 3), dtype=np.float64)
    if len(pts) >= 20:
        lo = np.percentile(pts, 15.0, axis=0)
        hi = np.percentile(pts, 85.0, axis=0)
        in_core = np.all((pts >= lo) & (pts <= hi), axis=1)
        core = pts[in_core] if int(in_core.sum()) >= 8 else pts
        if len(core) > int(max_pts):
            idx = np.linspace(0, len(core) - 1, int(max_pts), dtype=int)
            core = core[idx]
        med = np.median(pts, axis=0, keepdims=True)
        d_med = np.linalg.norm(pts - med, axis=1)
        surf_ctr = pts[int(np.argmin(d_med)):int(np.argmin(d_med)) + 1]
        return np.vstack([surf_ctr, core]).astype(np.float32)

    b = np.asarray(orig_bbox, dtype=np.float64).reshape(6)
    c, ext = b[:3], np.maximum(b[3:], 0.05)
    grid = []
    for sx in (-0.25, 0.0, 0.25):
        for sy in (-0.25, 0.0, 0.25):
            for sz in (-0.25, 0.0, 0.25):
                grid.append(c + np.array([sx * ext[0], sy * ext[1], sz * ext[2]]))
    return np.asarray(grid, dtype=np.float32)


def reconstruct_core_locked_point_cloud(
    orig_pts,
    orig_bbox,
    locked_pts_list,
    min_views=3,
    min_vol_ratio=0.55,
    max_vol_ratio=15.0,
    max_xy_ratio=3.5,
    min_core_retention=0.70,
    voxel_vote_size=0.04,
    voxel_vote_frac=0.28,
    preserve_orig_bbox=False,
):
    """v5.1 Pillar 1：基于 2D 核心像素锁定 + 多视角 3D 体素共识投票的高密度重建，彻底剔除偶发邻近串台与深度飞边。"""
    orig_b = np.asarray(orig_bbox, dtype=np.float64).reshape(6)
    orig_pts_arr = np.asarray(orig_pts, dtype=np.float32) if orig_pts is not None and len(orig_pts) > 0 else np.zeros((0, 3), dtype=np.float32)
    orig_min = orig_b[:3] - orig_b[3:] * 0.5
    orig_max = orig_b[:3] + orig_b[3:] * 0.5
    orig_vol = max(float(np.prod(np.maximum(orig_b[3:], 1e-3))), 1e-4)

    valid_list = [np.asarray(p, dtype=np.float32) for p in (locked_pts_list or []) if p is not None and len(p) >= 20]
    if len(valid_list) < int(min_views):
        return orig_b.astype(float).tolist(), orig_pts_arr, {
            'refined': False, 'reason': 'insufficient_locked_views', 'n_accepted': len(valid_list),
        }

    # 多视角 3D 体素共识投票：仅保留至少被 max(2, 28% 视角) 共同观测到的真实表面体素，消除 1~4 帧偶发邻居合并/背景深度漂移
    voted_list = valid_list
    n_v = len(valid_list)
    if float(voxel_vote_size) > 0.0 and n_v >= 4:
        vs = float(voxel_vote_size)
        min_vote = max(2, int(round(float(voxel_vote_frac) * n_v)))
        vote_counts = {}
        view_keys = []
        for p in valid_list:
            q = np.floor(p.astype(np.float64) / vs).astype(np.int64)
            # 打包三维整数体素坐标为唯一 64-bit 键（偏移 2^20 避免负数冲突）
            keys = ((q[:, 0] + 1048576) << 42) | ((q[:, 1] + 1048576) << 21) | (q[:, 2] + 1048576)
            view_keys.append(keys)
            for k in np.unique(keys):
                ki = int(k)
                vote_counts[ki] = vote_counts.get(ki, 0) + 1
        if len(orig_pts_arr) >= 15:
            q0 = np.floor(orig_pts_arr.astype(np.float64) / vs).astype(np.int64)
            k0 = ((q0[:, 0] + 1048576) << 42) | ((q0[:, 1] + 1048576) << 21) | (q0[:, 2] + 1048576)
            for k in np.unique(k0):
                ki = int(k)
                vote_counts[ki] = max(vote_counts.get(ki, 0), min_vote)
        keep_keys = {k for k, c in vote_counts.items() if c >= min_vote}
        if not keep_keys:
            return orig_b.astype(float).tolist(), orig_pts_arr, {
                'refined': False, 'reason': 'voxel_vote_insufficient', 'n_accepted': len(valid_list),
            }
        filtered = []
        for p, keys in zip(valid_list, view_keys):
            m_keep = np.fromiter((int(k) in keep_keys for k in keys), dtype=bool, count=len(keys))
            if int(m_keep.sum()) >= 15:
                filtered.append(p[m_keep])
        if len(filtered) < int(min_views) or sum(len(x) for x in filtered) < 40:
            return orig_b.astype(float).tolist(), orig_pts_arr, {
                'refined': False, 'reason': 'voxel_vote_insufficient', 'n_accepted': len(valid_list),
            }
        voted_list = filtered

    parts = ([orig_pts_arr] if len(orig_pts_arr) >= 15 else []) + voted_list
    fused = np.vstack(parts)
    if len(fused) > 60000:
        idx_sub = np.linspace(0, len(fused) - 1, 60000, dtype=int)
        fused = fused[idx_sub]

    pts_kept = fused
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(fused.astype(np.float64))
        pcd = pcd.voxel_down_sample(voxel_size=0.015)
        if len(pcd.points) >= 40:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.5)
        pts_o3d = np.asarray(pcd.points, dtype=np.float32)
        if len(pts_o3d) >= 20:
            labels = np.array(pcd.cluster_dbscan(eps=0.10, min_points=12, print_progress=False))
            if labels.size > 0 and labels.max() >= 0:
                box_mn = orig_min - 0.08
                box_mx = orig_max + 0.08
                best_lbl = -1
                best_score = (-1, -1)
                comp_info = {}
                for lbl in range(int(labels.max()) + 1):
                    cm = labels == lbl
                    cnt = int(cm.sum())
                    if cnt < 12:
                        continue
                    cpts = pts_o3d[cm]
                    in_cnt = int(np.all((cpts >= box_mn) & (cpts <= box_mx), axis=1).sum())
                    comp_info[lbl] = (cm, cpts, in_cnt, cnt)
                    if (in_cnt, cnt) > best_score:
                        best_score = (in_cnt, cnt)
                        best_lbl = lbl

                if best_lbl >= 0:
                    prim_cm, prim_pts, _, _ = comp_info[best_lbl]
                    p_mn, p_mx = prim_pts.min(axis=0), prim_pts.max(axis=0)
                    keep_mask = prim_cm.copy()
                    for lbl, (cm, cpts, in_cnt, cnt) in comp_info.items():
                        if lbl == best_lbl:
                            continue
                        cmn, cmx = cpts.min(axis=0), cpts.max(axis=0)
                        cctr = (cmn + cmx) * 0.5
                        in_xy = (
                            (cctr[0] >= p_mn[0] - 0.06) and (cctr[0] <= p_mx[0] + 0.06)
                            and (cctr[1] >= p_mn[1] - 0.06) and (cctr[1] <= p_mx[1] + 0.06)
                        )
                        below_z = (cmx[2] <= p_mx[2] + 0.05) and (p_mn[2] - cmx[2] <= 0.35)
                        if (in_xy and below_z) or (in_cnt >= 25 and (in_cnt / float(cnt)) >= 0.35):
                            keep_mask |= cm
                    if int(keep_mask.sum()) >= 20:
                        pts_kept = pts_o3d[keep_mask]
                    else:
                        pts_kept = prim_pts
            else:
                pts_kept = pts_o3d
        else:
            pts_kept = pts_o3d
    except Exception:
        pts_kept = fused

    if len(pts_kept) < 15:
        pts_kept = fused
    elif preserve_orig_bbox and len(orig_pts_arr) >= 15:
        pts_kept = np.vstack([pts_kept, orig_pts_arr])

    refined_bbox, pts_final = compute_robust_aabb(pts_kept, q_low=0.0, q_high=100.0, tail_jump_ratio=0.0)
    rb = np.asarray(refined_bbox, dtype=np.float64)
    r_mn, r_mx = rb[:3] - rb[3:] * 0.5, rb[:3] + rb[3:] * 0.5
    if len(orig_pts_arr) >= 15:
        core_ret = float(np.all((orig_pts_arr >= r_mn - 0.08) & (orig_pts_arr <= r_mx + 0.08), axis=1).mean())
    else:
        core_ret = 1.0 if _bbox_iou_3d(orig_b, rb) >= 0.30 else 0.0

    new_vol = max(float(np.prod(np.maximum(rb[3:], 1e-3))), 1e-4)
    vol_ratio_final = new_vol / orig_vol
    orig_xy = max(float(orig_b[3] * orig_b[4]), 1e-4)
    new_xy = max(float(rb[3] * rb[4]), 1e-4)
    xy_ratio_final = new_xy / orig_xy
    if float(min_vol_ratio) >= 0.85 and bool(np.any(rb[3:] < 0.85 * np.maximum(orig_b[3:], 1e-3))):
        return orig_b.astype(float).tolist(), orig_pts_arr, {
            'refined': False,
            'reason': 'axis_shrink_reject',
            'n_accepted': len(valid_list),
            'core_ret': round(core_ret, 4),
            'vol_ratio': round(vol_ratio_final, 3),
            'xy_ratio': round(xy_ratio_final, 3),
        }
    if (
        core_ret < float(min_core_retention)
        or vol_ratio_final < float(min_vol_ratio)
        or vol_ratio_final > float(max_vol_ratio)
        or xy_ratio_final > float(max_xy_ratio)
    ):
        return orig_b.astype(float).tolist(), orig_pts_arr, {
            'refined': False,
            'reason': 'core_guard_reject',
            'n_accepted': len(valid_list),
            'core_ret': round(core_ret, 4),
            'vol_ratio': round(vol_ratio_final, 3),
            'xy_ratio': round(xy_ratio_final, 3),
        }

    return refined_bbox, pts_final, {
        'refined': True,
        'n_accepted': len(valid_list),
        'core_ret': round(core_ret, 4),
        'vol_ratio': round(vol_ratio_final, 3),
        'xy_ratio': round(xy_ratio_final, 3),
    }


_FLOOR_STANDING_MAX_DZ = {
    'table': 0.62, 'coffee table': 0.45, 'end table': 0.50, 'dining table': 0.62, 'side table': 0.50,
    'desk': 0.62, 'chair': 0.72, 'office chair': 0.72, 'armchair': 0.72, 'sofa chair': 0.72,
    'stool': 0.55, 'bench': 0.48, 'bed': 0.95, 'couch': 0.85, 'sofa': 0.85,
    'refrigerator': 1.40, 'fridge': 1.40, 'bookshelf': 1.25, 'wardrobe': 1.40,
    'dresser': 0.75, 'nightstand': 0.50, 'ottoman': 0.42, 'trash can': 0.38,
    'recycling bin': 0.42, 'toilet': 0.60, 'bathtub': 0.50, 'cart': 0.65, 'file cabinet': 0.65,
}


def ground_bbox_to_local_floor(
    bbox,
    target_cls,
    pts_scene,
    min_gap=0.14,
    max_gap=0.72,
    ring_radius=0.80,
):
    """v5.0 零 GT 局部地面物理接地：基于纯 RGB-D 场景点云中物体正下方局部邻域的真实地面高程，修正缺失桌腿/椅腿的悬空底面，绝不误伤阶梯房间。"""
    b = np.asarray(bbox, dtype=np.float64).reshape(6).copy()
    if pts_scene is None or len(pts_scene) < 200:
        return b.tolist(), {'grounded': False, 'reason': 'no_scene'}

    tc = str(target_cls or '').strip().lower()
    head = tc.split()[-1] if tc else ''
    max_shallow_dz = _FLOOR_STANDING_MAX_DZ.get(tc, _FLOOR_STANDING_MAX_DZ.get(head, None))
    if max_shallow_dz is None:
        return b.tolist(), {'grounded': False, 'reason': 'non_floor_class'}

    x0, x1 = b[0] - b[3] * 0.5, b[0] + b[3] * 0.5
    y0, y1 = b[1] - b[4] * 0.5, b[1] + b[4] * 0.5
    z0, z1 = b[2] - b[5] * 0.5, b[2] + b[5] * 0.5
    dz = z1 - z0
    if dz >= float(max_shallow_dz):
        return b.tolist(), {'grounded': False, 'reason': 'already_tall_enough'}

    sc = np.asarray(pts_scene, dtype=np.float64)
    in_ring = (
        (sc[:, 0] >= x0 - ring_radius) & (sc[:, 0] <= x1 + ring_radius)
        & (sc[:, 1] >= y0 - ring_radius) & (sc[:, 1] <= y1 + ring_radius)
        & (sc[:, 2] <= z0 + 0.05)
    )
    local_z = sc[in_ring, 2]
    if len(local_z) < 40:
        return b.tolist(), {'grounded': False, 'reason': 'sparse_local_floor'}

    z_floor_local = float(np.percentile(local_z, 2.0))
    support_cnt = int(np.sum(np.abs(local_z - z_floor_local) <= 0.05))
    if support_cnt < 40:
        return b.tolist(), {'grounded': False, 'reason': 'weak_floor_support'}

    gap = z0 - z_floor_local
    top_above_floor = z1 - z_floor_local
    if gap < float(min_gap) or gap > float(max_gap) or top_above_floor < 0.48:
        return b.tolist(), {
            'grounded': False,
            'reason': 'gap_out_of_range',
            'gap': round(gap, 3),
            'z_floor_local': round(z_floor_local, 3),
        }

    solid_shelf = (
        (sc[:, 0] >= x0) & (sc[:, 0] <= x1)
        & (sc[:, 1] >= y0) & (sc[:, 1] <= y1)
        & (sc[:, 2] >= z0 - 0.08) & (sc[:, 2] <= z0 + 0.02)
    )
    if int(solid_shelf.sum()) >= 120 and gap >= 0.22:
        return b.tolist(), {
            'grounded': False,
            'reason': 'elevated_platform_detected',
            'gap': round(gap, 3),
            'z_floor_local': round(z_floor_local, 3),
        }

    new_z0 = z_floor_local
    b[2] = 0.5 * (new_z0 + z1)
    b[5] = max(1e-3, z1 - new_z0)
    return b.tolist(), {
        'grounded': True,
        'z_floor_local': round(z_floor_local, 3),
        'old_z0': round(z0, 3),
        'gap': round(gap, 3),
    }


def _bbox_iou_3d(b1, b2):
    g = np.asarray(b1, dtype=np.float64)
    p = np.asarray(b2, dtype=np.float64)
    gmin, gmax = g[:3] - g[3:] * 0.5, g[:3] + g[3:] * 0.5
    pmin, pmax = p[:3] - p[3:] * 0.5, p[:3] + p[3:] * 0.5
    inter = np.maximum(0.0, np.minimum(gmax, pmax) - np.maximum(gmin, pmin))
    vi = float(inter.prod())
    if vi <= 0.0:
        return 0.0
    vg = float(np.maximum(g[3:], 1e-6).prod())
    vp = float(np.maximum(p[3:], 1e-6).prod())
    den = vg + vp - vi
    return vi / den if den > 0.0 else 0.0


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
    bbox_q_low=0.0,
    bbox_q_high=100.0,
    bbox_tail_jump=0.0,
    dedup_iou=0.0,
    linkage='average',
    two_sided_depth=False,
    distinct_pixels=False,
    clean_mode='strict',
    use_mutex=True,
    use_depth_buffer=True,
    consensus_mode='label_map',
):
    """迭代平均连结 / 全连结视角共识聚类（Average-Linkage / Complete-Linkage Agglomerative Clustering）：
    - linkage='average': 原默认，要求跨簇有共视边且均值 >= tau_vc，最大共视 >= min_covis；
    - linkage='complete' (M1): 严格全连结证书，要求跨簇每一对节点都满足 covis >= min_covis 且 vc >= tau_vc，彻底防链式桥接误并。
    """
    M = len(mask_nodes)
    if M == 0:
        if consensus_mode not in ('label_map', 'containment'):
            raise ValueError(f"Invalid consensus_mode: {consensus_mode!r}")
        return []

    vc_mat, covis_mat = compute_view_consensus_matrix(
        mask_nodes, frames_meta, axis, info,
        contain_thresh=contain_thresh,
        max_center_gap=max_center_gap,
        two_sided_depth=two_sided_depth,
        distinct_pixels=distinct_pixels,
        use_mutex=use_mutex,
        use_depth_buffer=use_depth_buffer,
        consensus_mode=consensus_mode,
    )

    # 初始化每个节点为一个簇
    clusters = [[i] for i in range(M)]
    cluster_frames = [{mask_nodes[i]['frame_idx']} for i in range(M)]
    use_complete = (str(linkage).lower() == 'complete')

    while len(clusters) > 1:
        best_pair = None
        best_sim = tau_vc - 1e-6

        n_c = len(clusters)
        for a in range(n_c):
            fa = cluster_frames[a]
            na = clusters[a]
            for b in range(a + 1, n_c):
                # 同帧互斥：若两簇在同一帧里各自包含不同掩码，禁止合并
                if use_mutex and not fa.isdisjoint(cluster_frames[b]):
                    continue
                nb = clusters[b]
                if use_complete:
                    valid_complete = True
                    min_sim = 1.0
                    for i in na:
                        for j in nb:
                            cv = int(covis_mat[i, j])
                            sc = float(vc_mat[i, j])
                            if cv < int(min_covis) or sc < float(tau_vc):
                                valid_complete = False
                                break
                            if sc < min_sim:
                                min_sim = sc
                        if not valid_complete:
                            break
                    if not valid_complete:
                        continue
                    score_sim = float(min_sim)
                else:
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
                    score_sim = float(np.mean(sims))
                if score_sim > best_sim:
                    best_sim = score_sim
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
        # 分位数紧致包络进一步剔除深度飞点，避免单个噪点把 3D 框拉胖
        pts_clean = _clean_instance_points(all_pts, clean_mode=clean_mode)
        if len(pts_clean) < 15:
            pts_clean = all_pts
        bbox, pts_clean = compute_robust_aabb(
            pts_clean, q_low=bbox_q_low, q_high=bbox_q_high, tail_jump_ratio=bbox_tail_jump,
        )
        mean_score = float(np.mean([mask_nodes[i].get('score', 0.5) for i in c_nodes]))
        out.append({
            'node_ids': c_nodes,
            'frame_ids': f_ids,
            'pts_aligned': pts_clean,
            'bbox': bbox,
            'mean_score': mean_score,
            'n_frames': len(f_ids),
        })

    # 同帧互斥约束下的 3D 空间极高重叠碎片去重合并（默认 dedup_iou=0.0 保持与 v2.1 严格一致）
    if float(dedup_iou) > 0.0:
        while len(out) > 1:
            best_merge = None
            best_iou = float(dedup_iou) - 1e-6
            n_out = len(out)
            for a in range(n_out):
                fa = set(out[a]['frame_ids'])
                for b in range(a + 1, n_out):
                    if use_mutex and not fa.isdisjoint(out[b]['frame_ids']):
                        continue
                    ov = _bbox_iou_3d(out[a]['bbox'], out[b]['bbox'])
                    if ov > best_iou:
                        best_iou = ov
                        best_merge = (a, b)
            if best_merge is None:
                break
            a, b = best_merge
            merged_nodes = out[a]['node_ids'] + out[b]['node_ids']
            merged_fids = sorted(set(out[a]['frame_ids']) | set(out[b]['frame_ids']))
            merged_pts_raw = np.vstack([
                np.asarray(out[a]['pts_aligned'], dtype=np.float32),
                np.asarray(out[b]['pts_aligned'], dtype=np.float32),
            ])
            pts_clean = _clean_instance_points(merged_pts_raw, clean_mode=clean_mode)
            if len(pts_clean) < 15:
                pts_clean = merged_pts_raw
            bbox, pts_clean = compute_robust_aabb(
                pts_clean, q_low=bbox_q_low, q_high=bbox_q_high, tail_jump_ratio=bbox_tail_jump,
            )
            mean_score = float(np.mean([mask_nodes[i].get('score', 0.5) for i in merged_nodes]))
            out[a] = {
                'node_ids': merged_nodes,
                'frame_ids': merged_fids,
                'pts_aligned': pts_clean,
                'bbox': bbox,
                'mean_score': mean_score,
                'n_frames': len(merged_fids),
            }
            del out[b]

    out.sort(key=lambda x: (x['n_frames'], x['mean_score'], len(x['pts_aligned'])), reverse=True)
    return out


def _clean_instance_points(pts, max_pts=6000, clean_mode='strict'):
    """对融合后的实例 3D 点云做体素下采样 + 统计/分位去噪（优先 Open3D SOR+DBSCAN，兜底分位裁剪）。"""
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, max_pts, dtype=int)
        pts = pts[idx]
    mode = str(clean_mode or 'strict').lower()
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        pcd = pcd.voxel_down_sample(voxel_size=0.02)
        std_r = 2.2 if mode == 'gentle' else 1.5
        if len(pcd.points) >= 35:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=std_r)
        if len(pcd.points) >= 20:
            eps_v = 0.15 if mode == 'gentle' else 0.10
            min_p = 6 if mode == 'gentle' else 10
            labels = np.array(pcd.cluster_dbscan(eps=eps_v, min_points=min_p, print_progress=False))
            if labels.size > 0 and labels.max() >= 0:
                counts = np.bincount(labels[labels >= 0])
                best_lbl = int(np.argmax(counts))
                pts_all = np.asarray(pcd.points, dtype=np.float32)
                if mode == 'gentle':
                    main_mask = (labels == best_lbl)
                    pts_main = pts_all[main_mask]
                    main_cnt = int(counts[best_lbl])
                    mn0, mx0 = pts_main.min(axis=0), pts_main.max(axis=0)
                    keep_mask = main_mask.copy()
                    min_sec = max(10, int(0.08 * main_cnt))
                    for lbl in range(len(counts)):
                        if lbl == best_lbl or int(counts[lbl]) < min_sec:
                            continue
                        cm = (labels == lbl)
                        pts_c = pts_all[cm]
                        mn_c, mx_c = pts_c.min(axis=0), pts_c.max(axis=0)
                        gap = np.maximum(0.0, np.maximum(mn0 - mx_c, mn_c - mx0))
                        if float(np.linalg.norm(gap)) <= 0.25:
                            keep_mask |= cm
                    pts_out = pts_all[keep_mask]
                    if len(pts_out) >= 15:
                        return pts_out
                else:
                    pts_out = pts_all[labels == best_lbl]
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


def select_complementary_expansion_frames(
    all_triples,
    base_indices,
    axis,
    k_extra=12,
    min_pos_gap=0.15,
    max_cos_dup=0.96,
):
    """M2：在冻结母池视角之外，按 3D 相机位置与水平视线朝向贪心挑选最互补的新视角帧，避开近重复位姿。"""
    total = len(all_triples)
    if total == 0 or int(k_extra) <= 0:
        return []

    ax = np.asarray(axis, dtype=np.float64)
    poses = []
    for _, _, T_d2w in all_triples:
        T_al = ax @ np.asarray(T_d2w, dtype=np.float64)
        pos = T_al[:3, 3]
        fwd_xy = T_al[:2, 2]
        fn = float(np.linalg.norm(fwd_xy))
        fwd = (fwd_xy / fn) if fn >= 1e-5 else np.array([0.0, 1.0], dtype=np.float64)
        poses.append((pos, fwd))

    selected = {int(i) for i in (base_indices or []) if 0 <= int(i) < total}
    candidates = [i for i in range(total) if i not in selected]
    if not candidates:
        return []

    added = []
    for _ in range(min(int(k_extra), len(candidates))):
        best_idx = None
        best_score = -1.0
        for ci in candidates:
            if ci in selected:
                continue
            p_c, f_c = poses[ci]
            if not selected:
                score = 1.0
            else:
                is_dup = False
                min_nov = float('inf')
                for si in selected:
                    p_s, f_s = poses[si]
                    d_pos = float(np.linalg.norm(p_c - p_s))
                    cos_h = float(np.clip(np.dot(f_c, f_s), -1.0, 1.0))
                    if d_pos < float(min_pos_gap) and cos_h > float(max_cos_dup):
                        is_dup = True
                        break
                    nov = d_pos + 0.8 * (1.0 - cos_h)
                    if nov < min_nov:
                        min_nov = nov
                if is_dup:
                    continue
                score = min_nov
            if score > best_score:
                best_score = score
                best_idx = ci
        if best_idx is None:
            break
        selected.add(best_idx)
        added.append(best_idx)

    return sorted(added)
