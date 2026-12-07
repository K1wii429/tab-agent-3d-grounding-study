# -*- coding: utf-8 -*-
"""视角共识 3D 实例聚类（view_consensus.py）与纯 RGB-D BEV 融合本地测试套件"""
import glob
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'TAB-Agent'))
sys.path.insert(0, os.path.join(ROOT, 'tab_cloud'))

from agent.tools.view_consensus import (  # noqa: E402
    build_frame_label_map,
    cluster_masks_view_consensus,
    compute_robust_aabb,
    extract_core_seed_points,
    fuse_and_refine_target_points,
    fuse_rgbd_scene_cloud,
    ground_bbox_to_local_floor,
    project_aligned_to_frame,
    rank_clusters_monotonic_augment,
    rank_clusters_with_landmarks,
    reconstruct_core_locked_point_cloud,
    select_coarse_to_fine_indices,
    select_diverse_target_views,
)
from gt_b4_harness import render_heading_bev  # noqa: E402
from e2e_harness_eval import iou_3d  # noqa: E402


def _make_camera_pose(pos, target):
    """构造相机外参 T_d2w（ScanNet 约定：+Z 朝向目标，+Y 向下，+X 向右）。"""
    pos = np.asarray(pos, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    z_axis = target - pos
    z_axis /= np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(z_axis, world_up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # 向下
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = pos
    return T


def _rasterize_mask(pts, T_d2w, info, radius=4):
    H, W = int(info['colorHeight']), int(info['colorWidth'])
    u, v, _ = project_aligned_to_frame(pts, T_d2w, np.eye(4), info)
    m = np.zeros((H, W), dtype=bool)
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            uu = np.clip(u + du, 0, W - 1)
            vv = np.clip(v + dv, 0, H - 1)
            m[vv, uu] = True
    return m


def test_cross_view_non_overlapping_and_sibling_separation():
    """核心科学验证：
    - Chair A 正面（Frame 0）与侧面（Frame 1）体素 0% 重叠 -> 经由斜视角 Frame 2/3 视角共识合并为 1 个实例；
    - Chair B 紧邻 Chair A（间距仅 0.25m）-> 严格分离为独立第 2 个实例，绝不粘连。
    """
    rng = np.random.default_rng(42)
    info = {
        'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 320.0, 'my_color': 240.0,
        'fx_depth': 500.0, 'fy_depth': 500.0, 'mx_depth': 320.0, 'my_depth': 240.0,
        'colorWidth': 640, 'colorHeight': 480,
    }
    axis = np.eye(4)

    # Chair A 位于 x in [-0.70, -0.20], y in [0.0, 0.50], z in [0.0, 0.80]
    # 正面 (y=0.0) 与 左侧面 (x=-0.70) 零体素重叠
    a_front = np.column_stack([rng.uniform(-0.68, -0.22, 160), np.full(160, 0.02), rng.uniform(0.05, 0.75, 160)])
    a_side = np.column_stack([np.full(160, -0.70), rng.uniform(0.08, 0.48, 160), rng.uniform(0.05, 0.75, 160)])
    a_both = np.vstack([a_front, a_side])

    # Chair B 紧邻 Chair A，位于 x in [0.05, 0.55], y in [0.0, 0.50], z in [0.0, 0.80]（间距仅 0.25m）
    b_front = np.column_stack([rng.uniform(0.07, 0.53, 160), np.full(160, 0.02), rng.uniform(0.05, 0.75, 160)])
    b_side = np.column_stack([np.full(160, 0.55), rng.uniform(0.08, 0.48, 160), rng.uniform(0.05, 0.75, 160)])
    b_both = np.vstack([b_front, b_side])

    # 4 个相机视角：正面、左侧、左前 45°、右前 45°
    T0 = _make_camera_pose([0.0, -2.5, 1.0], [0.0, 0.25, 0.4])
    T1 = _make_camera_pose([-2.5, 0.25, 1.0], [-0.45, 0.25, 0.4])
    T2 = _make_camera_pose([-1.8, -1.8, 1.1], [-0.1, 0.25, 0.4])
    T3 = _make_camera_pose([1.8, -1.8, 1.1], [0.0, 0.25, 0.4])

    # 每帧局部掩码
    m0_a, m0_b = _rasterize_mask(a_front, T0, info), _rasterize_mask(b_front, T0, info)
    m1_a = _rasterize_mask(a_side, T1, info)
    m2_a, m2_b = _rasterize_mask(a_both, T2, info), _rasterize_mask(b_both, T2, info)
    m3_a, m3_b = _rasterize_mask(a_both, T3, info), _rasterize_mask(b_both, T3, info)

    frames_meta = [
        {'T_d2w': T0, 'label_map': build_frame_label_map([m0_a, m0_b], 480, 640)},
        {'T_d2w': T1, 'label_map': build_frame_label_map([m1_a], 480, 640)},
        {'T_d2w': T2, 'label_map': build_frame_label_map([m2_a, m2_b], 480, 640)},
        {'T_d2w': T3, 'label_map': build_frame_label_map([m3_a, m3_b], 480, 640)},
    ]
    mask_nodes = [
        {'frame_idx': 0, 'local_id': 0, 'pts': a_front, 'score': 0.9},  # 0: A front
        {'frame_idx': 0, 'local_id': 1, 'pts': b_front, 'score': 0.9},  # 1: B front
        {'frame_idx': 1, 'local_id': 0, 'pts': a_side,  'score': 0.85}, # 2: A side (0 overlap with 0!)
        {'frame_idx': 2, 'local_id': 0, 'pts': a_both,  'score': 0.92}, # 3: A diag
        {'frame_idx': 2, 'local_id': 1, 'pts': b_both,  'score': 0.88}, # 4: B diag
        {'frame_idx': 3, 'local_id': 0, 'pts': a_both,  'score': 0.91}, # 5: A diag2
        {'frame_idx': 3, 'local_id': 1, 'pts': b_both,  'score': 0.89}, # 6: B diag2
    ]

    clusters = cluster_masks_view_consensus(mask_nodes, frames_meta, axis, info, tau_vc=0.55, min_covis=2)
    print(f"[Test 1] 聚类数={len(clusters)}，各簇节点={[sorted(c['node_ids']) for c in clusters]}")
    assert len(clusters) == 2, f"期望 2 个独立实例簇，实际得到 {len(clusters)}"
    sets = [set(c['node_ids']) for c in clusters]
    assert {0, 2, 3, 5} in sets, f"Chair A 正面(0)与侧面(2)未成功跨视角合并: {sets}"
    assert {1, 4, 6} in sets, f"Chair B 未独立成簇: {sets}"
    print("[Test 1] PASS: 0% 体素重叠跨视角成功合并，且 0.25m 紧邻同类严格分离！")


def test_real_rgbd_fusion_bev():
    """用本地 tab_workspace/scene0050_00 原始 RGB-D 帧融合点云（零 GT .ply）并渲染 Heading-Up BEV。"""
    sdir = r'D:\tab_data\scannet-frames\scene0050_00'
    if not os.path.exists(sdir):
        sdir = os.path.join(ROOT, 'tab_workspace', 'scene0050_00')
    jpgs = sorted(glob.glob(os.path.join(sdir, '*.jpg')))
    if not jpgs:
        print("[Test 2] SKIP: 未找到 tab_workspace/scene0050_00/*.jpg")
        return
    from agent.tools.sub_tools import load_info_file, load_extrinsics
    info_path = os.path.join(sdir, 'scene0050_00.txt')
    if not os.path.exists(info_path):
        info_path = r'D:\tab_data\scannet-dataset\scene0050_00\scene0050_00.txt'
    if not os.path.exists(info_path):
        print("[Test 2] SKIP: 缺少 scene0050_00.txt")
        return
    info = load_info_file(info_path)
    axis = np.asarray(info['axisAlignment'], dtype=np.float64).reshape(4, 4)
    step = max(1, len(jpgs) // 16)
    triples = []
    for f in jpgs[::step][:16]:
        dep = f.replace('.jpg', '.png')
        ext = f.replace('.jpg', '.txt')
        if os.path.exists(dep) and os.path.exists(ext):
            T = load_extrinsics(ext)
            if hasattr(T, 'cpu'):
                T = T.cpu().numpy()
            triples.append((f, dep, np.asarray(T, dtype=np.float64)))
    pts, cols = fuse_rgbd_scene_cloud(triples, info, axis, max_points=120000)
    print(f"[Test 2] 纯 RGB-D 融合点云点数={len(pts)} (来自 {len(triples)} 帧，零 GT 网格)")
    assert len(pts) > 20000, f"融合点云过少: {len(pts)}"

    # 用第一帧相机位姿渲染无 GT 网格的 Heading-Up BEV
    bev = render_heading_bev(pts, cols, {}, [], 'chair', triples[0][2], axis, size=800)
    out_p = r'C:\Users\K1wii\.gemini\antigravity\brain\76945dc1-ebb6-4f2b-afa2-f8b1d161de96\scratch\test_gtfree_rgbd_bev.png'
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    bev.save(out_p)
    print(f"[Test 2] PASS: 纯 RGB-D Heading-Up BEV 已保存至 {out_p}")


def test_robust_quantile_aabb_against_depth_flyers():
    """Test 3：验证分位数紧致包络在干净点云上保持高 IoU，并在 4% 深度飞点污染下显著优于硬极值。"""
    rng = np.random.default_rng(123)
    gt_bbox = [1.0, 2.0, 0.5, 0.60, 0.60, 0.80]
    # 在立方体表面均匀采点
    faces = []
    n_face = 400
    for s in (-0.30, 0.30):
        faces.append(np.column_stack([np.full(n_face, 1.0 + s), rng.uniform(1.70, 2.30, n_face), rng.uniform(0.10, 0.90, n_face)]))
        faces.append(np.column_stack([rng.uniform(0.70, 1.30, n_face), np.full(n_face, 2.0 + s), rng.uniform(0.10, 0.90, n_face)]))
    for s in (-0.40, 0.40):
        faces.append(np.column_stack([rng.uniform(0.70, 1.30, n_face), rng.uniform(1.70, 2.30, n_face), np.full(n_face, 0.5 + s)]))
    clean_pts = np.vstack(faces)

    bbox_clean, _ = compute_robust_aabb(clean_pts, q_low=2.0, q_high=98.0, tail_jump_ratio=0.12)
    bbox_clean_raw, _ = compute_robust_aabb(clean_pts, q_low=0.0, q_high=100.0)
    iou_clean = iou_3d(gt_bbox, bbox_clean)
    assert iou_clean >= 0.98, f"尾跳门控在干净点云上不应出现缩框: {iou_clean:.4f}"
    assert np.allclose(bbox_clean, bbox_clean_raw, atol=1e-4), "干净立方体面应完全不触发分位数裁剪"

    # 注入单侧 2% 边缘飞点（尾跳远超 12% 主跨度），验证尾跳门控精准切除飞点
    n_fly_att = max(10, int(0.02 * len(clean_pts)))
    flyers_att = np.column_stack([
        rng.uniform(1.31, 1.75, n_fly_att),
        rng.uniform(1.75, 2.25, n_fly_att),
        rng.uniform(0.15, 0.85, n_fly_att),
    ])
    noisy_att = np.vstack([clean_pts, flyers_att])

    bbox_hard, _ = compute_robust_aabb(noisy_att, q_low=0.0, q_high=100.0)
    bbox_rob, pts_env = compute_robust_aabb(noisy_att, q_low=2.0, q_high=98.0, tail_jump_ratio=0.12)
    iou_hard = iou_3d(gt_bbox, bbox_hard)
    iou_rob = iou_3d(gt_bbox, bbox_rob)
    assert iou_hard < 0.65, f"硬极值预期应受飞点大幅拉偏: {iou_hard:.4f}"
    assert iou_rob >= 0.90, f"尾跳门控分位数未能抵抗单侧 2% 深度飞点: {iou_rob:.4f}"
    assert len(pts_env) >= 15

    # 再验证更大比例（5%）后方墙面飞点经 SOR+DBSCAN + 尾跳分位数包络的联合抗飞点效果
    from agent.tools.view_consensus import _clean_instance_points
    n_fly_det = int(0.05 * len(clean_pts))
    flyers_det = np.column_stack([
        rng.uniform(1.48, 1.85, n_fly_det),
        rng.uniform(1.75, 2.25, n_fly_det),
        rng.uniform(0.15, 0.85, n_fly_det),
    ])
    pts_cleaned = _clean_instance_points(np.vstack([clean_pts, flyers_det]))
    bbox_full, _ = compute_robust_aabb(pts_cleaned, q_low=2.0, q_high=98.0, tail_jump_ratio=0.12)
    iou_full = iou_3d(gt_bbox, bbox_full)
    assert iou_full >= 0.90, f"SOR+DBSCAN+尾跳分位数联合抗 5% 飞点 IoU 过低: {iou_full:.4f}"

    # 小点云与禁用分位数退化边界保护
    tiny = clean_pts[:12]
    b_tiny, _ = compute_robust_aabb(tiny, q_low=2.0, q_high=98.0, tail_jump_ratio=0.12)
    assert len(b_tiny) == 6 and all(x > 0 for x in b_tiny[3:])
    print(f"[Test 3] PASS: clean={iou_clean:.3f} (零缩框) | 2% tail hard={iou_hard:.3f} -> rob={iou_rob:.3f} | 5% detached full={iou_full:.3f}")


def test_coarse_to_fine_viewpoint_sampling():
    """Test 4：验证 24 全局骨架 + 8 粗扫局部窗口混合采样在单窗口、双窗口、1 帧漏检桥接与零命中兜底下的行为。"""
    total = 300
    coarse_idx = np.round(np.linspace(0, total - 1, 80)).astype(int).tolist()

    # Case A: 局部单窗口（110..138 帧），混合 32 帧（24 全局骨架 + 8 窗口加密）
    scores_a = [0.85 if 110 <= f <= 138 else 0.0 for f in coarse_idx]
    picked_a, meta_a = select_coarse_to_fine_indices(total, coarse_idx, scores_a, k_fine=32, global_backbone_ratio=0.75)
    assert len(picked_a) == 32 and len(set(picked_a)) == 32
    assert picked_a == sorted(picked_a)
    in_win_a = sum(104 <= f <= 144 for f in picked_a)
    out_win_a = sum(not (104 <= f <= 144) for f in picked_a)
    assert in_win_a >= 10, f"单窗口加密后窗口内帧不足: {in_win_a}/32"
    assert out_win_a >= 20, f"全房间 24 帧全局骨架覆盖不足: out={out_win_a}/32"
    assert meta_a['n_hits'] > 0

    # Case B: 双分离窗口（30..60 与 200..240），防单窗口垄断塌缩
    scores_b = [0.95 if 30 <= f <= 60 else (0.65 if 200 <= f <= 240 else 0.0) for f in coarse_idx]
    picked_b, meta_b = select_coarse_to_fine_indices(total, coarse_idx, scores_b, k_fine=32, global_backbone_ratio=0.75)
    assert len(picked_b) == 32 and len(set(picked_b)) == 32
    w1_cnt = sum(24 <= f <= 66 for f in picked_b)
    w2_cnt = sum(194 <= f <= 246 for f in picked_b)
    assert w1_cnt >= 5 and w2_cnt >= 5, f"双窗口分配失衡: w1={w1_cnt}, w2={w2_cnt}"
    assert len(meta_b['windows']) == 2

    # Case C: 窗口内允许隔 1 帧漏检桥接
    hits_c = [i for i, f in enumerate(coarse_idx) if 100 <= f <= 120]
    scores_c = [0.8 if i in hits_c else 0.0 for i in range(len(coarse_idx))]
    if len(hits_c) >= 3:
        scores_c[hits_c[len(hits_c) // 2]] = 0.0
    _, meta_c = select_coarse_to_fine_indices(total, coarse_idx, scores_c, k_fine=32)
    assert len(meta_c['windows']) == 1, f"中间 1 帧漏检未能桥接: {meta_c['windows']}"

    # Case D: 全零命中均匀兜底
    picked_d, meta_d = select_coarse_to_fine_indices(total, coarse_idx, [0.0] * len(coarse_idx), k_fine=32)
    assert len(picked_d) == 32 and len(set(picked_d)) == 32 and meta_d['n_hits'] == 0
    print(f"[Test 4] PASS: 单窗={in_win_a}+全局={out_win_a}/32, 双窗=({w1_cnt},{w2_cnt}), 漏检桥接=1窗, 零命中兜底=32")


def test_landmark_guided_candidate_ranking():
    """Test 5：验证均衡排序（5 稳健保底 + 5 地标挽回）既挽回近地标目标又不误杀主候选。"""
    # 15 个候选椅子：#0..11 为远距（3~5m）强多视角干扰物，#12 为靠近 3.0m 长柜台的 2 帧真实目标
    clusters = []
    for i in range(12):
        clusters.append({
            'node_ids': [i],
            'frame_ids': list(range(8 + (i % 3))),
            'pts_aligned': np.zeros((30, 3), dtype=np.float32),
            'bbox': [4.0 + i * 0.6, 4.0, 0.4, 0.5, 0.5, 0.8],
            'mean_score': 0.92,
            'n_frames': 8 + (i % 3),
        })
    target_cluster = {
        'node_ids': [99],
        'frame_ids': [0, 1],
        'pts_aligned': np.zeros((30, 3), dtype=np.float32),
        'bbox': [0.0, 0.90, 0.4, 0.5, 0.5, 0.8],  # 距长柜台表面仅 0.15m，距柜台中心 1.3m
        'mean_score': 0.72,
        'n_frames': 2,
    }
    clusters.append(target_cluster)
    for j in range(2):
        clusters.append({
            'node_ids': [200 + j],
            'frame_ids': [0],
            'pts_aligned': np.zeros((20, 3), dtype=np.float32),
            'bbox': [8.0 + j, 5.0, 0.4, 0.5, 0.5, 0.8],
            'mean_score': 0.50,
            'n_frames': 1,
        })

    counter_anchor = {'counter': [{'bbox': [0.0, 0.0, 0.45, 3.0, 1.0, 0.9], 'n_frames': 6, 'mean_score': 0.9}]}

    # 无地标排序时：严格按 v2.1 稳健度排序，target_cluster 排在第 13 位被截断
    no_lm = rank_clusters_with_landmarks(clusters, anchor_clusters_by_cls={}, max_clusters=10)
    assert all(c['node_ids'] != [99] for c in no_lm), "无地标时目标本应按稳健度排在第 13 被 top-10 截断"

    # 有地标排序时：target_cluster 跃升前 3，且稳健度排名前 5 的强候选全部完整保留
    with_lm = rank_clusters_with_landmarks(clusters, anchor_clusters_by_cls=counter_anchor, max_clusters=10, reserve_robust=5)
    ids_top10 = [c['node_ids'][0] for c in with_lm]
    rob_top5_ids = {c['node_ids'][0] for c in no_lm[:5]}
    assert 99 in ids_top10[:3], f"显式地标邻近目标未跃升前 3: {ids_top10}"
    assert rob_top5_ids.issubset(set(ids_top10)), f"前 5 高稳健保底候选未全部保留: {rob_top5_ids - set(ids_top10)}"
    # 确保原 dict 未被原位修改（缓存隔离安全）
    assert 'rank_score' not in target_cluster and 'landmark_score' not in target_cluster
    print(f"[Test 5] PASS: 目标 #99 排名={ids_top10.index(99)+1}/10, 稳健前5全保留, 原缓存未污染")


def test_e2e_v3_orchestration_mock():
    """Test 6：端到端无 GPU / 无 API 全流程模拟测试，验证三阶段升级联动与场景缓存复用。"""
    import tempfile
    from PIL import Image
    import cv2
    import agent.tools.sub_tools as sub_tools
    import e2e_harness_eval as e2e

    info = {
        'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 320.0, 'my_color': 240.0,
        'fx_depth': 500.0, 'fy_depth': 500.0, 'mx_depth': 320.0, 'my_depth': 240.0,
        'colorWidth': 640, 'colorHeight': 480,
    }
    axis = np.eye(4, dtype=np.float64)
    H, W = 480, 640

    # 构造 1 个长柜台和 3 把椅子（椅子 C 靠近柜台且只在中后段帧可见）
    rng = np.random.default_rng(7)
    def box_pts(cx, cy, cz, dx, dy, dz, n=350):
        return np.column_stack([
            rng.uniform(cx - dx / 2, cx + dx / 2, n),
            rng.uniform(cy - dy / 2, cy + dy / 2, n),
            rng.uniform(cz - dz / 2, cz + dz / 2, n),
        ])

    objs = {
        'chair_far1': ([ -1.8, 0.5, 0.4, 0.5, 0.5, 0.8 ], box_pts(-1.8, 0.5, 0.4, 0.5, 0.5, 0.8)),
        'chair_far2': ([ -0.6, 0.5, 0.4, 0.5, 0.5, 0.8 ], box_pts(-0.6, 0.5, 0.4, 0.5, 0.5, 0.8)),
        'chair_near': ([  1.2, 0.5, 0.4, 0.5, 0.5, 0.8 ], box_pts( 1.2, 0.5, 0.4, 0.5, 0.5, 0.8)),
        'counter':    ([  1.2, 1.4, 0.45, 1.4, 0.8, 0.9 ], box_pts( 1.2, 1.4, 0.45, 1.4, 0.8, 0.9, 600)),
    }

    with tempfile.TemporaryDirectory() as tmp:
        scene = 'scene9999_00'
        s_dir = os.path.join(tmp, 'scannet-dataset', scene)
        f_dir = os.path.join(tmp, 'scannet-frames', scene)
        out_dir = os.path.join(tmp, 'imgs')
        os.makedirs(s_dir, exist_ok=True)
        os.makedirs(f_dir, exist_ok=True)

        with open(os.path.join(s_dir, f'{scene}.txt'), 'w', encoding='utf-8') as f:
            f.write("axisAlignment = " + " ".join(str(x) for x in axis.reshape(-1)) + "\n")
            f.write("colorHeight = 480\ncolorWidth = 640\n")
            f.write("depthHeight = 480\ndepthWidth = 640\n")
            f.write("fx_color = 500\nfy_color = 500\nmx_color = 320\nmy_color = 240\n")
            f.write("fx_depth = 500\nfy_depth = 500\nmx_depth = 320\nmy_depth = 240\n")
            f.write("colorToDepthExtrinsics = " + " ".join(str(x) for x in np.eye(4).reshape(-1)) + "\n")

        frame_objs = {}
        n_frames = 36
        for fi in range(n_frames):
            # 相机沿 X 从 -2.4 扫到 +1.6
            cam_x = -2.4 + 4.0 * fi / float(n_frames - 1)
            T = _make_camera_pose([cam_x, -2.5, 1.2], [cam_x, 0.8, 0.4])
            stem = f'{fi:05d}'
            np.savetxt(os.path.join(f_dir, f'{stem}.txt'), T, fmt='%.6f')
            Image.new('RGB', (W, H), (140, 140, 145)).save(os.path.join(f_dir, f'{stem}.jpg'))

            depth_mm = np.full((H, W), 4000, dtype=np.uint16)
            vis_map = {}
            for name, (_, pts) in objs.items():
                u, v, _ = project_aligned_to_frame(pts, T, axis, info)
                if len(u) < 40:
                    continue
                # 反求各自到当前相机 Z 深度并光栅化成小块掩码
                ph = np.hstack([pts, np.ones((len(pts), 1))])
                pd = (np.linalg.inv(T) @ ph.T).T[:, :3]
                zd = pd[:, 2]
                ok = zd > 0.1
                uc = np.round(pd[ok, 0] * 500.0 / zd[ok] + 320.0).astype(int)
                vc = np.round(pd[ok, 1] * 500.0 / zd[ok] + 240.0).astype(int)
                z_ok = zd[ok]
                in_img = (uc >= 2) & (uc < W - 2) & (vc >= 2) & (vc < H - 2)
                if in_img.sum() < 40:
                    continue
                m = np.zeros((H, W), dtype=bool)
                for px, py, pz in zip(uc[in_img], vc[in_img], z_ok[in_img]):
                    m[py - 2:py + 3, px - 2:px + 3] = True
                    cur_mm = int(round(pz * 1000.0))
                    depth_mm[py - 2:py + 3, px - 2:px + 3] = np.minimum(
                        depth_mm[py - 2:py + 3, px - 2:px + 3], cur_mm
                    )
                vis_map[name] = m
            cv2.imwrite(os.path.join(f_dir, f'{stem}.png'), depth_mm)
            frame_objs[stem] = vis_map

        # Monkeypatch parse_query_targets, segment_mask, segment_mask_batch, ask_b4
        orig_seg = sub_tools.segment_mask
        orig_seg_b = sub_tools.segment_mask_batch
        orig_parse = e2e.parse_query_targets
        orig_ask = e2e.ask_b4

        class _DummyClient:
            def __init__(self):
                self.mode = 'mock'

            def response(self, msgs):
                return '{"target_class": "chair", "anchors": ["counter"]}'

        def fake_seg(proc, model, raw_image, prompt, threshold=0.5):
            # 根据像素大小或最近调用匹配对应帧太麻烦，改为直接把 frame_objs 映射放进 img_cache 查找或挂载 _mock_stem
            # 这里我们按图像尺寸区分粗扫（<640）与精扫（640x480）太粗糙，因此直接改写 segment_mask 借助 ImageDraw 读帧编号不可靠，
            # 改用顺序追踪：通过 Pillow info / Image 缓存对比尺寸或重写临时辅助。
            return None, {'masks': np.zeros((0, raw_image.size[1], raw_image.size[0]), dtype=np.float32), 'scores': np.zeros((0,), dtype=np.float32)}

        # 更稳妥：在 img 上通过 Open 顺序映射，把文件名与对象关联到 _PATH_TO_STEM（利用 Image.open 包装）
        orig_open = Image.open
        img_id_to_stem = {}

        def tracked_open(fp, *args, **kwargs):
            im = orig_open(fp, *args, **kwargs)
            stem = os.path.splitext(os.path.basename(str(fp)))[0]
            im._mock_stem = stem
            img_id_to_stem[id(im)] = stem
            return im

        orig_convert = Image.Image.convert

        def tracked_convert(self, *args, **kwargs):
            out = orig_convert(self, *args, **kwargs)
            stem = getattr(self, '_mock_stem', None) or img_id_to_stem.get(id(self))
            if stem:
                out._mock_stem = stem
                img_id_to_stem[id(out)] = stem
            return out

        orig_resize = Image.Image.resize

        def tracked_resize(self, *args, **kwargs):
            out = orig_resize(self, *args, **kwargs)
            stem = getattr(self, '_mock_stem', None) or img_id_to_stem.get(id(self))
            if stem:
                out._mock_stem = stem
                img_id_to_stem[id(out)] = stem
            return out

        seg_calls = []

        def _masks_for(im, prompt):
            seg_calls.append(prompt)
            stem = getattr(im, '_mock_stem', None) or img_id_to_stem.get(id(im))
            vis = frame_objs.get(stem, {})
            w_t, h_t = im.size
            sel_names = [k for k in vis if (k.startswith('chair') if 'chair' in prompt else k == prompt)]
            if not sel_names:
                return None, {'masks': np.zeros((0, h_t, w_t), dtype=np.float32), 'scores': np.zeros((0,), dtype=np.float32)}
            ms = []
            scs = []
            for nm in sel_names:
                m = vis[nm]
                if (w_t, h_t) != (W, H):
                    m = cv2.resize(m.astype(np.uint8), (w_t, h_t), interpolation=cv2.INTER_NEAREST) > 0
                ms.append(m.astype(np.float32))
                scs.append(0.92 if nm == 'chair_near' else 0.85)
            arr = np.stack(ms, axis=0)
            return arr, {'masks': arr, 'scores': np.array(scs, dtype=np.float32)}

        def mock_seg(proc, model, raw_image, prompt, threshold=0.5):
            return _masks_for(raw_image, prompt)

        def mock_seg_batch(proc, model, images, prompts, threshold=0.5):
            ms_list, res_list = [], []
            pr = prompts[0] if isinstance(prompts, (list, tuple)) else prompts
            for im in images:
                m, r = _masks_for(im, pr)
                ms_list.append(m)
                res_list.append(r)
            return ms_list, res_list

        try:
            Image.open = tracked_open
            Image.Image.convert = tracked_convert
            Image.Image.resize = tracked_resize
            sub_tools.segment_mask = mock_seg
            sub_tools.segment_mask_batch = mock_seg_batch
            e2e.parse_query_targets = lambda client, desc, return_explicit=False: (
                ('chair', ['counter'], ['counter']) if ('counter' in desc and return_explicit)
                else (('chair', ['table', 'door'], []) if return_explicit else ('chair', ['counter']))
            )
            e2e.ask_b4 = lambda client, fp_p, bev_p, tbl, desc, n_cand, mode='full', gallery_path=None: (1, 'mock pick #1')

            sc_cache = {}
            r1 = e2e.run_single_query_e2e(
                0, scene, 'the chair next to the counter', objs['chair_near'][0],
                None, None, _DummyClient(),
                os.path.join(tmp, 'scannet-dataset'), os.path.join(tmp, 'scannet-frames'), out_dir,
                sc_cache, k_frames=32, max_clusters=2, base_keep=1, coarse_frames=36, coarse_res=320,
                anchor_frames=16, reserve_robust=1, use_landmark_rank=True,
                use_two_pass=False, use_target_refine=False,
            )
            assert r1['n_clusters'] == 2 and r1['n_raw_clusters'] >= 3, f"期望保留2个/原始>=3个: {r1}"
            assert r1['oracle_iou'] >= 0.75, f"端到端测试期望锁定目标并取得高 oracle IoU: {r1}"
            assert r1['explicit_anchors'] == ['counter']

            seg_calls.clear()
            # 同场景第二次查询：换无显式地标描述，应命中 coarse_cache 与 cls_cache（零 chair 重复分割）
            r2 = e2e.run_single_query_e2e(
                1, scene, 'a brown chair in the center of the room', objs['chair_far2'][0],
                None, None, _DummyClient(),
                os.path.join(tmp, 'scannet-dataset'), os.path.join(tmp, 'scannet-frames'), out_dir,
                sc_cache, k_frames=32, max_clusters=2, base_keep=1, coarse_frames=36, coarse_res=320,
                anchor_frames=16, reserve_robust=1, use_landmark_rank=True,
                use_two_pass=False, use_target_refine=False,
            )
            assert r2['n_clusters'] == 2 and r2['explicit_anchors'] == []
            assert r2['oracle_iou'] >= 0.75, f"r2 期望命中居中稳健目标 chair_far2: {r2}"
            assert 'chair' not in seg_calls, f"同场景同类别未复用缓存: {seg_calls}"
            print(f"[Test 6] PASS: mock E2E v3.0 串联正常 (q0 oracle={r1['oracle_iou']:.3f}, q1 oracle={r2['oracle_iou']:.3f}, raw={r1['n_raw_clusters']}->kept={r1['n_clusters']}, cache_hit=True)")
        finally:
            Image.open = orig_open
            Image.Image.convert = orig_convert
            Image.Image.resize = orig_resize
            sub_tools.segment_mask = orig_seg
            sub_tools.segment_mask_batch = orig_seg_b
            e2e.parse_query_targets = orig_parse
            e2e.ask_b4 = orig_ask


def test_monotonic_landmark_augment():
    """Test 7：验证 v4.0 单调扩展排序严格锁定前 10 槽零逐出，同时在第 11..14 槽挽回近显式地标目标。"""
    clusters = []
    for i in range(12):
        clusters.append({
            'node_ids': [i],
            'frame_ids': list(range(12 - (i // 2))),
            'pts_aligned': np.zeros((30, 3), dtype=np.float32),
            'bbox': [5.0 + i * 0.5, 5.0, 0.4, 0.5, 0.5, 0.8],
            'mean_score': 0.90 - i * 0.01,
            'n_frames': 12 - (i // 2),
        })
    target_cluster = {
        'node_ids': [99],
        'frame_ids': [0, 1],
        'pts_aligned': np.zeros((30, 3), dtype=np.float32),
        'bbox': [0.0, 0.90, 0.4, 0.5, 0.5, 0.8],
        'mean_score': 0.72,
        'n_frames': 2,
    }
    clusters.append(target_cluster)
    for j in range(2):
        clusters.append({
            'node_ids': [200 + j],
            'frame_ids': [0],
            'pts_aligned': np.zeros((20, 3), dtype=np.float32),
            'bbox': [9.0 + j, 5.0, 0.4, 0.5, 0.5, 0.8],
            'mean_score': 0.50,
            'n_frames': 1,
        })

    counter_anchor = {'counter': [{'bbox': [0.0, 0.0, 0.45, 3.0, 1.0, 0.9], 'n_frames': 6, 'mean_score': 0.9}]}
    base10 = rank_clusters_monotonic_augment(clusters, {}, base_keep=10, max_clusters=10)
    aug14 = rank_clusters_monotonic_augment(clusters, counter_anchor, base_keep=10, max_clusters=14)

    assert [c['node_ids'][0] for c in aug14[:10]] == [c['node_ids'][0] for c in base10], "前 10 槽必须与纯稳健度排序严格一致（零回退）"
    assert len(aug14) == 14
    ids14 = [c['node_ids'][0] for c in aug14]
    assert 99 in ids14[10:14], f"近地标目标 #99 应被第 11..14 扩展槽挽回: {ids14}"
    assert 'rank_score' not in target_cluster, "不得原位修改缓存字典"
    print(f"[Test 7] PASS: 前 10 槽零回退一致，#99 在扩展槽第 {ids14.index(99)+1}/14 位成功挽回")


def test_stage3_diverse_views_and_target_refinement():
    """Test 8：验证 Stage 3 全视角方位分散抽帧与严格 3D 实例锁定多视角补全，拉升半截残框且拒绝对邻近干扰物漂移。"""
    rng = np.random.default_rng(77)
    info = {
        'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 320.0, 'my_color': 240.0,
        'fx_depth': 500.0, 'fy_depth': 500.0, 'mx_depth': 320.0, 'my_depth': 240.0,
        'colorWidth': 640, 'colorHeight': 480,
    }
    axis = np.eye(4, dtype=np.float64)

    # 真实目标椅子：[-0.30..0.30, -0.30..0.30, 0.00..0.80]
    gt_bbox = [0.0, 0.0, 0.4, 0.60, 0.60, 0.80]
    # 初始仅有正面与左边缘的点（IoU ~ 0.41）
    orig_pts = np.vstack([
        np.column_stack([rng.uniform(-0.29, 0.29, 240), np.full(240, -0.29), rng.uniform(0.02, 0.78, 240)]),
        np.column_stack([rng.uniform(-0.29, -0.05, 140), rng.uniform(-0.29, -0.02, 140), rng.uniform(0.02, 0.78, 140)]),
    ]).astype(np.float32)
    orig_bbox, _ = compute_robust_aabb(orig_pts, q_low=0.0, q_high=100.0)
    iou_before = iou_3d(gt_bbox, orig_bbox)
    assert 0.25 <= iou_before < 0.50, f"预期初始半残框 IoU 落在 0.25..0.50: {iou_before:.3f}"

    # 36 个环绕相机视角（绕目标 360 度）
    all_triples = []
    for k in range(36):
        ang = 2.0 * np.pi * k / 36.0
        T = _make_camera_pose([2.0 * np.cos(ang), 2.0 * np.sin(ang), 1.0], [0.0, 0.0, 0.4])
        all_triples.append((f"{k:05d}.jpg", f"{k:05d}.png", T))

    picked, vmeta = select_diverse_target_views(orig_bbox, all_triples, axis, info, k_views=12)
    assert len(picked) == 12
    assert vmeta['azimuth_span_deg'] >= 220.0, f"方位角跨度不足: {vmeta}"

    # 额外视角补全了背面和右侧面 + 1 个紧邻干扰椅子点云（x in [0.60..1.20]，仅 0.30m 间隙）
    extra_pts_list = [
        np.column_stack([rng.uniform(-0.29, 0.29, 240), np.full(240, 0.29), rng.uniform(0.02, 0.78, 240)]),   # 背面
        np.column_stack([np.full(240, 0.29), rng.uniform(-0.29, 0.29, 240), rng.uniform(0.02, 0.78, 240)]),   # 右侧面
        np.column_stack([np.full(240, -0.29), rng.uniform(-0.29, 0.29, 240), rng.uniform(0.02, 0.78, 240)]),  # 左侧面
        np.column_stack([rng.uniform(-0.28, 0.28, 200), rng.uniform(-0.28, 0.28, 200), np.full(200, 0.79)]),  # 顶面
        # 邻近干扰椅子（x in [0.60, 1.20]），绝不应被接受或吞并！
        np.column_stack([rng.uniform(0.60, 1.20, 300), rng.uniform(-0.30, 0.30, 300), rng.uniform(0.02, 0.78, 300)]),
    ]
    ref_bbox, _, rmeta = fuse_and_refine_target_points(
        orig_pts, orig_bbox, extra_pts_list,
        min_ov_orig=0.35, min_vol_ratio=0.55, max_vol_ratio=2.4,
    )
    iou_after = iou_3d(gt_bbox, ref_bbox)
    assert rmeta['refined'] and rmeta['n_accepted'] == 4, f"应仅接受 4 个目标视角并拒绝干扰椅子: {rmeta}"
    assert iou_after >= 0.85, f"Stage 3 精修后 IoU 期望 >=0.85，实际 {iou_after:.3f}"
    print(f"[Test 8] PASS: 方位角跨度={vmeta['azimuth_span_deg']}°, IoU {iou_before:.3f} -> {iou_after:.3f}, 邻近干扰物已拒绝")


def test_e2e_v4_two_pass_and_refine_mock():
    """Test 9：端到端 v4.0 三阶段完整模拟（Stage 1 单调前端 -> Stage 2 两轮广角高清终审 -> Stage 3 多角度精修）。"""
    import tempfile
    from PIL import Image
    import cv2
    import agent.tools.sub_tools as sub_tools
    import e2e_harness_eval as e2e

    info = {
        'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 320.0, 'my_color': 240.0,
        'fx_depth': 500.0, 'fy_depth': 500.0, 'mx_depth': 320.0, 'my_depth': 240.0,
        'colorWidth': 640, 'colorHeight': 480,
    }
    axis = np.eye(4, dtype=np.float64)
    H, W = 480, 640
    rng = np.random.default_rng(19)

    def box_pts(cx, cy, cz, dx, dy, dz, n=320):
        return np.column_stack([
            rng.uniform(cx - dx / 2, cx + dx / 2, n),
            rng.uniform(cy - dy / 2, cy + dy / 2, n),
            rng.uniform(cz - dz / 2, cz + dz / 2, n),
        ])

    objs = {
        'chair_1': ([-1.5, 0.5, 0.4, 0.55, 0.55, 0.8], box_pts(-1.5, 0.5, 0.4, 0.55, 0.55, 0.8)),
        'chair_2': ([ 0.0, 0.5, 0.4, 0.55, 0.55, 0.8], box_pts( 0.0, 0.5, 0.4, 0.55, 0.55, 0.8)),
        'chair_3': ([ 1.3, 0.5, 0.4, 0.55, 0.55, 0.8], box_pts( 1.3, 0.5, 0.4, 0.55, 0.55, 0.8)),
        'table':   ([ 1.3, 1.4, 0.4, 1.20, 0.80, 0.8], box_pts( 1.3, 1.4, 0.4, 1.20, 0.80, 0.8, 500)),
    }

    with tempfile.TemporaryDirectory() as tmp:
        scene = 'scene9998_00'
        s_dir = os.path.join(tmp, 'scannet-dataset', scene)
        f_dir = os.path.join(tmp, 'scannet-frames', scene)
        out_dir = os.path.join(tmp, 'imgs')
        os.makedirs(s_dir, exist_ok=True)
        os.makedirs(f_dir, exist_ok=True)
        with open(os.path.join(s_dir, f'{scene}.txt'), 'w', encoding='utf-8') as f:
            f.write("axisAlignment = " + " ".join(str(x) for x in axis.reshape(-1)) + "\n")
            f.write("colorHeight = 480\ncolorWidth = 640\n")
            f.write("depthHeight = 480\ndepthWidth = 640\n")
            f.write("fx_color = 500\nfy_color = 500\nmx_color = 320\nmy_color = 240\n")
            f.write("fx_depth = 500\nfy_depth = 500\nmx_depth = 320\nmy_depth = 240\n")
            f.write("colorToDepthExtrinsics = " + " ".join(str(x) for x in np.eye(4).reshape(-1)) + "\n")

        frame_objs = {}
        n_frames = 30
        for fi in range(n_frames):
            cam_x = -2.2 + 4.0 * fi / float(n_frames - 1)
            T = _make_camera_pose([cam_x, -2.5, 1.2], [cam_x, 0.7, 0.4])
            stem = f'{fi:05d}'
            np.savetxt(os.path.join(f_dir, f'{stem}.txt'), T, fmt='%.6f')
            Image.new('RGB', (W, H), (135, 135, 140)).save(os.path.join(f_dir, f'{stem}.jpg'))
            depth_mm = np.full((H, W), 4000, dtype=np.uint16)
            vis_map = {}
            for name, (_, pts) in objs.items():
                ph = np.hstack([pts, np.ones((len(pts), 1))])
                pd = (np.linalg.inv(T) @ ph.T).T[:, :3]
                zd = pd[:, 2]
                ok = zd > 0.1
                uc = np.round(pd[ok, 0] * 500.0 / zd[ok] + 320.0).astype(int)
                vc = np.round(pd[ok, 1] * 500.0 / zd[ok] + 240.0).astype(int)
                z_ok = zd[ok]
                in_img = (uc >= 2) & (uc < W - 2) & (vc >= 2) & (vc < H - 2)
                if in_img.sum() < 40:
                    continue
                m = np.zeros((H, W), dtype=bool)
                for px, py, pz in zip(uc[in_img], vc[in_img], z_ok[in_img]):
                    m[py - 2:py + 3, px - 2:px + 3] = True
                    cur_mm = int(round(pz * 1000.0))
                    depth_mm[py - 2:py + 3, px - 2:px + 3] = np.minimum(
                        depth_mm[py - 2:py + 3, px - 2:px + 3], cur_mm
                    )
                vis_map[name] = m
            cv2.imwrite(os.path.join(f_dir, f'{stem}.png'), depth_mm)
            frame_objs[stem] = vis_map

        class _V4DummyClient:
            def __init__(self):
                self.calls = 0

            def response(self, msgs):
                self.calls += 1
                sys_txt = str(msgs[0]['content'][0]['text'])
                if 'Extract the main target' in sys_txt:
                    return '{"target_class": "chair", "anchors": ["table"]}'
                if 'screener' in sys_txt:
                    return '{"top_candidates": [2, 1, 3], "pick": 2, "confidence": "medium", "reason": "need zoomed check"}'
                if 'high-precision 3D visual grounding judge' in sys_txt:
                    return '{"pick": 1, "reason": "chair #1 verified"}'
                return '{"pick": 1, "reason": "fallback"}'

        orig_open = Image.open
        orig_convert = Image.Image.convert
        orig_resize = Image.Image.resize
        orig_seg = sub_tools.segment_mask
        orig_seg_b = sub_tools.segment_mask_batch
        img_id_to_stem = {}

        def tracked_open(fp, *args, **kwargs):
            im = orig_open(fp, *args, **kwargs)
            stem = os.path.splitext(os.path.basename(str(fp)))[0]
            im._mock_stem = stem
            img_id_to_stem[id(im)] = stem
            return im

        def tracked_convert(self, *args, **kwargs):
            out = orig_convert(self, *args, **kwargs)
            stem = getattr(self, '_mock_stem', None) or img_id_to_stem.get(id(self))
            if stem:
                out._mock_stem = stem
                img_id_to_stem[id(out)] = stem
            return out

        def tracked_resize(self, *args, **kwargs):
            out = orig_resize(self, *args, **kwargs)
            stem = getattr(self, '_mock_stem', None) or img_id_to_stem.get(id(self))
            if stem:
                out._mock_stem = stem
                img_id_to_stem[id(out)] = stem
            return out

        def mock_seg(proc, model, raw_image, prompt, threshold=0.5):
            stem = getattr(raw_image, '_mock_stem', None) or img_id_to_stem.get(id(raw_image))
            vis = frame_objs.get(stem, {})
            w_t, h_t = raw_image.size
            sel_names = sorted(k for k in vis if (k.startswith('chair') if 'chair' in prompt else k == prompt))
            if not sel_names:
                return None, {'masks': np.zeros((0, h_t, w_t), dtype=np.float32), 'scores': np.zeros((0,), dtype=np.float32)}
            ms, scs = [], []
            for nm in sel_names:
                m = vis[nm]
                if (w_t, h_t) != (W, H):
                    m = cv2.resize(m.astype(np.uint8), (w_t, h_t), interpolation=cv2.INTER_NEAREST) > 0
                ms.append(m.astype(np.float32))
                scs.append(0.92 if nm == 'chair_1' else 0.86)
            arr = np.stack(ms, axis=0)
            return arr, {'masks': arr, 'scores': np.array(scs, dtype=np.float32)}

        try:
            Image.open = tracked_open
            Image.Image.convert = tracked_convert
            Image.Image.resize = tracked_resize
            sub_tools.segment_mask = mock_seg
            sub_tools.segment_mask_batch = lambda proc, model, imgs, prompts, thresh: ([mock_seg(proc, model, im, prompts[0], thresh)[0] for im in imgs], [mock_seg(proc, model, im, prompts[0], thresh)[1] for im in imgs])

            dc = _V4DummyClient()
            sc_cache = {}
            rec = e2e.run_single_query_e2e(
                0, scene, 'the middle chair next to the table', objs['chair_2'][0],
                None, None, dc,
                os.path.join(tmp, 'scannet-dataset'), os.path.join(tmp, 'scannet-frames'), out_dir,
                sc_cache, k_frames=24, base_keep=10, max_clusters=14,
                coarse_frames=0, fallback_coarse_frames=0,
                use_two_pass=True, use_target_refine=True, refine_views=8,
                refine_max_orig_frames=99, core_max_orig_frames=99,
            )
            assert rec['two_pass_used'] is True, f"应触发 Pass 2 广角高清终审: {rec}"
            assert rec['tiebreak_used'] is True, f"Pass 1 (#2) 与 Pass 2 (#1) 分歧应触发 1v1 加赛: {rec}"
            assert rec['finalists'] == [2, 1, 3], f"finalists 不匹配: {rec}"
            assert rec['pick'] == 1, f"Pass 2 终审应选出 #1: {rec}"
            assert rec['refine_views_used'] >= 4 and rec['refine_accepted'] >= 2, f"Stage 3 精修未生效: {rec}"
            assert rec['pred_iou'] >= 0.75, f"最终预测 IoU 过低: {rec}"
            assert os.path.exists(os.path.join(out_dir, 'e2e_q000_wctx.jpg'))
            assert os.path.exists(os.path.join(out_dir, 'e2e_q000_fbv.jpg'))
            print(f"[Test 9] PASS: E2E v4.0 三阶段全流程通过 (two_pass={rec['two_pass_used']}, refine={rec['refine_applied']}, views={rec['refine_accepted']}/{rec['refine_views_used']}, pred_iou={rec['pred_iou']:.3f})")
        finally:
            Image.open = orig_open
            Image.Image.convert = orig_convert
            Image.Image.resize = orig_resize
            sub_tools.segment_mask = orig_seg
            sub_tools.segment_mask_batch = orig_seg_b


def test_v5_core_projection_and_local_floor_grounding():
    """Test 10：验证 v5.0 Pillar 1（表面核心提取 + 垂直腿部子连通域保留且拒绝侧向邻居重建 + 阶梯高台保护的局部地面物理接地）。"""
    rng = np.random.default_rng(2026)
    # 1) 核心重建测试：桌椅仅有桌面半边，后续锁定视角补全了四条桌腿（垂直断开 0.25m）以及侧向 0.45m 处一把独立椅子
    gt_table = [0.0, 0.0, 0.40, 0.80, 0.80, 0.80]
    top_part = np.column_stack([rng.uniform(-0.38, 0.22, 260), rng.uniform(-0.38, 0.22, 260), rng.uniform(0.65, 0.79, 260)]).astype(np.float32)
    orig_bbox, _ = compute_robust_aabb(top_part, q_low=0.0, q_high=100.0)
    core_pts = extract_core_seed_points(top_part, orig_bbox, max_pts=32)
    assert len(core_pts) >= 16 and len(core_pts) <= 33

    # 3 个已通过 2D 核心锁定筛选出的视角点云：包含完整桌面 + 与桌面垂向断开 0.25m 的四条桌腿（z=0.02..0.45）
    full_top = np.column_stack([rng.uniform(-0.39, 0.39, 450), rng.uniform(-0.39, 0.39, 450), rng.uniform(0.70, 0.79, 450)]).astype(np.float32)
    legs = []
    for lx in (-0.35, 0.35):
        for ly in (-0.35, 0.35):
            legs.append(np.column_stack([rng.uniform(lx - 0.03, lx + 0.03, 90), rng.uniform(ly - 0.03, ly + 0.03, 90), rng.uniform(0.01, 0.45, 90)]))
    legs_pts = np.vstack(legs).astype(np.float32)
    # 侧向 0.45m 外有一个分离干扰物，不应被吸进主簇
    side_distractor = np.column_stack([rng.uniform(0.85, 1.35, 260), rng.uniform(-0.30, 0.30, 260), rng.uniform(0.05, 0.75, 260)]).astype(np.float32)
    view1 = np.vstack([full_top, legs_pts])
    view2 = np.vstack([full_top, legs_pts, side_distractor])
    view3 = full_top.copy()

    iou_orig = iou_3d(gt_table, orig_bbox)
    assert iou_orig < 0.20
    rec_box, _, rmeta = reconstruct_core_locked_point_cloud(top_part, orig_bbox, [view1, view2, view3], min_views=3)
    iou_rec = iou_3d(gt_table, rec_box)
    assert rmeta['refined'] is True and iou_rec >= 0.85, f"垂直腿部重建失败或误吞侧向邻居: iou={iou_rec:.3f}, meta={rmeta}"

    # 2) 局部 RGB-D 地面物理接地测试：Case A 平地上仅检出桌面的悬空框 -> 接地拉升
    flat_floor = np.column_stack([rng.uniform(-1.5, 1.5, 900), rng.uniform(-1.5, 1.5, 900), rng.uniform(-0.01, 0.01, 900)])
    top_only_box = [0.0, 0.0, 0.72, 0.78, 0.78, 0.14]  # z0=0.65, z1=0.79
    iou_float = iou_3d(gt_table, top_only_box)
    g_box, g_meta = ground_bbox_to_local_floor(top_only_box, 'table', flat_floor)
    iou_g = iou_3d(gt_table, g_box)
    assert g_meta['grounded'] is True and iou_float < 0.25 and iou_g >= 0.85, f"平地局部接地失败: {iou_g:.3f}, {g_meta}"

    # Case B 高台/阶梯房间保护：物体下方紧贴高台平面，绝不错误拉低到远端低地面
    stepped_scene = np.vstack([
        np.column_stack([rng.uniform(-1.5, -0.5, 400), rng.uniform(-1.5, 1.5, 400), rng.uniform(-0.01, 0.01, 400)]),
        np.column_stack([rng.uniform(-0.45, 0.45, 500), rng.uniform(-0.45, 0.45, 500), rng.uniform(0.58, 0.62, 500)]),
    ])
    platform_chair = [0.0, 0.0, 0.86, 0.55, 0.55, 0.48]  # z0=0.62, 紧贴高台
    p_box, p_meta = ground_bbox_to_local_floor(platform_chair, 'chair', stepped_scene)
    assert p_meta['grounded'] is False and np.allclose(p_box, platform_chair, atol=1e-4), f"高台保护失效: {p_meta}"
    print(f"[Test 10] PASS: 核心重建+腿部保留 IoU {iou_orig:.3f}->{iou_rec:.3f} | 局部接地 {iou_float:.3f}->{iou_g:.3f} | 高台零误伤")


def test_v5_active_visual_rescue_mock():
    """Test 11：验证 v5.0 Pillar 2 主动视觉救援闭环（前端 miss 或后端 mismatch -> 16 宫格搜帧 -> 清晰框选 -> Pillar 1 核心补全救援）。"""
    import tempfile
    from PIL import Image
    import cv2
    import agent.tools.sub_tools as sub_tools
    import e2e_harness_eval as e2e

    axis = np.eye(4, dtype=np.float64)
    H, W = 480, 640
    rng = np.random.default_rng(505)
    gt_pillow = [0.0, 0.5, 0.55, 0.50, 0.50, 0.40]
    pillow_pts = np.column_stack([
        rng.uniform(-0.24, 0.24, 320),
        rng.uniform(0.26, 0.74, 320),
        rng.uniform(0.36, 0.74, 320),
    ])
    distractor_pts = np.column_stack([
        rng.uniform(1.0, 1.5, 300),
        rng.uniform(0.2, 0.8, 300),
        rng.uniform(0.2, 0.8, 300),
    ])

    with tempfile.TemporaryDirectory() as tmp:
        scene = 'scene9995_00'
        s_dir = os.path.join(tmp, 'scannet-dataset', scene)
        f_dir = os.path.join(tmp, 'scannet-frames', scene)
        out_dir = os.path.join(tmp, 'imgs')
        os.makedirs(s_dir, exist_ok=True)
        os.makedirs(f_dir, exist_ok=True)
        with open(os.path.join(s_dir, f'{scene}.txt'), 'w', encoding='utf-8') as f:
            f.write("axisAlignment = " + " ".join(str(x) for x in axis.reshape(-1)) + "\n")
            f.write("colorHeight = 480\ncolorWidth = 640\n")
            f.write("depthHeight = 480\ndepthWidth = 640\n")
            f.write("fx_color = 500\nfy_color = 500\nmx_color = 320\nmy_color = 240\n")
            f.write("fx_depth = 500\nfy_depth = 500\nmx_depth = 320\nmy_depth = 240\n")
            f.write("colorToDepthExtrinsics = " + " ".join(str(x) for x in np.eye(4).reshape(-1)) + "\n")

        frame_objs = {}
        n_frames = 20
        for fi in range(n_frames):
            cam_x = -1.2 + 2.4 * fi / float(n_frames - 1)
            T = _make_camera_pose([cam_x, -2.0, 1.1], [0.2, 0.5, 0.5])
            stem = f'{fi:05d}'
            np.savetxt(os.path.join(f_dir, f'{stem}.txt'), T, fmt='%.6f')
            Image.new('RGB', (W, H), (140, 140, 140)).save(os.path.join(f_dir, f'{stem}.jpg'))
            depth_mm = np.full((H, W), 4000, dtype=np.uint16)
            vis_map = {}
            for name, pts in (('pillow_target', pillow_pts), ('wrong_obj', distractor_pts)):
                ph = np.hstack([pts, np.ones((len(pts), 1))])
                pd = (np.linalg.inv(T) @ ph.T).T[:, :3]
                zd = pd[:, 2]
                ok = zd > 0.1
                uc = np.round(pd[ok, 0] * 500.0 / zd[ok] + 320.0).astype(int)
                vc = np.round(pd[ok, 1] * 500.0 / zd[ok] + 240.0).astype(int)
                z_ok = zd[ok]
                in_img = (uc >= 3) & (uc < W - 3) & (vc >= 3) & (vc < H - 3)
                if in_img.sum() < 40:
                    continue
                m = np.zeros((H, W), dtype=bool)
                for px, py, pz in zip(uc[in_img], vc[in_img], z_ok[in_img]):
                    m[py - 2:py + 3, px - 2:px + 3] = True
                    cur_mm = int(round(pz * 1000.0))
                    depth_mm[py - 2:py + 3, px - 2:px + 3] = np.minimum(depth_mm[py - 2:py + 3, px - 2:px + 3], cur_mm)
                vis_map[name] = m
            cv2.imwrite(os.path.join(f_dir, f'{stem}.png'), depth_mm)
            frame_objs[stem] = vis_map

        class _V5RescueDummyClient:
            def response(self, msgs):
                sys_txt = str(msgs[0]['content'][0]['text'])
                if 'Extract the main target' in sys_txt:
                    # 刻意错解析成 wrong_obj，触发后续 mismatch + 主动视觉救援
                    return '{"target_class": "lamp", "alt_target_class": "", "anchors": ["bed"]}'
                if 'screener' in sys_txt:
                    return '{"top_candidates": [1, 2], "pick": 1, "confidence": "medium", "reason": "uncertain"}'
                if 'quality-control verifier' in sys_txt or 'verifying whether the SINGLE' in sys_txt or 'high-precision 3D visual grounding judge' in sys_txt:
                    return '{"pick": 1, "match_quality": "mismatch", "reason": "candidate does not match pink pillow"}'
                if 'Contact Sheet' in sys_txt:
                    return '{"frames": [8], "seg_prompt": "pillow", "reason": "pink pillow visible in F8"}'
                if 'single full-resolution RGB view' in sys_txt:
                    return '{"pick": 1, "reason": "box #1 is the pink pillow"}'
                return '{"pick": 1, "reason": "fallback"}'

        orig_open = Image.open
        orig_convert = Image.Image.convert
        orig_resize = Image.Image.resize
        orig_seg = sub_tools.segment_mask
        orig_seg_b = sub_tools.segment_mask_batch
        img_id_to_stem = {}

        def tracked_open(fp, *args, **kwargs):
            im = orig_open(fp, *args, **kwargs)
            stem = os.path.splitext(os.path.basename(str(fp)))[0]
            im._mock_stem = stem
            img_id_to_stem[id(im)] = stem
            return im

        def tracked_convert(self, *args, **kwargs):
            out = orig_convert(self, *args, **kwargs)
            stem = getattr(self, '_mock_stem', None) or img_id_to_stem.get(id(self))
            if stem:
                out._mock_stem = stem
                img_id_to_stem[id(out)] = stem
            return out

        def tracked_resize(self, *args, **kwargs):
            out = orig_resize(self, *args, **kwargs)
            stem = getattr(self, '_mock_stem', None) or img_id_to_stem.get(id(self))
            if stem:
                out._mock_stem = stem
                img_id_to_stem[id(out)] = stem
            return out

        def mock_seg(proc, model, raw_image, prompt, threshold=0.5):
            stem = getattr(raw_image, '_mock_stem', None) or img_id_to_stem.get(id(raw_image))
            vis = frame_objs.get(stem, {})
            w_t, h_t = raw_image.size
            if 'pillow' in prompt and 'pillow_target' in vis:
                arr = vis['pillow_target'][None, ...].astype(np.float32)
                return arr, {'masks': arr, 'scores': np.array([0.92], dtype=np.float32)}
            if ('lamp' in prompt or 'wrong' in prompt) and 'wrong_obj' in vis:
                arr = vis['wrong_obj'][None, ...].astype(np.float32)
                return arr, {'masks': arr, 'scores': np.array([0.80], dtype=np.float32)}
            return None, {'masks': np.zeros((0, h_t, w_t), dtype=np.float32), 'scores': np.zeros((0,), dtype=np.float32)}

        try:
            Image.open = tracked_open
            Image.Image.convert = tracked_convert
            Image.Image.resize = tracked_resize
            sub_tools.segment_mask = mock_seg
            sub_tools.segment_mask_batch = lambda proc, model, imgs, prompts, thresh: ([mock_seg(proc, model, im, prompts[0], thresh)[0] for im in imgs], [mock_seg(proc, model, im, prompts[0], thresh)[1] for im in imgs])

            rec = e2e.run_single_query_e2e(
                0, scene, 'the pink pillow on the bed', gt_pillow,
                None, None, _V5RescueDummyClient(),
                os.path.join(tmp, 'scannet-dataset'), os.path.join(tmp, 'scannet-frames'), out_dir,
                {}, k_frames=16, base_keep=10, max_clusters=14,
                coarse_frames=0, fallback_coarse_frames=0,
                use_two_pass=True, use_target_refine=True,
                use_core_complete=True, core_views=12, use_floor_grounding=False, use_active_rescue=True,
            )
            assert rec['rescue_triggered'] is True and rec['rescue_succeeded'] is True, f"主动救援未成功触发: {rec}"
            assert rec['rescue_prompt'] == 'pillow', f"救援名词异常: {rec}"
            assert rec['pred_iou'] >= 0.75, f"救援后 IoU 过低: {rec}"
            assert os.path.exists(os.path.join(out_dir, 'e2e_q000_cs.jpg'))
            assert os.path.exists(os.path.join(out_dir, 'e2e_q000_rbox0.jpg'))
            print(f"[Test 11] PASS: v5.0 主动视觉救援闭环通过 (prompt={rec['rescue_prompt']}, views={rec['refine_accepted']}/{rec['refine_views_used']}, pred_iou={rec['pred_iou']:.3f})")
        finally:
            Image.open = orig_open
            Image.Image.convert = orig_convert
            Image.Image.resize = orig_resize
            sub_tools.segment_mask = orig_seg
            sub_tools.segment_mask_batch = orig_seg_b


if __name__ == '__main__':
    test_cross_view_non_overlapping_and_sibling_separation()
    test_real_rgbd_fusion_bev()
    test_robust_quantile_aabb_against_depth_flyers()
    test_coarse_to_fine_viewpoint_sampling()
    test_landmark_guided_candidate_ranking()
    test_e2e_v3_orchestration_mock()
    test_monotonic_landmark_augment()
    test_stage3_diverse_views_and_target_refinement()
    test_e2e_v4_two_pass_and_refine_mock()
    test_v5_core_projection_and_local_floor_grounding()
    test_v5_active_visual_rescue_mock()
    print("ALL_VIEW_CONSENSUS_TESTS_PASSED")
