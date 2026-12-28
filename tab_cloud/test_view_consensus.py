# -*- coding: utf-8 -*-
"""视角共识 3D 实例聚类（view_consensus.py）与纯 RGB-D BEV 融合本地测试套件"""
import glob
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'TAB-Agent'))
sys.path.insert(0, os.path.join(ROOT, 'tab_cloud'))
sys.path.insert(0, ROOT)

from our_method.view_consensus import (  # noqa: E402
    _clean_instance_points,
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
from e2e_harness_eval import (  # noqa: E402
    _derive_fallback_target_cls,
    _normalize_target_cls,
    iou_3d,
    parse_query_targets,
    render_candidate_gallery,
    render_finalist_wide_context,
    select_monotonic_with_m2,
)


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
    from our_method.view_consensus import _clean_instance_points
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
                use_core_complete=True, core_views=12, use_floor_grounding=False,
                use_active_rescue=True, use_verifier_rescue=True,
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


def test_p0_p1_protocol_and_bev_counterexamples():
    """Test 12：验证 BBox 边界精度/NaN 拦截、Heading-Up 外参/俯仰/空点云/全词地标过滤以及无 GT 解耦推理。"""
    import tempfile
    from PIL import Image
    import agent.tools.sub_tools as sub_tools
    import e2e_harness_eval as e2e
    from gt_b4_harness import compute_heading_basis, render_heading_bev, build_spatial_table

    # 1) BBox 合法性与精确 IoU 阈值区分
    assert e2e.iou_3d([0, 0, 0, float('nan'), 1, 1], [0, 0, 0, 1, 1, 1]) == 0.0
    assert e2e.iou_3d([0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 1, 1]) == 0.0
    assert e2e.iou_3d([0, 0, 0, 1, -0.5, 1], [0, 0, 0, 1, 1, 1]) == 0.0
    assert e2e.iou_3d([0, 0, 0, 1, float('inf'), 1], [0, 0, 0, 1, 1, 1]) == 0.0
    box_lo = [0, 0, 0, 0.49996, 1.0, 1.0]
    box_hi = [0, 0, 0, 0.50000, 1.0, 1.0]
    gt_u = [0, 0, 0, 1.0, 1.0, 1.0]
    assert e2e.iou_3d(gt_u, box_lo) < 0.5 and e2e.iou_3d(gt_u, box_hi) >= 0.5

    # 2) compute_heading_basis: yaw 0/90/180、非单位 T_c2d 外参、近竖直俯拍兜底
    axis = np.eye(4, dtype=np.float64)
    T_y0 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 1.5], [0, 0, 0, 1]], dtype=np.float64)
    _, f0, r0 = compute_heading_basis(T_y0, axis)
    assert np.allclose(f0, [0.0, 1.0], atol=1e-5) and np.allclose(r0, [1.0, 0.0], atol=1e-5)

    T_y90 = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.5], [0, 0, 0, 1]], dtype=np.float64)
    _, f90, r90 = compute_heading_basis(T_y90, axis)
    assert np.allclose(f90, [1.0, 0.0], atol=1e-5) and np.allclose(r90, [0.0, -1.0], atol=1e-5)

    T_c2d_rot90 = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    _, fc, _ = compute_heading_basis(T_y0, axis, info={'colorToDepthExtrinsics': T_c2d_rot90.reshape(-1).tolist()})
    assert np.allclose(fc, [1.0, 0.0], atol=1e-5), f"T_c2d 对齐未生效: {fc}"

    T_vert = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 2.0], [0, 0, 0, 1]], dtype=np.float64)
    _, fv, rv = compute_heading_basis(T_vert, axis)
    assert np.allclose(fv, [0.0, 1.0], atol=1e-5) and np.allclose(rv, [1.0, 0.0], atol=1e-5)

    # 3) 空点云防护与 coffee table 不过滤 coffee maker 地标
    inst_demo = {
        1: {'label': 'coffee table', 'pts_aligned': np.array([[0.0, 1.0, 0.3], [0.4, 1.2, 0.6]], dtype=np.float32)},
        100: {'label': 'coffee maker', 'pts_aligned': np.array([[0.1, 1.1, 0.7], [0.2, 1.2, 0.9]], dtype=np.float32)},
        101: {'label': 'door', 'pts_aligned': np.array([[50.0, 50.0, 0.5], [51.0, 51.0, 1.5]], dtype=np.float32)},
    }
    im_empty = render_heading_bev(np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), inst_demo, [1], 'coffee table', T_y0, axis, size=256)
    assert im_empty.size == (256, 256)
    tbl = build_spatial_table(np.zeros((0, 3), dtype=np.float32), inst_demo, [1], 'coffee table', T_y0, axis)
    assert 'coffee maker' in tbl, f"完整类别匹配失败，误删 coffee maker: {tbl}"

    # 4) gt_bbox=None 无 GT 严格解耦推理
    H, W = 480, 640
    rng = np.random.default_rng(120)
    chair_pts = np.column_stack([rng.uniform(-0.25, 0.25, 180), rng.uniform(0.3, 0.8, 180), rng.uniform(0.1, 0.7, 180)])
    with tempfile.TemporaryDirectory() as tmp:
        scene = 'scene9991_00'
        s_dir = os.path.join(tmp, 'scannet-dataset', scene)
        f_dir = os.path.join(tmp, 'scannet-frames', scene)
        out_dir = os.path.join(tmp, 'imgs')
        os.makedirs(s_dir, exist_ok=True)
        os.makedirs(f_dir, exist_ok=True)
        with open(os.path.join(s_dir, f'{scene}.txt'), 'w', encoding='utf-8') as f:
            f.write("axisAlignment = " + " ".join(str(x) for x in axis.reshape(-1)) + "\n")
            f.write("colorHeight = 480\ncolorWidth = 640\ndepthHeight = 480\ndepthWidth = 640\n")
            f.write("fx_color = 500\nfy_color = 500\nmx_color = 320\nmy_color = 240\n")
            f.write("fx_depth = 500\nfy_depth = 500\nmx_depth = 320\nmy_depth = 240\n")
        frame_masks = {}
        for fi in range(8):
            T = _make_camera_pose([-0.6 + 1.2 * fi / 7.0, -1.5, 1.0], [0.0, 0.55, 0.4])
            stem = f'{fi:05d}'
            np.savetxt(os.path.join(f_dir, f'{stem}.txt'), T, fmt='%.6f')
            Image.new('RGB', (W, H), (120, 120, 120)).save(os.path.join(f_dir, f'{stem}.jpg'))
            dep = np.full((H, W), 4000, dtype=np.uint16)
            ph = np.hstack([chair_pts, np.ones((len(chair_pts), 1))])
            pd = (np.linalg.inv(T) @ ph.T).T[:, :3]
            uc = np.round(pd[:, 0] * 500.0 / pd[:, 2] + 320.0).astype(int)
            vc = np.round(pd[:, 1] * 500.0 / pd[:, 2] + 240.0).astype(int)
            m = np.zeros((H, W), dtype=bool)
            for px, py, pz in zip(uc, vc, pd[:, 2]):
                if 2 <= px < W - 2 and 2 <= py < H - 2:
                    m[py - 2:py + 3, px - 2:px + 3] = True
                    dep[py - 2:py + 3, px - 2:px + 3] = int(round(pz * 1000.0))
            Image.fromarray(dep).save(os.path.join(f_dir, f'{stem}.png'))
            frame_masks[stem] = m

        class _NoGtClient:
            def response(self, msgs):
                stxt = str(msgs[0]['content'][0]['text'])
                if 'Extract the main target' in stxt:
                    return '{"target_class": "chair", "alt_target_class": "", "anchors": []}'
                return '{"pick": 1, "reason": "single"}'

        orig_open, orig_conv, orig_res = Image.open, Image.Image.convert, Image.Image.resize
        orig_seg, orig_seg_b = sub_tools.segment_mask, sub_tools.segment_mask_batch
        id2stem = {}

        def _open(fp, *a, **k):
            im = orig_open(fp, *a, **k)
            st = os.path.splitext(os.path.basename(str(fp)))[0]
            im._ms = st; id2stem[id(im)] = st
            return im

        def _conv(self, *a, **k):
            o = orig_conv(self, *a, **k)
            st = getattr(self, '_ms', None) or id2stem.get(id(self))
            if st: o._ms = st; id2stem[id(o)] = st
            return o

        def _res(self, *a, **k):
            o = orig_res(self, *a, **k)
            st = getattr(self, '_ms', None) or id2stem.get(id(self))
            if st: o._ms = st; id2stem[id(o)] = st
            return o

        def _seg(proc, model, raw_image, prompt, threshold=0.5):
            st = getattr(raw_image, '_ms', None) or id2stem.get(id(raw_image))
            if 'chair' in prompt and st in frame_masks:
                arr = frame_masks[st][None, ...].astype(np.float32)
                return arr, {'masks': arr, 'scores': np.array([0.9], dtype=np.float32)}
            return None, {'masks': np.zeros((0, H, W), dtype=np.float32), 'scores': np.zeros((0,), dtype=np.float32)}

        try:
            Image.open, Image.Image.convert, Image.Image.resize = _open, _conv, _res
            sub_tools.segment_mask = _seg
            sub_tools.segment_mask_batch = lambda p, m, ims, prs, th: ([_seg(p, m, im, prs[0], th)[0] for im in ims], [_seg(p, m, im, prs[0], th)[1] for im in ims])
            rec = e2e.run_single_query_e2e(
                0, scene, 'the chair', None,
                None, None, _NoGtClient(),
                os.path.join(tmp, 'scannet-dataset'), os.path.join(tmp, 'scannet-frames'), out_dir,
                {}, k_frames=8, coarse_frames=0, fallback_coarse_frames=0,
                use_target_refine=False, use_active_rescue=False,
            )
            assert rec['status'] == 'ok' and e2e.is_valid_bbox(rec['pred_bbox'])
            assert rec['pred_iou'] is None and rec['oracle_iou'] is None and rec['pred_iou_raw'] is None
        finally:
            Image.open, Image.Image.convert, Image.Image.resize = orig_open, orig_conv, orig_res
            sub_tools.segment_mask, sub_tools.segment_mask_batch = orig_seg, orig_seg_b

    print("[Test 12] PASS: P0/P1 边界精度/外参/俯仰/全词地标/无GT推理反例全部通过")


def test_m1_strict_vc_and_m2_frozen_expansion():
    """Test 13：验证 M1 双侧深度表面一致性、防链式桥接 complete-link，以及 M2 互补视角帧选择。"""
    from our_method.view_consensus import (
        project_aligned_to_frame,
        cluster_masks_view_consensus,
        select_complementary_expansion_frames,
    )

    info = {
        'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 320.0, 'my_color': 240.0,
        'fx_depth': 500.0, 'fy_depth': 500.0, 'mx_depth': 320.0, 'my_depth': 240.0,
        'colorWidth': 640, 'colorHeight': 480,
    }
    axis = np.eye(4, dtype=np.float64)
    T_id = np.eye(4, dtype=np.float64)

    # M1a: 双侧深度拒绝 0.8m 飘浮误检投到 2.3m 墙体，且拒绝缺深度 0.0m；仅接受 |z - 2.3| <= 0.15
    pts_test = np.array([[0.0, 0.0, 0.8], [0.0, 0.0, 2.3]], dtype=np.float32)
    dep_wall = np.full((480, 640), 2.3, dtype=np.float32)
    _, _, vis_old = project_aligned_to_frame(pts_test, T_id, axis, info, depth_m=dep_wall, z_tol=0.15, two_sided_depth=False)
    _, _, vis_new = project_aligned_to_frame(pts_test, T_id, axis, info, depth_m=dep_wall, z_tol=0.15, two_sided_depth=True)
    assert vis_old.tolist() == [True, True] and vis_new.tolist() == [False, True], f"双侧深度一致性失败: {vis_new}"
    dep_miss = np.zeros((480, 640), dtype=np.float32)
    _, _, vis_miss = project_aligned_to_frame(pts_test, T_id, axis, info, depth_m=dep_miss, z_tol=0.15, two_sided_depth=True)
    assert vis_miss.tolist() == [False, False], "缺失深度未在严格模式下拒绝"

    # M1b: A-B、B-C 共视一致，但 A 与 C 间距 > 0.45m (gap > 0.45m -> cv=0)；average 会链式合并成 1 簇，complete 必须严守 >=2 簇
    def _mk_cam(pos_y):
        T = np.eye(4, dtype=np.float64)
        T[1, 3] = pos_y
        return T

    rng = np.random.default_rng(77)
    pts_A = np.column_stack([rng.uniform(-0.75, -0.55, 80), rng.uniform(-0.1, 0.1, 80), rng.uniform(2.0, 2.2, 80)])
    pts_B = np.column_stack([rng.uniform(-0.20, 0.20, 80), rng.uniform(-0.1, 0.1, 80), rng.uniform(2.0, 2.2, 80)])
    pts_C = np.column_stack([rng.uniform(0.55, 0.75, 80), rng.uniform(-0.1, 0.1, 80), rng.uniform(2.0, 2.2, 80)])

    frames_meta = []
    for fi in range(6):
        lmap = np.full((480, 640), -1, dtype=np.int32)
        dep_f = np.full((480, 640), 2.1, dtype=np.float32)
        T_f = _mk_cam(0.0)
        # 所有 6 帧都用大前景掩码覆盖整个 [-0.8..0.8] 区域，使 A-B 与 B-C 在非本帧均有 100% VC
        lmap[180:300, 120:520] = 0
        frames_meta.append({'T_d2w': T_f, 'label_map': lmap, 'depth_m': dep_f})

    mask_nodes = [
        {'frame_idx': 0, 'local_id': 0, 'pts': pts_A, 'score': 0.9},
        {'frame_idx': 1, 'local_id': 0, 'pts': pts_B, 'score': 0.9},
        {'frame_idx': 2, 'local_id': 0, 'pts': pts_C, 'score': 0.9},
    ]
    cl_avg = cluster_masks_view_consensus(mask_nodes, frames_meta, axis, info, tau_vc=0.55, min_covis=2, linkage='average')
    cl_cmp = cluster_masks_view_consensus(mask_nodes, frames_meta, axis, info, tau_vc=0.55, min_covis=2, linkage='complete')
    assert len(cl_avg) == 1, f"对照组 average 应链式合成 1 簇: {len(cl_avg)}"
    assert len(cl_cmp) >= 2, f"M1 complete-link 未阻止 A-B-C 链式桥接: {len(cl_cmp)}"

    # M2: 互补视角筛选应跳过近重复位姿，优先挑出盲区反面视角
    triples = []
    # f0: base 已选 (-2, 0), fwd=(1,0)
    # f1: 近重复 (-2.01, 0.01), fwd=(1,0) -> 应跳过
    # f2: 中等移动 (0, 2), fwd=(0,-1)
    # f3: 最远互补盲区 (2, 0), fwd=(-1,0) -> 应排最前入选
    for pos, tgt in (([-2, 0, 1], [0, 0, 1]), ([-2.01, 0.01, 1], [0, 0, 1]), ([0, 2, 1], [0, 0, 1]), ([2, 0, 1], [0, 0, 1])):
        triples.append(('x.jpg', 'x.png', _make_camera_pose(pos, tgt)))
    extra = select_complementary_expansion_frames(triples, [0], axis, k_extra=2, min_pos_gap=0.15, max_cos_dup=0.96)
    assert extra == [2, 3], f"M2 互补视角挑选错误 (含近重复帧 1): {extra}"
    print("[Test 13] PASS: M1 双侧深度/防链式 complete-link + M2 互补视角帧选择全部通过")


def test_14_gentle_clean_and_leg_preservation():
    """验证 clean_mode='gentle' 在剔除远距噪点团的同时完整保留椅腿/底座，'strict' 保持原向后兼容行为。"""
    rng = np.random.default_rng(101)
    # 1. 主体座面+靠背 (~600 pts): x,y in [-0.25, 0.25], z in [0.45, 0.90]
    seat = np.column_stack([
        rng.uniform(-0.25, 0.25, 600),
        rng.uniform(-0.25, 0.25, 600),
        rng.uniform(0.45, 0.90, 600),
    ])
    # 2. 椅腿/底座 (~120 pts): x,y in [-0.20, 0.20], z in [0.02, 0.28] (与座面 z 相差 0.17m，strict 单个连通域 eps=0.10 会丢弃)
    legs = np.column_stack([
        rng.uniform(-0.20, 0.20, 120),
        rng.uniform(-0.20, 0.20, 120),
        rng.uniform(0.02, 0.28, 120),
    ])
    # 3. 远距背景漂浮噪点 (~60 pts): x in [0.95, 1.15] (距主体 x=0.25 达 0.70m > 0.25m)
    noise = np.column_stack([
        rng.uniform(0.95, 1.15, 60),
        rng.uniform(-0.10, 0.10, 60),
        rng.uniform(0.45, 0.65, 60),
    ])
    pts = np.vstack([seat, legs, noise]).astype(np.float32)

    pts_strict = _clean_instance_points(pts, clean_mode='strict')
    pts_gentle = _clean_instance_points(pts, clean_mode='gentle')

    strict_z_min = float(pts_strict[:, 2].min())
    strict_x_max = float(pts_strict[:, 0].max())
    gentle_z_min = float(pts_gentle[:, 2].min())
    gentle_x_max = float(pts_gentle[:, 0].max())

    assert strict_z_min > 0.35 and strict_x_max < 0.80, f"strict 模式应仅留主体: z_min={strict_z_min}, x_max={strict_x_max}"
    assert gentle_z_min < 0.10, f"gentle 模式应保留椅腿底座: z_min={gentle_z_min}"
    assert gentle_x_max < 0.80, f"gentle 模式必须剔除远距噪点: x_max={gentle_x_max}"
    print(f"[Test 14] PASS: strict(z_min={strict_z_min:.2f}) vs gentle(z_min={gentle_z_min:.2f}, x_max={gentle_x_max:.2f}) 保腿去噪通过")


def test_15_monotonic_m2_slot_protection():
    """验证 select_monotonic_with_m2 在母池已满时严格零挤占，在母池未满时仅用空槽按地标优先填充 M2 新簇。"""
    def _mk(cid, nf, sc, x):
        return {
            'id': cid,
            'n_frames': nf,
            'mean_score': sc,
            'bbox': [float(x), 0.0, 0.5, 0.4, 0.4, 0.6],
            'pts_aligned': np.zeros((30, 3), dtype=np.float32),
        }

    anchors = {'window': [_mk('anc', 5, 0.9, 100.0)]}
    # Case A: 母池已满 18 个候选 (max_clusters=14)，即使 M2 紧邻地标 x=100.0 也不得挤占任何基础槽位
    base_full = [_mk(f'b{i}', 6 if i < 10 else 2, 0.8 - 0.01 * i, float(i)) for i in range(18)]
    m2_full = [_mk(f'm{i}', 1, 0.99, 100.0 + 0.1 * i) for i in range(10)]

    expected_a = rank_clusters_monotonic_augment(
        base_full, anchor_clusters_by_cls=anchors, base_keep=10, max_clusters=14, landmark_weight=0.75, dist_sigma=1.5,
    )
    actual_a = select_monotonic_with_m2(
        base_full, m2_full, anchor_clusters_by_cls=anchors, use_landmark_rank=True,
        base_keep=10, max_clusters=14, landmark_weight=0.75, dist_sigma=1.5,
    )
    assert [c['id'] for c in actual_a] == [c['id'] for c in expected_a], "母池已满时 M2 仍发生了槽位挤占"

    # Case B: 母池仅 6 个候选 (max_clusters=14)，前 6 槽严格保留母池，后 8 槽按地标近邻从 M2 中挑出前 8 个
    base_small = [_mk(f's{i}', 4, 0.7 - 0.02 * i, float(i)) for i in range(6)]
    # 前 4 个靠近 x=100.0，后 8 个较远
    m2_small = [_mk(f'ms{i}', 1, 0.6, 100.0 + i * 0.2) for i in range(12)]
    actual_b = select_monotonic_with_m2(
        base_small, m2_small, anchor_clusters_by_cls=anchors, use_landmark_rank=True,
        base_keep=10, max_clusters=14, landmark_weight=0.75, dist_sigma=1.5,
    )
    ids_b = [c['id'] for c in actual_b]
    assert len(ids_b) == 14, f"应填满 14 槽: {len(ids_b)}"
    assert ids_b[:6] == [f's{i}' for i in range(6)], f"前 6 槽母池顺序受损: {ids_b[:6]}"
    assert all(x.startswith('ms') for x in ids_b[6:]), f"后 8 槽应来自 M2: {ids_b[6:]}"
    assert set(ids_b[6:]) == {f'ms{i}' for i in range(8)}, f"应优先挑选近地标 M2 簇: {ids_b[6:]}"
    print("[Test 15] PASS: M2 空闲槽位严格零回退保护通过 (饱和0挤占 + 未饱和优先补8槽)")


def test_16_gated_capped_m2_selection():
    """验证 M2 门控过滤与数量封顶：过滤低分单帧簇、多视角 M2 优先于单帧、严格封顶 m2_max_add 且零挤压母池。"""
    def _mk(cid, nf, sc, x):
        return {
            'id': cid,
            'n_frames': nf,
            'mean_score': sc,
            'bbox': [float(x), 0.0, 0.5, 0.4, 0.4, 0.6],
            'pts_aligned': np.zeros((30, 3), dtype=np.float32),
        }

    base = [_mk(f'b{i}', 4, 0.8 - 0.02 * i, float(i)) for i in range(4)]
    m2_novel = [
        _mk('m_sv_low', 1, 0.42, 100.0),   # 低于 0.50 应过滤
        _mk('m_sv_high1', 1, 0.88, 20.0),
        _mk('m_sv_high2', 1, 0.72, 21.0),
        _mk('m_mv_low', 2, 0.44, 30.0),    # n_frames>=2 即使分略低也应优先保留
        _mk('m_mv_best', 3, 0.80, 100.0),  # 最优多视角 M2
    ]
    anchors = {'window': [_mk('anc', 5, 0.9, 100.0)]}

    out = select_monotonic_with_m2(
        base, m2_novel, anchor_clusters_by_cls=anchors, use_landmark_rank=True,
        base_keep=10, max_clusters=14, landmark_weight=0.75, dist_sigma=1.5,
        m2_max_add=3, m2_min_score=0.50,
    )
    ids = [c['id'] for c in out]
    assert len(ids) == 7, f"期望 4 base + 3 capped M2 = 7，实际: {ids}"
    assert ids[:4] == [f'b{i}' for i in range(4)], f"母池顺序被破坏: {ids[:4]}"
    m2_picked = ids[4:]
    assert 'm_sv_low' not in m2_picked, f"低分单帧 M2 应被过滤: {m2_picked}"
    assert set(m2_picked[:2]) == {'m_mv_best', 'm_mv_low'}, f"多视角 M2 应优先于单帧 M2: {m2_picked}"
    assert m2_picked[2] == 'm_sv_high1', f"第 3 个槽应选最高分单帧 M2: {m2_picked}"
    print(f"[Test 16] PASS: M2 门控过滤与封顶通过 (picked={m2_picked})")


def test_17_core_complete_anti_shrink_guard():
    """验证 reconstruct_core_locked_point_cloud 在 min_vol_ratio=0.90, max_vol_ratio=2.5 下拒绝缩轴与吞邻，接受合理补全。"""
    rng = np.random.default_rng(2026)
    # 1) 缩轴拒绝：原始有完整高度 z=[0.0, 0.80]，新锁定视角只含顶部 z=[0.45, 0.78]
    orig_bbox_shrink = [0.0, 0.0, 0.40, 0.50, 0.50, 0.80]
    orig_pts_sparse = np.column_stack([
        rng.uniform(-0.22, 0.22, 10),
        rng.uniform(-0.22, 0.22, 10),
        np.linspace(0.02, 0.78, 10),
    ]).astype(np.float32)
    locked_shrink = [
        np.column_stack([
            rng.uniform(-0.24, 0.24, 150),
            rng.uniform(-0.24, 0.24, 150),
            rng.uniform(0.45, 0.78, 150),
        ]).astype(np.float32)
        for _ in range(4)
    ]
    _, _, meta_shrink = reconstruct_core_locked_point_cloud(
        orig_pts_sparse, orig_bbox_shrink, locked_shrink,
        min_views=3, min_vol_ratio=0.90, max_vol_ratio=2.5, min_core_retention=0.80,
    )
    assert not meta_shrink['refined'] and meta_shrink['reason'] in ('axis_shrink_reject', 'core_guard_reject'), (
        f"薄轴缩框应被拒绝: {meta_shrink}"
    )

    # 2) 吞邻膨胀拒绝：新锁定点云向邻居横向延伸导致体积 > 2.5x
    orig_bbox = [0.0, 0.0, 0.40, 0.30, 0.50, 0.80]
    orig_pts = np.column_stack([
        rng.uniform(-0.14, 0.14, 160),
        rng.uniform(-0.24, 0.24, 160),
        rng.uniform(0.02, 0.78, 160),
    ]).astype(np.float32)
    # 构造致密网格+轻微抖动，确保体素共识与 DBSCAN 将整个膨胀区保留为单个连通簇
    gx, gy, gz = np.meshgrid(
        np.linspace(-0.14, 1.05, 22),
        np.linspace(-0.24, 0.24, 10),
        np.linspace(0.02, 0.78, 12),
        indexing='ij',
    )
    bloat_base = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float32)
    locked_bloat = [
        (bloat_base + rng.normal(0.0, 0.004, size=bloat_base.shape)).astype(np.float32)
        for _ in range(4)
    ]
    _, _, meta_bloat = reconstruct_core_locked_point_cloud(
        orig_pts, orig_bbox, locked_bloat,
        min_views=3, min_vol_ratio=0.90, max_vol_ratio=2.5, min_core_retention=0.80,
    )
    assert not meta_bloat['refined'] and meta_bloat['reason'] == 'core_guard_reject', (
        f"邻居吞并膨胀应被拒绝: {meta_bloat}"
    )

    # 3) 合法多视角补全通过：仅延展缺失 X 宽度至 0.50m (vol_ratio ~ 1.67 <= 2.5)
    gx2, gy2, gz2 = np.meshgrid(
        np.linspace(-0.24, 0.24, 10),
        np.linspace(-0.24, 0.24, 10),
        np.linspace(0.02, 0.78, 12),
        indexing='ij',
    )
    ok_base = np.column_stack([gx2.ravel(), gy2.ravel(), gz2.ravel()]).astype(np.float32)
    locked_ok = [
        (ok_base + rng.normal(0.0, 0.004, size=ok_base.shape)).astype(np.float32)
        for _ in range(4)
    ]
    ref_box, _, meta_ok = reconstruct_core_locked_point_cloud(
        orig_pts, orig_bbox, locked_ok,
        min_views=3, min_vol_ratio=0.90, max_vol_ratio=2.5, min_core_retention=0.80,
    )
    assert meta_ok['refined'] and ref_box[3] >= 0.44, f"合法补全应通过: {meta_ok}, {ref_box}"
    print(f"[Test 17] PASS: Stage-3 抗缩轴({meta_shrink['reason']}) + 抗吞邻 + 合法补全({ref_box[3]:.2f}m)通过")


def test_18_finalist_wide_context_grid_layout():
    """验证 render_finalist_wide_context 对 n=2 保持 760x610，对 n=3/4 改为双列逐行网格 760x900 与 760x1190。"""
    import tempfile
    from PIL import Image

    info = {
        'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 320.0, 'my_color': 240.0,
        'fx_depth': 500.0, 'fy_depth': 500.0, 'mx_depth': 320.0, 'my_depth': 240.0,
        'colorWidth': 640, 'colorHeight': 480,
    }
    axis_inv = np.eye(4, dtype=np.float64)
    clusters = [
        {'pts_aligned': np.zeros((10, 3), dtype=np.float32), 'bbox': [float(i), 0.0, 0.5, 0.5, 0.5, 0.8]}
        for i in range(4)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        img_p = os.path.join(tmp, 'f0.jpg')
        Image.new('RGB', (640, 480), (100, 120, 140)).save(img_p)
        triples = [(img_p, os.path.join(tmp, 'missing.png'), np.eye(4, dtype=np.float64))]
        for k, exp_size in ((2, (760, 610)), (3, (760, 900)), (4, (760, 1190))):
            out_p = os.path.join(tmp, f'wctx_{k}.jpg')
            render_finalist_wide_context(clusters, list(range(k)), triples, axis_inv, info, {}, out_p)
            with Image.open(out_p) as im:
                assert im.size == exp_size, f"n={k} 尺寸错误: {im.size} vs {exp_size}"
    print("[Test 18] PASS: render_finalist_wide_context 网格尺寸 n=2(760x610), n=3(760x900), n=4(760x1190) 正确")


def test_19_query_normalization_and_bad_targets():
    """验证复数名词归一化、复合冷柜同义回退及泛指占位词拦截。"""
    assert _normalize_target_cls('windows') == 'window'
    assert _normalize_target_cls('closet doors') == 'closet door'
    assert _normalize_target_cls('white wooden chairs') == 'chair'
    assert _derive_fallback_target_cls('fridge freezer', '') == 'fridge'
    assert _derive_fallback_target_cls('sink basin', '') == 'sink'

    class _BadTargetClient:
        def __init__(self, payload):
            self.payload = payload

        def response(self, msgs):
            return self.payload

    tc_item, anc_item = parse_query_targets(_BadTargetClient('{"target_class": "item", "anchors": ["end table"]}'), 'the item on the end table')
    assert tc_item == 'object', f"应拦截占位词 'item': got {tc_item}"
    tc_thing, _ = parse_query_targets(_BadTargetClient('{"target_class": "thing", "anchors": ["desk"]}'), 'the thing on desk')
    assert tc_thing == 'object', f"应拦截占位词 'thing': got {tc_thing}"
    print("[Test 19] PASS: 复数归一化、fridge freezer 同义词与 item/thing 占位词拦截通过")


def test_20_m2_gallery_frame_visibility():
    """验证合并 m2_frames 进入 gallery_frames_meta 后，M2 独占视角簇能在画廊中渲染出非空真实图像块。"""
    import tempfile
    from PIL import Image

    info = {
        'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 320.0, 'my_color': 240.0,
        'fx_depth': 500.0, 'fy_depth': 500.0, 'mx_depth': 320.0, 'my_depth': 240.0,
        'colorWidth': 640, 'colorHeight': 480,
    }
    axis_inv = np.eye(4, dtype=np.float64)
    rng = np.random.default_rng(7)
    pts_base = np.column_stack([rng.uniform(-0.2, 0.2, 40), rng.uniform(-0.2, 0.2, 40), rng.uniform(0.2, 0.8, 40)]).astype(np.float32)
    pts_m2 = np.column_stack([rng.uniform(4.8, 5.2, 40), rng.uniform(4.8, 5.2, 40), rng.uniform(0.2, 0.8, 40)]).astype(np.float32)

    T_base = _make_camera_pose([0.0, -2.5, 0.8], [0.0, 0.0, 0.5])
    T_m2 = _make_camera_pose([5.0, 2.5, 0.8], [5.0, 5.0, 0.5])

    with tempfile.TemporaryDirectory() as tmp:
        p_base = os.path.join(tmp, 'base.jpg')
        p_m2 = os.path.join(tmp, 'm2.jpg')
        Image.new('RGB', (640, 480), (120, 160, 200)).save(p_base)
        Image.new('RGB', (640, 480), (210, 140, 90)).save(p_m2)
        base_meta = [{'rgb_path': p_base, 'T_d2w': T_base, 'depth_m': None}]
        m2_meta = [{'rgb_path': p_m2, 'T_d2w': T_m2, 'depth_m': None}]
        clusters = [
            {'pts_aligned': pts_base, 'bbox': [0.0, 0.0, 0.5, 0.4, 0.4, 0.6]},
            {'pts_aligned': pts_m2, 'bbox': [5.0, 5.0, 0.5, 0.4, 0.4, 0.6]},
        ]

        gal_no_m2 = os.path.join(tmp, 'gal_no_m2.jpg')
        gal_with_m2 = os.path.join(tmp, 'gal_with_m2.jpg')
        render_candidate_gallery(clusters, base_meta, axis_inv, info, {}, gal_no_m2)
        render_candidate_gallery(clusters, base_meta + m2_meta, axis_inv, info, {}, gal_with_m2)

        # 检查第 2 个格子 (x in [210, 390], y in [58, 195]) 内部中心区域是否从纯背景变成真实裁剪图
        arr_no = np.asarray(Image.open(gal_no_m2))[65:185, 220:380]
        arr_yes = np.asarray(Image.open(gal_with_m2))[65:185, 220:380]
        assert int(arr_no.max()) <= 30, f"仅 base_meta 时第 2 格内部应为空白底色: max={arr_no.max()}"
        assert float(arr_yes.mean()) > 80.0, f"合并 m2_frames 后第 2 格应渲染出 M2 目标实景图: mean={arr_yes.mean():.1f}"
    print("[Test 20] PASS: M2 扩展帧并入 gallery_frames_meta 后可正确投影并渲染画廊特写")


def _build_tiny_mock_scene_cache(tmp_dir, n_frames=36):
    from PIL import Image
    scene = 'scene9999_00'
    fdir = os.path.join(tmp_dir, 'frames', scene)
    os.makedirs(fdir, exist_ok=True)
    T = np.eye(4, dtype=np.float64)
    triples = []
    for k in range(n_frames):
        ang = 2.0 * np.pi * k / float(max(1, n_frames))
        Tk = _make_camera_pose([2.0 * np.cos(ang), 2.0 * np.sin(ang), 1.0], [0.0, 0.0, 0.5])
        rp = os.path.join(fdir, f'{k:05d}.jpg')
        dp = os.path.join(fdir, f'{k:05d}.png')
        Image.new('RGB', (160, 120), (120, 120, 120)).save(rp)
        triples.append((rp, dp, Tk))
    pts_sc = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    cols_sc = np.full((3, 3), 180, dtype=np.uint8)
    info = {
        'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 80.0, 'my_color': 60.0,
        'fx_depth': 500.0, 'fy_depth': 500.0, 'mx_depth': 80.0, 'my_depth': 60.0,
        'colorWidth': 160, 'colorHeight': 120,
    }
    return scene, {
        scene: {
            'info': info,
            'axis': np.eye(4, dtype=np.float64),
            'jpgs': [t[0] for t in triples],
            'all_triples': triples,
            'anchor_triples': triples[:4],
            'pts_scene': pts_sc,
            'cols_scene': cols_sc,
            'fp_cache': {},
            'dep_cache': {},
            'img_cache': {},
            'cls_cache': {},
            'coarse_cache': {},
        }
    }


def test_21_parse_query_generic_retry():
    """验证 parse_query_targets 遇到 item/thing 占位词时自动追问重试一次并成功提取真实家具名词。"""
    class _RetryClient:
        def __init__(self):
            self.calls = 0

        def response(self, msgs):
            self.calls += 1
            if self.calls == 1:
                return '{"target_class": "item", "alt_target_class": "", "anchors": ["couch"]}'
            return '{"target_class": "end table", "alt_target_class": "table", "anchors": ["couch"]}'

    cli = _RetryClient()
    tc, anc, exp = parse_query_targets(cli, 'the item is an end table between the two couches', return_explicit=True)
    assert cli.calls == 2, f"期望追问重试 1 次共 2 次调用，实际: {cli.calls}"
    assert tc == 'end table', f"重试后应提取真实类名 'end table'，实际: {tc}"
    assert exp == ['couch']
    print("[Test 21] PASS: parse_query_targets 占位词追问重试机制通过 (calls=2, tc='end table')")


def test_22_zero_multiview_m2_gate():
    """验证 m2_require_no_multiview=True 在母池已含多视角簇时跳过 M2，仅在零/单帧稀疏母池时触发 M2。"""
    import tempfile
    import e2e_harness_eval as e2e

    def _mk(nf, x):
        pts = np.column_stack([np.linspace(x - 0.2, x + 0.2, 24), np.zeros(24), np.full(24, 0.4)]).astype(np.float32)
        return {'bbox': [float(x), 0.0, 0.4, 0.5, 0.5, 0.8], 'pts_aligned': pts, 'n_frames': nf, 'mean_score': 0.85, 'frame_ids': list(range(nf))}

    with tempfile.TemporaryDirectory() as tmp:
        scene, sc_cache = _build_tiny_mock_scene_cache(tmp)
        scan_log = []
        orig_scan = e2e.scan_class_clusters
        orig_pqt = e2e.parse_query_targets

        def _run_case(base_nf):
            scan_log.clear()

            def mock_scan(proc, model, fpaths, triples, info, axis, cls_name, **kw):
                scan_log.append((len(fpaths), cls_name))
                if len(fpaths) == 24:
                    return [_mk(base_nf, 0.0)], [{'rgb_path': fpaths[0], 'T_d2w': np.eye(4), 'depth_m': None}]
                if len(fpaths) == 12:
                    return [_mk(1, 3.0)], [{'rgb_path': fpaths[0], 'T_d2w': np.eye(4), 'depth_m': None}]
                return [], []

            e2e.scan_class_clusters = mock_scan
            e2e.parse_query_targets = lambda client, desc, return_explicit=False: (('chair', ['table'], []) if return_explicit else ('chair', ['table']))
            return e2e.run_single_query_e2e(
                0, scene, 'the chair', [0.0, 0.0, 0.4, 0.5, 0.5, 0.8],
                None, None, None, tmp, tmp, os.path.join(tmp, 'out'),
                sc_cache, k_frames=24, expand_extra_frames=12, fallback_coarse_frames=0,
                m2_trigger_max_base=5, m2_require_no_multiview=True,
                oracle_only=True, use_two_pass=False, use_target_refine=False, use_active_rescue=False,
            )

        try:
            r_mv = _run_case(base_nf=3)
            assert not any(cnt == 12 for cnt, _ in scan_log), f"存在多视角簇时应跳过 M2: {scan_log}"
            assert r_mv['n_m2_added'] == 0
            r_sv = _run_case(base_nf=1)
            assert any(cnt == 12 for cnt, _ in scan_log), f"仅单帧稀疏簇时应触发 M2: {scan_log}"
            assert r_sv['n_m2_added'] == 1
        finally:
            e2e.scan_class_clusters = orig_scan
            e2e.parse_query_targets = orig_pqt
    print("[Test 22] PASS: Zero-MultiView M2 门控生效 (mv_nf=3 跳过, sv_nf=1 触发)")


def test_23_direct_finalist_max4_and_no_tiebreak():
    """验证 direct_finalist_max_n=4 令 3 簇跳过初筛直接进 Pass 2，且 no_tiebreak=True 在 p1!=p2 时禁止重复加赛。"""
    import tempfile
    from PIL import Image
    import e2e_harness_eval as e2e

    def _mk(x):
        pts = np.column_stack([np.linspace(x - 0.2, x + 0.2, 30), np.zeros(30), np.full(30, 0.4)]).astype(np.float32)
        return {'bbox': [float(x), 0.0, 0.4, 0.5, 0.5, 0.8], 'pts_aligned': pts, 'n_frames': 4, 'mean_score': 0.9, 'frame_ids': [0, 1, 2, 3]}

    with tempfile.TemporaryDirectory() as tmp:
        scene, sc_cache = _build_tiny_mock_scene_cache(tmp)
        origs = (
            e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
            e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
            e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
            e2e.ask_b4_shortlist, e2e.ask_b4_finalists,
        )
        counters = {'shortlist': 0, 'finalists': 0}

        def _mock_scan_gen(n_c):
            def mock_scan(proc, model, fpaths, triples, info, axis, cls_name, **kw):
                if len(fpaths) == 24:
                    return [_mk(float(i * 2)) for i in range(n_c)], [{'rgb_path': fpaths[0], 'T_d2w': np.eye(4), 'depth_m': None}]
                return [], []
            return mock_scan

        try:
            e2e.parse_query_targets = lambda c, d, return_explicit=False: (('chair', ['table'], []) if return_explicit else ('chair', ['table']))
            e2e.project_aligned_to_frame = lambda pts, T, ax, info, depth_m=None, **k: (np.full(25, 80, int), np.full(25, 60, int), np.ones(len(pts), dtype=bool))
            e2e.render_heading_bev = lambda *a, **k: Image.new('RGB', (100, 100), (0, 0, 0))
            e2e.render_finalist_wide_context = lambda *a, **k: None
            e2e.render_candidate_gallery = lambda *a, **k: None
            e2e.build_spatial_table = lambda *a, **k: "tbl"
            e2e.build_pairwise_finalist_table = lambda *a, **k: "pwtbl"
            e2e.ask_b4_shortlist = lambda *a, **k: (counters.__setitem__('shortlist', counters['shortlist'] + 1) or ([1, 2, 3, 4], 2, 'medium', 's'))
            e2e.ask_b4_finalists = lambda *a, **k: (counters.__setitem__('finalists', counters['finalists'] + 1) or (4, 'f4'))

            # Case A: n=3 with direct_finalist_max_n=4 -> shortlist=0, finalists=1, finalists==[1,2,3]
            e2e.scan_class_clusters = _mock_scan_gen(3)
            r3 = e2e.run_single_query_e2e(
                0, scene, 'the chair', [0.0, 0.0, 0.4, 0.5, 0.5, 0.8],
                None, None, None, tmp, tmp, os.path.join(tmp, 'out'),
                sc_cache, fallback_coarse_frames=0, direct_finalist_max_n=4, no_tiebreak=True,
                use_two_pass=True, use_target_refine=False, use_active_rescue=False,
            )
            assert counters['shortlist'] == 0 and counters['finalists'] == 1, f"n=3 应直通 Pass 2: {counters}"
            assert r3['finalists'] == [1, 2, 3] and r3['pass1_conf'] == 'direct_3'

            # Case B: n=5 with pass1=2 != pass2=4 and no_tiebreak=True -> tiebreak_used=False, pick==4, finalists_calls stays 1
            counters['shortlist'] = counters['finalists'] = 0
            e2e.scan_class_clusters = _mock_scan_gen(5)
            r5 = e2e.run_single_query_e2e(
                1, scene, 'the chair', [6.0, 0.0, 0.4, 0.5, 0.5, 0.8],
                None, None, None, tmp, tmp, os.path.join(tmp, 'out'),
                sc_cache, fallback_coarse_frames=0, direct_finalist_max_n=4, no_tiebreak=True,
                shortlist_max_k=4,
                use_two_pass=True, use_target_refine=False, use_active_rescue=False,
            )
            assert counters['shortlist'] == 1 and counters['finalists'] == 1, f"no_tiebreak=True 时 Pass 2 只调用 1 次: {counters}"
            assert r5['tiebreak_used'] is False and r5['pick'] == 4 and r5['oracle_in_finalists'] is True
        finally:
            (e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
             e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
             e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
             e2e.ask_b4_shortlist, e2e.ask_b4_finalists) = origs
    print("[Test 23] PASS: direct_finalist_max_n=4 直通 Pass 2 与 no_tiebreak=True 防复读验证通过")


def test_24_shortlist_deterministic_padding():
    """验证 n=8 初筛只返回 [2, 5] 时，确定性补齐满 4 席并优先纳入紧邻显式地标的候选 #8，且正确记录 oracle_in_finalists。"""
    import tempfile
    from PIL import Image
    import e2e_harness_eval as e2e

    def _mk(x, nf=4):
        pts = np.column_stack([np.linspace(x - 0.2, x + 0.2, 30), np.zeros(30), np.full(30, 0.4)]).astype(np.float32)
        return {'bbox': [float(x), 0.0, 0.4, 0.5, 0.5, 0.8], 'pts_aligned': pts, 'n_frames': nf, 'mean_score': 0.9, 'frame_ids': list(range(nf))}

    with tempfile.TemporaryDirectory() as tmp:
        scene, sc_cache = _build_tiny_mock_scene_cache(tmp)
        origs = (
            e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
            e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
            e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
            e2e.ask_b4_shortlist, e2e.ask_b4_finalists,
        )

        def mock_scan(proc, model, fpaths, triples, info, axis, cls_name, **kw):
            if cls_name == 'table':
                return [_mk(50.0, nf=6)], []
            # 候选 1..7 远离地标 (x=0..12)，候选 8 紧邻地标 'table' (x=50.0)
            cands = [_mk(float(i * 2), nf=8 - i // 2) for i in range(7)] + [_mk(50.2, nf=4)]
            return cands, [{'rgb_path': fpaths[0], 'T_d2w': np.eye(4), 'depth_m': None}]

        try:
            e2e.scan_class_clusters = mock_scan
            e2e.parse_query_targets = lambda c, d, return_explicit=False: (('chair', ['table'], ['table']) if return_explicit else ('chair', ['table']))
            e2e.project_aligned_to_frame = lambda pts, T, ax, info, depth_m=None, **k: (np.full(25, 80, int), np.full(25, 60, int), np.ones(len(pts), dtype=bool))
            e2e.render_heading_bev = lambda *a, **k: Image.new('RGB', (100, 100), (0, 0, 0))
            e2e.render_finalist_wide_context = lambda *a, **k: None
            e2e.render_candidate_gallery = lambda *a, **k: None
            e2e.build_spatial_table = lambda *a, **k: "tbl"
            e2e.build_pairwise_finalist_table = lambda *a, **k: "pwtbl"
            e2e.ask_b4_shortlist = lambda *a, **k: ([2, 5], 2, 'medium', 'only_two')
            e2e.ask_b4_finalists = lambda *a, **k: (8, 'pick_landmark_padded')

            rec = e2e.run_single_query_e2e(
                0, scene, 'the chair next to the table', [50.2, 0.0, 0.4, 0.5, 0.5, 0.8],
                None, None, None, tmp, tmp, os.path.join(tmp, 'out'),
                sc_cache, fallback_coarse_frames=0, direct_finalist_max_n=4, no_tiebreak=True,
                shortlist_max_k=4, shortlist_pad_min=4,
                use_two_pass=True, use_target_refine=False, use_active_rescue=False,
            )
            assert len(rec['finalists']) == 4 and len(set(rec['finalists'])) == 4, f"应补满 4 个去重候选: {rec['finalists']}"
            assert rec['finalists'][:2] == [2, 5] and 8 in rec['finalists'], f"第 8 号近地标候选应被确定性补进前 4 席: {rec['finalists']}"
            assert rec['oracle_in_finalists'] is True and rec['pred_iou'] >= 0.8, f"oracle_in_finalists 记录或终选异常: {rec}"
        finally:
            (e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
             e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
             e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
             e2e.ask_b4_shortlist, e2e.ask_b4_finalists) = origs
    print("[Test 24] PASS: 确定性 4 席补全优先捞回近地标候选且准确审计 oracle_in_finalists")


def test_25_core_preserve_orig_and_xy_guard():
    """验证 preserve_orig_bbox=True 锁定原始边界防缩框，且 max_xy_ratio=2.2 拦截横向吞邻扩张（即使体积<=2.5）。"""
    rng = np.random.default_rng(62)
    orig_bbox = [0.0, 0.0, 0.41, 0.30, 0.30, 0.78]
    gx_o, gy_o, gz_o = np.meshgrid(
        np.linspace(-0.15, 0.15, 6), np.linspace(-0.15, 0.15, 6), np.linspace(0.02, 0.80, 10), indexing='ij',
    )
    orig_pts = np.column_stack([gx_o.ravel(), gy_o.ravel(), gz_o.ravel()]).astype(np.float32)

    # Case A: locked 视角只看到右侧 [-0.05..0.15]，若 preserve_orig_bbox=True 应锁住左侧 -0.15 绝不缩框
    gx_a, gy_a, gz_a = np.meshgrid(
        np.linspace(-0.05, 0.15, 8), np.linspace(-0.15, 0.15, 8), np.linspace(0.02, 0.80, 10), indexing='ij',
    )
    a_base = np.column_stack([gx_a.ravel(), gy_a.ravel(), gz_a.ravel()]).astype(np.float32)
    locked_a = [(a_base + rng.normal(0.0, 0.002, size=a_base.shape)).astype(np.float32) for _ in range(4)]
    box_a, _, meta_a = reconstruct_core_locked_point_cloud(
        orig_pts, orig_bbox, locked_a,
        min_views=3, min_vol_ratio=0.92, max_vol_ratio=2.5, max_xy_ratio=2.2,
        min_core_retention=0.80, preserve_orig_bbox=True,
    )
    assert meta_a['refined'] and box_a[3] >= 0.29, f"preserve_orig_bbox=True 应保住原 X 宽 >=0.29m: {box_a}, {meta_a}"

    # Case B: locked 向旁边扩展到 x in [-0.15, 0.56] (XY 比约 2.37 > 2.2，即使 vol_ratio < 2.5 也必须拦截)
    gx_b, gy_b, gz_b = np.meshgrid(
        np.linspace(-0.15, 0.56, 16), np.linspace(-0.15, 0.15, 8), np.linspace(0.02, 0.80, 10), indexing='ij',
    )
    b_base = np.column_stack([gx_b.ravel(), gy_b.ravel(), gz_b.ravel()]).astype(np.float32)
    locked_b = [(b_base + rng.normal(0.0, 0.002, size=b_base.shape)).astype(np.float32) for _ in range(4)]
    _, _, meta_b = reconstruct_core_locked_point_cloud(
        orig_pts, orig_bbox, locked_b,
        min_views=3, min_vol_ratio=0.92, max_vol_ratio=2.5, max_xy_ratio=2.2,
        min_core_retention=0.80, preserve_orig_bbox=True,
    )
    assert not meta_b['refined'] and meta_b['reason'] == 'core_guard_reject', f"XY 比 > 2.2 应触发防吞邻拦截: {meta_b}"
    print(f"[Test 25] PASS: preserve_orig_bbox 保框 ({box_a[3]:.2f}m) + max_xy_ratio=2.2 防吞邻拦截 (xy={meta_b['xy_ratio']}) 通过")


def test_26_complementary_view_frame_selection():
    """验证 select_complementary_view_frame 选择同半空间 25~95° 最佳互补视角，拒绝 175° 对面反转视角。"""
    import tempfile
    from PIL import Image
    import e2e_harness_eval as e2e

    axis = np.eye(4, dtype=np.float64)
    axis_inv = np.eye(4, dtype=np.float64)
    info = {
        'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 80.0, 'my_color': 60.0,
        'fx_depth': 500.0, 'fy_depth': 500.0, 'mx_depth': 80.0, 'my_depth': 60.0,
        'colorWidth': 160, 'colorHeight': 120,
    }
    inst_dict = {
        i: {'label': 'chair', 'pts_aligned': np.zeros((25, 3), dtype=np.float32)}
        for i in range(1, 5)
    }
    order = [1, 2, 3, 4]
    orig_proj = e2e.project_aligned_to_frame
    try:
        e2e.project_aligned_to_frame = lambda pts, T, ax, inf, depth_m=None, **k: (
            np.full(25, 80, int), np.full(25, 60, int), np.ones(len(pts), dtype=bool)
        )
        with tempfile.TemporaryDirectory() as tmp:
            p_a = os.path.join(tmp, 'a.jpg')
            p_near = os.path.join(tmp, 'near.jpg')
            p_good = os.path.join(tmp, 'good.jpg')
            p_opp = os.path.join(tmp, 'opp.jpg')
            for p in (p_a, p_near, p_good, p_opp):
                Image.new('RGB', (160, 120), (100, 100, 100)).save(p)

            T_a = _make_camera_pose([0.0, -3.0, 1.2], [0.0, 0.0, 0.5])
            a5 = np.radians(5.0)
            T_near = _make_camera_pose([3.0 * np.sin(a5), -3.0 * np.cos(a5), 1.2], [0.0, 0.0, 0.5])
            a55 = np.radians(55.0)
            T_good = _make_camera_pose([3.0 * np.sin(a55), -3.0 * np.cos(a55), 1.2], [0.0, 0.0, 0.5])
            a175 = np.radians(175.0)
            T_opp = _make_camera_pose([3.0 * np.sin(a175), -3.0 * np.cos(a175), 1.2], [0.0, 0.0, 0.5])

            best_frame = {'rgb_path': p_a, 'T': T_a, 'vis': 4, 'tot': 100}
            meta = [
                {'rgb_path': p_a, 'T_d2w': T_a, 'depth_m': None},
                {'rgb_path': p_near, 'T_d2w': T_near, 'depth_m': None},
                {'rgb_path': p_good, 'T_d2w': T_good, 'depth_m': None},
                {'rgb_path': p_opp, 'T_d2w': T_opp, 'depth_m': None},
            ]
            alt = e2e.select_complementary_view_frame(meta, inst_dict, order, best_frame, axis_inv, info, axis)
            assert alt is not None and alt['rgb_path'] == p_good, f"应选中 55° 同半空间互补帧，实际: {alt}"
            assert 45.0 <= alt['angle_deg'] <= 65.0
            only_opp = e2e.select_complementary_view_frame(
                [{'rgb_path': p_a, 'T_d2w': T_a, 'depth_m': None}, {'rgb_path': p_opp, 'T_d2w': T_opp, 'depth_m': None}],
                inst_dict, order, best_frame, axis_inv, info, axis,
            )
            assert only_opp is None, f"仅剩 175° 对面帧时必须拒绝，防止左右反转: {only_opp}"
    finally:
        e2e.project_aligned_to_frame = orig_proj
    print("[Test 26] PASS: select_complementary_view_frame 同半空间 55° 优选与 175° 防反转通过")


def test_27_dual_view_verify_agreement_and_rescue():
    """验证 dual_view_verify 在 high-conf 快退、双视角一致确认、及分歧 1v1 救援时均按契约工作。"""
    import tempfile
    from PIL import Image
    import e2e_harness_eval as e2e

    def _mk(x):
        pts = np.column_stack([np.linspace(x - 0.2, x + 0.2, 30), np.zeros(30), np.full(30, 0.4)]).astype(np.float32)
        return {'bbox': [float(x), 0.0, 0.4, 0.5, 0.5, 0.8], 'pts_aligned': pts, 'n_frames': 4, 'mean_score': 0.9, 'frame_ids': [0, 1, 2, 3]}

    T_a = _make_camera_pose([0.0, -3.0, 1.2], [0.0, 0.0, 0.5])
    a55 = np.radians(55.0)
    T_b = _make_camera_pose([3.0 * np.sin(a55), -3.0 * np.cos(a55), 1.2], [0.0, 0.0, 0.5])

    with tempfile.TemporaryDirectory() as tmp:
        scene, sc_cache = _build_tiny_mock_scene_cache(tmp)
        origs = (
            e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
            e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
            e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
            e2e.ask_b4_shortlist, e2e.ask_b4_finalists,
        )
        counters = {'shortlist': 0, 'finalists': 0}

        def mock_scan(proc, model, fpaths, triples, info, axis, cls_name, **kw):
            if len(fpaths) == 24:
                return [_mk(float(i * 2)) for i in range(6)], [
                    {'rgb_path': fpaths[0], 'T_d2w': T_a, 'depth_m': None},
                    {'rgb_path': fpaths[1], 'T_d2w': T_b, 'depth_m': None},
                ]
            return [], []

        try:
            e2e.scan_class_clusters = mock_scan
            e2e.parse_query_targets = lambda c, d, return_explicit=False: (('chair', ['table'], []) if return_explicit else ('chair', ['table']))
            e2e.project_aligned_to_frame = lambda pts, T, ax, info, depth_m=None, **k: (np.full(25, 80, int), np.full(25, 60, int), np.ones(len(pts), dtype=bool))
            e2e.render_heading_bev = lambda *a, **k: Image.new('RGB', (100, 100), (0, 0, 0))
            e2e.render_finalist_wide_context = lambda *a, **k: None
            e2e.render_candidate_gallery = lambda *a, **k: None
            e2e.build_spatial_table = lambda *a, **k: "tbl"
            e2e.build_pairwise_finalist_table = lambda *a, **k: "pwtbl"

            # Case A: high confidence & pass1 == pass2 -> skip View B
            counters['shortlist'] = counters['finalists'] = 0
            e2e.ask_b4_shortlist = lambda *a, **k: (counters.__setitem__('shortlist', counters['shortlist'] + 1) or ([1, 2], 1, 'high', 'sure'))
            e2e.ask_b4_finalists = lambda *a, **k: (counters.__setitem__('finalists', counters['finalists'] + 1) or (1, 'ok1'))
            ra = e2e.run_single_query_e2e(
                0, scene, 'the chair', [10.0, 0.0, 0.4, 0.5, 0.5, 0.8],
                None, None, None, tmp, tmp, os.path.join(tmp, 'out'),
                sc_cache, fallback_coarse_frames=0, direct_finalist_max_n=4, no_tiebreak=True,
                shortlist_max_k=3, shortlist_pad_min=2, dual_view_verify=True, dual_view_min_clusters=5,
                use_two_pass=True, use_target_refine=False, use_active_rescue=False,
            )
            assert ra['dual_view_triggered'] is False and counters == {'shortlist': 1, 'finalists': 1}, f"Case A 失败: {ra}, {counters}"

            # Case B: medium confidence & View B agrees -> no extra 1v1
            counters['shortlist'] = counters['finalists'] = 0

            def sl_agree(client, fp_p, *a, **k):
                counters['shortlist'] += 1
                return ([1, 3], 1, 'medium', 'agree')

            e2e.ask_b4_shortlist = sl_agree
            e2e.ask_b4_finalists = lambda *a, **k: (counters.__setitem__('finalists', counters['finalists'] + 1) or (1, 'ok1'))
            rb = e2e.run_single_query_e2e(
                1, scene, 'the chair', [10.0, 0.0, 0.4, 0.5, 0.5, 0.8],
                None, None, None, tmp, tmp, os.path.join(tmp, 'out'),
                sc_cache, fallback_coarse_frames=0, direct_finalist_max_n=4, no_tiebreak=True,
                shortlist_max_k=3, shortlist_pad_min=2, dual_view_verify=True, dual_view_min_clusters=5,
                use_two_pass=True, use_target_refine=False, use_active_rescue=False,
            )
            assert rb['dual_view_triggered'] is True and rb['dual_view_disagreed'] is False
            assert counters == {'shortlist': 2, 'finalists': 1}, f"Case B 失败: {counters}"

            # Case C: View A misses #6, View B nominates #6, H2H rescues #6
            counters['shortlist'] = counters['finalists'] = 0

            def sl_rescue(client, fp_p, *a, **k):
                counters['shortlist'] += 1
                if '_fp_vb' in fp_p:
                    return ([6, 1], 6, 'medium', 'view_b_sees_6')
                return ([1, 2], 1, 'medium', 'view_a_miss')

            def fin_rescue(client, wctx, fbv, pw, desc, fids, fp_path=None, alt_fp_path=None):
                counters['finalists'] += 1
                if set(fids) == {1, 6}:
                    return 6, 'rescued_6'
                return 1, 'wrong_1'

            e2e.ask_b4_shortlist = sl_rescue
            e2e.ask_b4_finalists = fin_rescue
            rc = e2e.run_single_query_e2e(
                2, scene, 'the chair', [10.0, 0.0, 0.4, 0.5, 0.5, 0.8],
                None, None, None, tmp, tmp, os.path.join(tmp, 'out'),
                sc_cache, fallback_coarse_frames=0, direct_finalist_max_n=4, no_tiebreak=True,
                shortlist_max_k=3, shortlist_pad_min=2, dual_view_verify=True, dual_view_min_clusters=5,
                use_two_pass=True, use_target_refine=False, use_active_rescue=False,
            )
            assert rc['dual_view_triggered'] is True and rc['dual_view_disagreed'] is True
            assert rc['single_view_pick'] == 1 and rc['pick'] == 6 and rc['view_b_pick'] == 6
            assert rc['pred_iou_single_view'] == 0.0 and rc['pred_iou'] >= 0.8
            assert rc['oracle_in_finalists'] is False and rc['oracle_in_union_finalists'] is True
            assert counters == {'shortlist': 2, 'finalists': 2}, f"Case C 失败: {counters}"
        finally:
            (e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
             e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
             e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
             e2e.ask_b4_shortlist, e2e.ask_b4_finalists) = origs
    print("[Test 27] PASS: 自适应双视角复核 (high-conf快退 / 一致确认 / 分歧1v1救援) 全部通过")


def test_28_natural_shortlist_max_k3_no_forced_4():
    """验证 shortlist_max_k=3, shortlist_pad_min=2 在 nc=8 且初筛只给 [2, 5] 时保留自然 2 席，不强行塞满 4 席。"""
    import tempfile
    from PIL import Image
    import e2e_harness_eval as e2e

    def _mk(x):
        pts = np.column_stack([np.linspace(x - 0.2, x + 0.2, 30), np.zeros(30), np.full(30, 0.4)]).astype(np.float32)
        return {'bbox': [float(x), 0.0, 0.4, 0.5, 0.5, 0.8], 'pts_aligned': pts, 'n_frames': 4, 'mean_score': 0.9, 'frame_ids': [0, 1, 2, 3]}

    with tempfile.TemporaryDirectory() as tmp:
        scene, sc_cache = _build_tiny_mock_scene_cache(tmp)
        origs = (
            e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
            e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
            e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
            e2e.ask_b4_shortlist, e2e.ask_b4_finalists,
        )
        try:
            e2e.scan_class_clusters = lambda proc, model, fpaths, *a, **k: (
                ([_mk(float(i * 2)) for i in range(8)], [{'rgb_path': fpaths[0], 'T_d2w': np.eye(4), 'depth_m': None}])
                if len(fpaths) == 24 else ([], [])
            )
            e2e.parse_query_targets = lambda c, d, return_explicit=False: (('chair', ['table'], []) if return_explicit else ('chair', ['table']))
            e2e.project_aligned_to_frame = lambda pts, T, ax, info, depth_m=None, **k: (np.full(25, 80, int), np.full(25, 60, int), np.ones(len(pts), dtype=bool))
            e2e.render_heading_bev = lambda *a, **k: Image.new('RGB', (100, 100), (0, 0, 0))
            e2e.render_finalist_wide_context = lambda *a, **k: None
            e2e.render_candidate_gallery = lambda *a, **k: None
            e2e.build_spatial_table = lambda *a, **k: "tbl"
            e2e.build_pairwise_finalist_table = lambda *a, **k: "pwtbl"
            e2e.ask_b4_shortlist = lambda *a, **k: ([2, 5], 2, 'medium', 'natural_two')
            e2e.ask_b4_finalists = lambda *a, **k: (5, 'pick5')

            rec = e2e.run_single_query_e2e(
                0, scene, 'the chair', [8.0, 0.0, 0.4, 0.5, 0.5, 0.8],
                None, None, None, tmp, tmp, os.path.join(tmp, 'out'),
                sc_cache, fallback_coarse_frames=0, direct_finalist_max_n=4, no_tiebreak=True,
                shortlist_max_k=3, shortlist_pad_min=2,
                use_two_pass=True, use_target_refine=False, use_active_rescue=False,
            )
            assert rec['finalists'] == [2, 5], f"不应强行塞满 4 席: {rec['finalists']}"
        finally:
            (e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
             e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
             e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
             e2e.ask_b4_shortlist, e2e.ask_b4_finalists) = origs
    print("[Test 28] PASS: 自然 shortlist_max_k=3, pad_min=2 保留 [2, 5] 零强行凑席通过")


def test_29_dual_view_always_and_alt_fp_h2h():
    """验证 dual_view_always=True 在 high-conf 时仍强行启用 View-B，并向分歧 1v1 裁决传入存在磁盘的 alt_fp_path。"""
    import tempfile
    from PIL import Image
    import e2e_harness_eval as e2e

    def _mk(x):
        pts = np.column_stack([np.linspace(x - 0.2, x + 0.2, 30), np.zeros(30), np.full(30, 0.4)]).astype(np.float32)
        return {'bbox': [float(x), 0.0, 0.4, 0.5, 0.5, 0.8], 'pts_aligned': pts, 'n_frames': 4, 'mean_score': 0.9, 'frame_ids': [0, 1, 2, 3]}

    T_a = _make_camera_pose([0.0, -3.0, 1.2], [0.0, 0.0, 0.5])
    a55 = np.radians(55.0)
    T_b = _make_camera_pose([3.0 * np.sin(a55), -3.0 * np.cos(a55), 1.2], [0.0, 0.0, 0.5])

    with tempfile.TemporaryDirectory() as tmp:
        scene, sc_cache = _build_tiny_mock_scene_cache(tmp)
        origs = (
            e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
            e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
            e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
            e2e.ask_b4_shortlist, e2e.ask_b4_finalists,
        )
        seen_alt_fp = []

        def mock_scan(proc, model, fpaths, triples, info, axis, cls_name, **kw):
            if len(fpaths) == 24:
                return [_mk(float(i * 2)) for i in range(6)], [
                    {'rgb_path': fpaths[0], 'T_d2w': T_a, 'depth_m': None},
                    {'rgb_path': fpaths[1], 'T_d2w': T_b, 'depth_m': None},
                ]
            return [], []

        def sl_fn(client, fp_p, *a, **k):
            if '_fp_vb' in fp_p:
                return ([6, 1], 6, 'medium', 'vb6')
            return ([1, 2], 1, 'high', 'false_high')

        def fin_fn(client, wctx, fbv, pw, desc, fids, fp_path=None, alt_fp_path=None):
            seen_alt_fp.append((tuple(sorted(fids)), alt_fp_path))
            if set(fids) == {1, 6}:
                assert alt_fp_path and alt_fp_path.endswith('_fp_vb.jpg') and os.path.exists(alt_fp_path), f"alt_fp_path 无效: {alt_fp_path}"
                return 6, 'rescued_with_alt_fp'
            return 1, 'wrong1'

        try:
            e2e.scan_class_clusters = mock_scan
            e2e.parse_query_targets = lambda c, d, return_explicit=False: (('chair', ['table'], []) if return_explicit else ('chair', ['table']))
            e2e.project_aligned_to_frame = lambda pts, T, ax, info, depth_m=None, **k: (np.full(25, 80, int), np.full(25, 60, int), np.ones(len(pts), dtype=bool))
            e2e.render_heading_bev = lambda *a, **k: Image.new('RGB', (100, 100), (0, 0, 0))
            e2e.render_finalist_wide_context = lambda *a, **k: None
            e2e.render_candidate_gallery = lambda *a, **k: None
            e2e.build_spatial_table = lambda *a, **k: "tbl"
            e2e.build_pairwise_finalist_table = lambda *a, **k: "pwtbl"
            e2e.ask_b4_shortlist = sl_fn
            e2e.ask_b4_finalists = fin_fn

            rec = e2e.run_single_query_e2e(
                0, scene, 'the chair', [10.0, 0.0, 0.4, 0.5, 0.5, 0.8],
                None, None, None, tmp, tmp, os.path.join(tmp, 'out'),
                sc_cache, fallback_coarse_frames=0, direct_finalist_max_n=4, no_tiebreak=True,
                shortlist_max_k=3, shortlist_pad_min=2,
                dual_view_verify=True, dual_view_min_clusters=5, dual_view_always=True,
                use_two_pass=True, use_target_refine=False, use_active_rescue=False,
            )
            assert rec['dual_view_triggered'] is True and rec['dual_view_disagreed'] is True
            assert rec['single_view_pick'] == 1 and rec['pick'] == 6 and rec['pred_iou'] >= 0.8
            assert any(ids == (1, 6) and p and p.endswith('_fp_vb.jpg') for ids, p in seen_alt_fp), f"1v1 未收到 alt_fp_path: {seen_alt_fp}"
        finally:
            (e2e.scan_class_clusters, e2e.parse_query_targets, e2e.project_aligned_to_frame,
             e2e.render_heading_bev, e2e.render_finalist_wide_context, e2e.render_candidate_gallery,
             e2e.build_spatial_table, e2e.build_pairwise_finalist_table,
             e2e.ask_b4_shortlist, e2e.ask_b4_finalists) = origs
    print("[Test 29] PASS: dual_view_always=True 拦截 false_high 并向 1v1 终裁注入互补视角原图 alt_fp_path")


def test_30_world_vs_heading_bev_geometry():
    """验证 render_heading_bev(world_frame=True) 保持世界 +Y 朝上，而 world_frame=False 将相机前向旋至 +Y 朝上。"""
    T_east = _make_camera_pose([0.0, 0.0, 1.5], [1.0, 0.0, 1.5])
    axis = np.eye(4, dtype=np.float64)
    # 候选 1 位于世界坐标 (2.0, 0.0) 即相机正前方；候选 2 位于 (0.0, 2.0) 即世界 +Y 方向（相机左侧）
    pts_scene = np.array([[x, y, 0.0] for x in np.linspace(-2.5, 2.5, 25) for y in np.linspace(-2.5, 2.5, 25)], dtype=np.float32)
    cols_scene = np.full((len(pts_scene), 3), 80, dtype=np.uint8)
    inst = {
        1: {'label': 'chair', 'pts_aligned': np.array([[2.0 + dx, dy, 0.5] for dx in (-0.1, 0.1) for dy in (-0.1, 0.1)], dtype=np.float32)},
        2: {'label': 'chair', 'pts_aligned': np.array([[dx, 2.0 + dy, 0.5] for dx in (-0.1, 0.1) for dy in (-0.1, 0.1)], dtype=np.float32)},
    }
    img_w = render_heading_bev(pts_scene, cols_scene, inst, [1, 2], 'chair', T_east, axis, size=400, world_frame=True)
    img_h = render_heading_bev(pts_scene, cols_scene, inst, [1, 2], 'chair', T_east, axis, size=400, world_frame=False)
    arr_w = np.asarray(img_w)
    arr_h = np.asarray(img_h)
    # 候选 1 为红色 (COLORS[0]=(255,40,40))，候选 2 为绿色 (COLORS[1]=(0,210,0))
    m1_w = (arr_w[:, :, 0] > 180) & (arr_w[:, :, 1] < 100)
    m1_h = (arr_h[:, :, 0] > 180) & (arr_h[:, :, 1] < 100)
    assert m1_w.any() and m1_h.any(), "Candidate 1 marker missing in BEV"
    y1_w, x1_w = np.where(m1_w)
    y1_h, x1_h = np.where(m1_h)
    # World BEV: (2, 0) 在图像右侧 (x > 220)；Heading-Up BEV (朝东看): (2, 0) 在图像上方 (y < 180)
    assert float(x1_w.mean()) > 220.0, f"World BEV candidate 1 expected right, got x={x1_w.mean():.1f}"
    assert float(y1_h.mean()) < 180.0, f"Heading BEV candidate 1 expected top, got y={y1_h.mean():.1f}"
    print(f"[Test 30] PASS: World BEV (x={x1_w.mean():.1f}) vs Heading-Up BEV (y={y1_h.mean():.1f}) 朝向几何验证通过")


def test_31_holdout_split_disjoint_and_deterministic():
    """验证 build_scanrefer_holdout.py 严格零场景重叠、分层配比与跨场景均匀确定性抽样。"""
    from build_scanrefer_holdout import build_holdout_split

    dev_anno = [{'idx': i, 'scene_id': f'scene000{i}_00', 'object_id': '0', 'description': f'd{i}'} for i in range(5)]
    raw_val = []
    # 5 个 dev 场景 + 10 个未见场景（每个场景 1 条 unique + 2 条 multiple）
    for sc_i in range(15):
        sc = f'scene000{sc_i}_00' if sc_i < 10 else f'scene00{sc_i}_00'
        raw_val.append({'scene_id': sc, 'object_id': '0', 'object_name': 'bed', 'description': f'{sc} bed', 'ann_id': '0'})
        raw_val.append({'scene_id': sc, 'object_id': '1', 'object_name': 'chair', 'description': f'{sc} chair 1', 'ann_id': '1'})
        raw_val.append({'scene_id': sc, 'object_id': '2', 'object_name': 'chair', 'description': f'{sc} chair 2', 'ann_id': '2'})

    out1, sc1, mf1 = build_holdout_split(dev_anno, raw_val, n=20, seed=2026)
    out2, sc2, mf2 = build_holdout_split(dev_anno, raw_val, n=20, seed=2026)
    dev_sc = {x['scene_id'] for x in dev_anno}
    assert len(out1) == 20 and mf1['overlap_count'] == 0 and len(set(sc1) & dev_sc) == 0
    assert mf1['sha256'] == mf2['sha256'] and out1 == out2 and sc1 == sc2
    assert len(sc1) == 10, f"期望跨全部 10 个未见场景轮询采样，实际 {len(sc1)}"
    assert mf1['unique_count'] >= 5 and mf1['multiple_count'] >= 10
    print(f"[Test 31] PASS: Holdout 严格零重叠 (scenes={len(sc1)}, unique={mf1['unique_count']}, multiple={mf1['multiple_count']})")


def test_32_audit_validation_suites_exact():
    """验证 audit_validation_suites.py 全精度 IoU 边界、2x2 交互 CI 与 Nr3D 最近质心匹配兜底。"""
    import audit_validation_suites as avs

    # 1. 全精度 IoU 边界：体积交叠恰为 0.49996 < 0.5
    gt = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    p_below = [0.0, 0.0, 0.0, 0.49996, 1.0, 1.0]  # box strictly inside -> IoU == 0.49996
    p_exact = [0.0, 0.0, 0.0, 0.50000, 1.0, 1.0]
    assert abs(avs.iou_3d_exact(gt, p_below) - 0.49996) < 1e-9
    assert not (avs.iou_3d_exact(gt, p_below) >= 0.5)
    assert avs.iou_3d_exact(gt, p_exact) >= 0.5

    # 2. 2x2 交互风险差与场景聚类 bootstrap CI
    anno_mock = [{'scene_id': f's{i // 2}', 'gt_bbox': gt} for i in range(20)]
    h00 = [i % 4 == 0 for i in range(20)]     # 5/20 = 25%
    h10 = [i % 4 in (0, 1) for i in range(20)]  # 10/20 = 50% (+25pp)
    h01 = [i % 4 in (0, 2) for i in range(20)]  # 10/20 = 50% (+25pp)
    h11 = [i % 4 in (0, 1, 2, 3) for i in range(20)]  # 20/20 = 100% -> inter = +25pp
    inter = avs.interaction_2x2_bootstrap(anno_mock, h00, h10, h01, h11, n_boot=500, seed=42)
    assert abs(inter['interaction_pp'] - 25.0) < 1e-6
    assert inter['ci95_pp'][0] <= inter['interaction_pp'] <= inter['ci95_pp'][1]

    # 3. Nr3D 匹配：零 IoU 回退最近质心，正 IoU 选最大 IoU
    scene_boxes = [
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [5.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    ]
    assert avs.match_nr3d_id([5.1, 0.0, 0.0, 0.8, 0.8, 0.8], scene_boxes) == 1
    assert avs.match_nr3d_id([4.0, 0.0, 0.0, 0.2, 0.2, 0.2], scene_boxes) == 1
    print("[Test 32] PASS: 全精度 IoU 边界、2x2 交互 CI 与 Nr3D 实例匹配验证通过")


def test_33_suite_a_ablation_scripts_smoke():
    """验证 ablate_clustering_frontend.py 与 ablate_matched_pool.py 端到端接口与 4 臂消融调用链。"""
    import tempfile
    from PIL import Image
    from ablate_clustering_frontend import cluster_masks_aabb_baseline
    from ablate_matched_pool import ARM_SPECS, _build_inst_from_pool, load_pool_item
    from e2e_harness_eval import _dump_candidate_pool
    from gt_b4_harness import ask_b4_ablation, build_spatial_table

    rng = np.random.default_rng(7)
    # 1. 同掩码 AABB 连通分量聚类：2 个重叠帧的物体 A + 1 个分离物体 B
    pts_a0 = rng.uniform([-0.2, -0.2, 0.0], [0.2, 0.2, 0.8], size=(60, 3)).astype(np.float32)
    pts_a1 = rng.uniform([-0.18, -0.18, 0.02], [0.22, 0.22, 0.82], size=(60, 3)).astype(np.float32)
    pts_b0 = rng.uniform([2.0, -0.2, 0.0], [2.4, 0.2, 0.8], size=(60, 3)).astype(np.float32)
    mask_nodes = [
        {'frame_idx': 0, 'local_id': 0, 'pts': pts_a0, 'score': 0.9},
        {'frame_idx': 1, 'local_id': 0, 'pts': pts_a1, 'score': 0.88},
        {'frame_idx': 0, 'local_id': 1, 'pts': pts_b0, 'score': 0.85},
    ]
    aabb_clusters = cluster_masks_aabb_baseline(mask_nodes, iou_thresh=0.25, max_clusters=14, clean_mode='strict')
    assert len(aabb_clusters) == 2, f"期望 2 个 AABB 簇，实际 {len(aabb_clusters)}"
    assert sorted(c['n_frames'] for c in aabb_clusters) == [1, 2]

    # 2. 冻结候选池 dump -> 重建 -> 2x2 后端 4 臂调用链
    with tempfile.TemporaryDirectory() as tmp:
        pool_dir = os.path.join(tmp, 'pool')
        fp_src = os.path.join(tmp, 'fp.jpg')
        gal_src = os.path.join(tmp, 'gal.jpg')
        Image.new('RGB', (120, 90), (40, 40, 40)).save(fp_src)
        Image.new('RGB', (120, 90), (60, 60, 60)).save(gal_src)

        axis = np.eye(4, dtype=np.float64)
        T_cam = _make_camera_pose([0.0, -2.5, 1.2], [0.5, 0.0, 0.5])
        sc_data = {
            'pts_scene': np.vstack([pts_a0, pts_b0]),
            'cols_scene': np.full((len(pts_a0) + len(pts_b0), 3), 120, dtype=np.uint8),
        }
        info = {'colorWidth': 640, 'colorHeight': 480, 'fx_color': 500.0, 'fy_color': 500.0, 'mx_color': 320.0, 'my_color': 240.0}
        clusters_dump = [
            {'bbox': [0.0, 0.0, 0.4, 0.4, 0.4, 0.8], 'pts_aligned': pts_a0, 'n_frames': 2, 'mean_score': 0.9, 'seg_prompt': 'chair'},
            {'bbox': [2.2, 0.0, 0.4, 0.4, 0.4, 0.8], 'pts_aligned': pts_b0, 'n_frames': 1, 'mean_score': 0.85, 'seg_prompt': 'chair'},
        ]
        _dump_candidate_pool(
            pool_dir, 5, 'scene0000_00', 'the chair on the left', 'chair', ['table'], ['table'],
            clusters_dump, {'table': []}, sc_data, info, axis,
            best_frame={'rgb_path': fp_src, 'T': T_cam}, alt_frame=None, fp_path=fp_src, gal_path=gal_src,
        )
        meta, npz = load_pool_item(pool_dir, 5)
        try:
            assert 'gt_bbox' not in meta and os.path.exists(os.path.join(pool_dir, meta['fp_img']))
            inst_dict, order = _build_inst_from_pool(meta, npz)
            assert order == [1, 2]

            wbev_p = os.path.join(tmp, 'wbev.jpg')
            hbev_p = os.path.join(tmp, 'hbev.jpg')
            render_heading_bev(npz['pts_scene'], npz['cols_scene'], inst_dict, order, 'chair', npz['T_best'], npz['axis'], size=200, info=meta['info'], world_frame=True).save(wbev_p)
            render_heading_bev(npz['pts_scene'], npz['cols_scene'], inst_dict, order, 'chair', npz['T_best'], npz['axis'], size=200, info=meta['info'], world_frame=False).save(hbev_p)
            tbl = build_spatial_table(npz['pts_scene'], inst_dict, order, 'chair', npz['T_best'], npz['axis'], info=meta['info'])
        finally:
            npz.close()

        seen_calls = []

        class _MockClient:
            def response(self, msgs):
                seen_calls.append(msgs[1]['content'][-1]['text'])
                return '{"pick": 2, "reason": "ok"}'

        mc = _MockClient()
        for arm, (bev_mode, use_tbl) in ARM_SPECS.items():
            bev_p = wbev_p if bev_mode == 'world' else hbev_p
            pk, why = ask_b4_ablation(
                mc, os.path.join(pool_dir, meta['fp_img']), bev_p, tbl,
                meta['description'], len(order), gallery_path=os.path.join(pool_dir, meta['gal_img']),
                bev_mode=bev_mode, use_table=use_tbl,
            )
            assert pk == 2 and why == 'ok', f"arm={arm} pick 异常: {(pk, why)}"
        assert len(seen_calls) == 4
        assert '3D Spatial Summary' not in seen_calls[0] and '3D Spatial Summary' in seen_calls[2]
    print("[Test 33] PASS: Suite A 聚类与 4 臂消融端到端接口验证通过")


def test_34_tab_base_bbox_parser_rejects_path_digits():
    """验证 run_benchmark 框解析拒绝路径数字与越界伪框，并校验技能目录断言。"""
    import json
    import tempfile
    from run_benchmark import (
        extract_pred_bbox_from_history,
        is_plausible_3d_bbox,
        parse_pred_bbox,
        resolve_and_verify_skill_dir,
    )

    hist_path_leak = [
        {"role": "assistant", "content": "Action: Tool Call: segment_target({\"img\": \"/root/autodl-tmp/scannet-frames/scene0645_00/00213.jpg\", \"id\": 0})"},
        {"role": "assistant", "content": "Action: Finish[The 3D point cloud saved to /root/autodl-tmp/eval_workspace_nr3d/q000/pred_pcd.ply.]"},
    ]
    assert extract_pred_bbox_from_history(hist_path_leak) is None

    hist_zero = [{"role": "assistant", "content": "Observation: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]"}]
    assert extract_pred_bbox_from_history(hist_zero) is None

    assert not is_plausible_3d_bbox([568.0, 0.0, 85.0, 1.0, 3.0, 29.0])
    assert not is_plausible_3d_bbox([1.0, 2.0, 0.5, -0.2, 0.5, 0.5])
    assert is_plausible_3d_bbox([-0.296, 4.019, 1.107, 0.233, 0.386, 0.516])

    hist_valid = [
        {"role": "assistant", "content": "Observation: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]"},
        {"role": "assistant", "content": [{"type": "text", "text": "Action: Finish[The 3D bounding box is [-0.296, 4.019, 1.107, 2.33e-1, 0.386, 0.516].]"}]},
    ]
    got = extract_pred_bbox_from_history(hist_valid)
    assert got is not None and got.shape == (6,)
    assert np.allclose(got, [-0.296, 4.019, 1.107, 0.233, 0.386, 0.516], atol=1e-6)

    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, 'chat_history.json'), 'w', encoding='utf-8') as f:
            json.dump(hist_valid, f)
        got_file = parse_pred_bbox(td)
        assert got_file is not None and np.allclose(got_file, got, atol=1e-6)

        with open(os.path.join(td, 'chat_history.json'), 'w', encoding='utf-8') as f:
            json.dump(hist_path_leak, f)
        assert parse_pred_bbox(td) is None

        try:
            resolve_and_verify_skill_dir(td)
            raise AssertionError("空目录应当抛出 RuntimeError")
        except RuntimeError:
            pass

    real_repo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'TAB-Agent'))
    skill_dir = resolve_and_verify_skill_dir(real_repo)
    assert os.path.isfile(os.path.join(skill_dir, '3d_visual_grounding', 'SKILL.md'))
    print("[Test 34] PASS: TAB-Base 框解析抗路径数字污染与技能目录断言验证通过")


def test_35_suite_base_scripts_cwd_and_lf_guard():
    """静态检查 run_benchmark.py 与 Suite B/C 启动脚本的 LF 换行、切目录与技能库硬断言。"""
    cloud_dir = os.path.dirname(os.path.abspath(__file__))
    for sh_name in ('run_suite_b_holdout.sh', 'run_suite_c_nr3d.sh'):
        p = os.path.join(cloud_dir, sh_name)
        raw = open(p, 'rb').read()
        assert b'\r' not in raw, f"{sh_name} 含非法 CRLF"
        txt = raw.decode('utf-8')
        assert 'cd "$TAB_DIR"' in txt, f"{sh_name} 缺少 cd \"$TAB_DIR\""

    rb_path = os.path.join(cloud_dir, 'run_benchmark.py')
    rb_raw = open(rb_path, 'rb').read()
    assert b'\r' not in rb_raw, "run_benchmark.py 含非法 CRLF"
    rb_txt = rb_raw.decode('utf-8')
    for token in ('os.chdir(REPO)', 'resolve_and_verify_skill_dir', 'skill_dir=skill_dir', 'get_skill_registry_text()'):
        assert token in rb_txt, f"run_benchmark.py 缺少关键防护: {token}"
    print("[Test 35] PASS: Suite B/C 脚本切目录、LF 换行与技能加载强校验静态检查通过")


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
    test_p0_p1_protocol_and_bev_counterexamples()
    test_m1_strict_vc_and_m2_frozen_expansion()
    test_14_gentle_clean_and_leg_preservation()
    test_15_monotonic_m2_slot_protection()
    test_16_gated_capped_m2_selection()
    test_17_core_complete_anti_shrink_guard()
    test_18_finalist_wide_context_grid_layout()
    test_19_query_normalization_and_bad_targets()
    test_20_m2_gallery_frame_visibility()
    test_21_parse_query_generic_retry()
    test_22_zero_multiview_m2_gate()
    test_23_direct_finalist_max4_and_no_tiebreak()
    test_24_shortlist_deterministic_padding()
    test_25_core_preserve_orig_and_xy_guard()
    test_26_complementary_view_frame_selection()
    test_27_dual_view_verify_agreement_and_rescue()
    test_28_natural_shortlist_max_k3_no_forced_4()
    test_29_dual_view_always_and_alt_fp_h2h()
    test_30_world_vs_heading_bev_geometry()
    test_31_holdout_split_disjoint_and_deterministic()
    test_32_audit_validation_suites_exact()
    test_33_suite_a_ablation_scripts_smoke()
    test_34_tab_base_bbox_parser_rejects_path_digits()
    test_35_suite_base_scripts_cwd_and_lf_guard()
    print("ALL_VIEW_CONSENSUS_TESTS_PASSED")
