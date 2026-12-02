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
    fuse_rgbd_scene_cloud,
    project_aligned_to_frame,
)
from gt_b4_harness import render_heading_bev  # noqa: E402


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


if __name__ == '__main__':
    test_cross_view_non_overlapping_and_sibling_separation()
    test_real_rgbd_fusion_bev()
    print("ALL_VIEW_CONSENSUS_TESTS_PASSED")
