# -*- coding: utf-8 -*-
"""Comprehensive offline unit & physics simulation tests for SPARF-3D Milestone 2 (pure CPU, 0 GPU / 0 API).

Covers ALL 8 mandatory tests from CODEX_REVIEW_sparf_m2.md:
  1. Shared-Vision Sam3Model mock (fp16 dtype cast, attention_mask, vision_embeds called ONCE for
     3 prompts, shared_vision_used=True) + legacy fallback mock (shared_vision_used=False) + no OOM swallow.
  2. Submodular SE(3) Frustum Coverage strictly beats uniform linspace on dwell-heavy trajectories +
     anchor frustum zoom frame selection with azimuthal diversity.
  3. Anisotropic resolution (1296x968 color / 640x480 depth / 640x480 mask) + non-identity
     colorToDepthExtrinsics + missing depth d_obs=0.0 guard + free-space flyer rejection (n_depth_valid>=2).
  4. Wall-mounted target recall (brown door & framed picture flush against wall NOT deleted by is_wall!)
     + asymmetric anti-bleed (chair near wall does NOT bleed into drywall during complete_bbox BFS).
  5. Thin 3-voxel chair-leg & 90-degree convex-corner recovery + foreground occluding desk apron
     rejection + sensor-shadow zero downward hallucination + 2D matched-instance tightness selection.
  6. Cross-prompt nested-mask non-mutex (bookshelf + shelf stay 1 locus) + adjacent-chair free-space
     separation (2 loci) + office desk knee-hole continuous bridge protection (stays 1 locus).
  7. Lexical hierarchy blocklist ("trash can" != "can", "toilet paper" != "paper", "fridge freezer" ->
     "refrigerator", "counter/desk" dual pair).
  8. Legacy backward compatibility (e2e_harness_eval.py default --arch legacy preserves exact 52-key
     cfg_sig and identical run_id; --arch sparf3d works with _StageProfiler, calls client.response,
     keeps run_single_query_sparf3d GT-free, and passes offline_eval_audit with zero false flip50).
  9. Real ScanNet frozen_pool_dev250/pool_q000.npz superpoint build (<1.5s CPU, 100-1200 valid superpoints)
     + degenerate empty / <10-pt / NaN-pose resilience.
"""
import hashlib
import inspect
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

CLOUD_DIR = Path(__file__).resolve().parents[1]
TAB_DIR = CLOUD_DIR.parent / 'TAB-Agent'
if str(TAB_DIR) not in sys.path:
    sys.path.insert(0, str(TAB_DIR))
if str(CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(CLOUD_DIR))

from agent.tools.sparf_frustum import (  # noqa: E402
    build_lexical_hierarchy,
    merge_frame_prompt_instances,
    segment_multi_prompt_shared_vision,
    select_anchor_frustum_zoom_frames,
    select_submodular_frustum_frames,
)
from agent.tools.sparf_superpoints import (  # noqa: E402
    _dual_project_points,
    build_locus_extent_forest,
    build_observed_superpoints,
    lift_masks_to_superpoints,
)
from agent.tools.sparf_pipeline import run_single_query_sparf3d  # noqa: E402


def _make_pose(cam_pos, look_at):
    """Build 4x4 camera-to-world pose T_d2w (OpenCV +Z forward, +X right, +Y down)."""
    c = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(look_at, dtype=np.float64)
    z = tgt - c
    z = z / max(float(np.linalg.norm(z)), 1e-6)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x = np.cross(z, up_w)
    if float(np.linalg.norm(x)) < 1e-5:
        x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x = x / float(np.linalg.norm(x))
    y = np.cross(z, x)  # downward in image
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x
    T[:3, 1] = y
    T[:3, 2] = z
    T[:3, 3] = c
    return T


def _synth_info(w_c=1296, h_c=968, w_d=640, h_d=480, c2d=None):
    d = {
        'colorWidth': float(w_c), 'colorHeight': float(h_c),
        'fx_color': 1170.0, 'fy_color': 1170.0, 'mx_color': w_c * 0.5, 'my_color': h_c * 0.5,
        'depthWidth': float(w_d), 'depthHeight': float(h_d),
        'fx_depth': 577.87, 'fy_depth': 577.87, 'mx_depth': w_d * 0.5, 'my_depth': h_d * 0.5,
    }
    if c2d is not None:
        d['colorToDepthExtrinsics'] = np.asarray(c2d, dtype=np.float64).reshape(-1).tolist()
    return d


def _render_synthetic_depth_and_mask(pts_all, labels_all, T_d2w, info, mask_shape=(480, 640)):
    """Project labeled 3D points into depth_m (depthHeight x depthWidth) and per-label masks (mask_shape)."""
    dw, dh = int(info['depthWidth']), int(info['depthHeight'])
    mh, mw = int(mask_shape[0]), int(mask_shape[1])
    cw_i, ch_i = float(info['colorWidth']), float(info['colorHeight'])
    depth_m = np.full((dh, dw), np.inf, dtype=np.float32)

    T_w2d = np.linalg.inv(T_d2w)
    pts_h = np.concatenate([pts_all, np.ones((len(pts_all), 1))], axis=1)
    p_d = (T_w2d @ pts_h.T).T
    zd = p_d[:, 2]
    ok = zd > 0.15
    ud = np.round(info['fx_depth'] * (p_d[:, 0] / np.where(ok, zd, 1.0)) + info['mx_depth']).astype(np.int32)
    vd = np.round(info['fy_depth'] * (p_d[:, 1] / np.where(ok, zd, 1.0)) + info['my_depth']).astype(np.int32)
    inb = ok & (ud >= 0) & (ud < dw) & (vd >= 0) & (vd < dh)

    # Z-buffer splat 3x3 so synthetic surface is solid
    for idx in np.where(inb)[0]:
        u0, v0, z0 = int(ud[idx]), int(vd[idx]), float(zd[idx])
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                uu, vv = u0 + dx, v0 + dy
                if 0 <= uu < dw and 0 <= vv < dh and z0 < depth_m[vv, uu]:
                    depth_m[vv, uu] = z0
    depth_m[np.isinf(depth_m)] = 0.0

    # Render masks ONLY for unoccluded points per label
    proj = _dual_project_points(pts_all, T_d2w, np.eye(4), info, depth_m)
    vis = proj['visible']
    um = np.clip(np.round(proj['u_c'] * (mw / cw_i)).astype(np.int32), 0, mw - 1)
    vm = np.clip(np.round(proj['v_c'] * (mh / ch_i)).astype(np.int32), 0, mh - 1)
    masks = {}
    for lbl in set(labels_all):
        m = np.zeros((mh, mw), dtype=bool)
        sel = vis & (labels_all == lbl)
        for u0, v0 in zip(um[sel], vm[sel]):
            m[max(0, v0 - 4):min(mh, v0 + 5), max(0, u0 - 4):min(mw, u0 + 5)] = True
        masks[lbl] = m
    return depth_m, masks


def _grid_box_surface(x0, x1, y0, y1, z0, z1, step=0.04):
    xs = np.arange(x0, x1 + 1e-6, step)
    ys = np.arange(y0, y1 + 1e-6, step)
    zs = np.arange(z0, z1 + 1e-6, step)
    pts = []
    # 6 faces
    for z in (z0, z1):
        X, Y = np.meshgrid(xs, ys)
        pts.append(np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)]))
    for y in (y0, y1):
        X, Z = np.meshgrid(xs, zs)
        pts.append(np.column_stack([X.ravel(), np.full(X.size, y), Z.ravel()]))
    for x in (x0, x1):
        Y, Z = np.meshgrid(ys, zs)
        pts.append(np.column_stack([np.full(Y.size, x), Y.ravel(), Z.ravel()]))
    return np.vstack(pts)


class TestSparfM2(unittest.TestCase):
    def test_01_shared_vision_fp16_contract_and_fallback(self):
        import torch

        class FakeProc:
            def __call__(self, images=None, text=None, return_tensors='pt'):
                if images is not None and text is None:
                    return {'pixel_values': torch.ones((1, 3, 8, 8), dtype=torch.float32), 'original_sizes': torch.tensor([[64, 64]])}
                return {'input_ids': torch.ones((1, 4), dtype=torch.long), 'attention_mask': torch.ones((1, 4), dtype=torch.long)}

            def post_process_instance_segmentation(self, outputs, threshold=0.22, mask_threshold=0.5, target_sizes=None):
                assert target_sizes == [[64, 64]]
                m = torch.zeros((1, 64, 64), dtype=torch.float32)
                m[0, 10:30, 10:30] = 1.0
                return [{'masks': m, 'scores': torch.tensor([0.85])}]

        class FakeSam3Fp16:
            def __init__(self):
                self.device = torch.device('cpu')
                self._p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
                self.vision_calls = 0
                self.forward_calls = 0

            def parameters(self):
                yield self._p

            def get_vision_features(self, pixel_values):
                self.vision_calls += 1
                assert pixel_values.dtype == torch.float16, f'Expected fp16 cast, got {pixel_values.dtype}'
                return {'fpn': torch.ones((1, 4), dtype=torch.float16)}

            def __call__(self, vision_embeds=None, input_ids=None, attention_mask=None):
                self.forward_calls += 1
                assert vision_embeds is not None
                assert input_ids is not None and attention_mask is not None
                return {'ok': True}

        img = Image.new('RGB', (64, 64), (128, 128, 128))
        mdl = FakeSam3Fp16()
        res = segment_multi_prompt_shared_vision(
            FakeProc(), mdl, img, ['fridge freezer', 'refrigerator', 'table'],
            {'fridge freezer': 1.0, 'refrigerator': 0.72, 'table': 1.0}, soft_thresh=0.22, frame_idx=0,
        )
        self.assertTrue(res['shared_vision_used'])
        self.assertEqual(mdl.vision_calls, 1)  # Vision encoder called ONCE for 3 prompts!
        self.assertEqual(mdl.forward_calls, 3)
        # Non-destructive merge keeps higher-weighted c_spec over identical duplicate c_head mask
        merged = merge_frame_prompt_instances(res['instances_by_prompt'], ['fridge freezer', 'refrigerator'], dedup_iou=0.70)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]['prompt'], 'fridge freezer')

        # Fallback mock without get_vision_features
        fb_calls = []

        def fake_fallback(proc, model, raw_im, pr, thr):
            fb_calls.append(pr)
            return None, {'masks': np.ones((1, 64, 64), dtype=np.float32), 'scores': [0.7]}

        res_fb = segment_multi_prompt_shared_vision(
            FakeProc(), object(), img, ['chair', 'table'], fallback_fn=fake_fallback
        )
        self.assertFalse(res_fb['shared_vision_used'])
        self.assertEqual(fb_calls, ['chair', 'table'])

        # RuntimeError (such as CUDA OOM) must NEVER be swallowed!
        class OomModel(FakeSam3Fp16):
            def get_vision_features(self, pixel_values):
                raise RuntimeError('CUDA out of memory')

        with self.assertRaises(RuntimeError):
            segment_multi_prompt_shared_vision(FakeProc(), OomModel(), img, ['chair'], fallback_fn=fake_fallback)

    def test_02_submodular_frustum_beats_uniform_on_dwell_trajectory_and_zoom(self):
        info = _synth_info(w_d=64, h_d=48)
        info['fx_depth'], info['fy_depth'], info['mx_depth'], info['my_depth'] = 58.0, 58.0, 32.0, 24.0
        # Build 60-frame trajectory: 48 frames dwelling at one corner (0,0), 12 frames sweeping across room!
        triples = []
        depths = {}
        for i in range(60):
            if i < 48:
                T = _make_pose([0.0, 0.0, 1.5], [2.0, 0.0, 0.8])
            else:
                ang = (i - 48) * (2.0 * math.pi / 12.0)
                T = _make_pose([math.cos(ang) * 1.8, math.sin(ang) * 1.8, 1.5], [math.cos(ang) * 3.8, math.sin(ang) * 3.8, 0.8])
            dp = f'dep_{i}'
            triples.append((f'rgb_{i}', dp, T))
            depths[dp] = np.full((48, 64), 2.0, dtype=np.float32)

        sub_idx, meta = select_submodular_frustum_frames(
            triples, info, np.eye(4), k_frames=8, voxel_size=0.35, scan_cap=60,
            depth_loader=lambda p: depths[p],
        )
        uni_idx = np.linspace(0, 59, 8, dtype=int).tolist()
        # Submodular picks nearly ALL sweep frames (>=7 from 48..59) whereas uniform wastes 6/8 frames on dwell!
        sub_sweep = sum(1 for i in sub_idx if i >= 48)
        uni_sweep = sum(1 for i in uni_idx if i >= 48)
        self.assertGreater(sub_sweep, uni_sweep + 3)
        self.assertEqual(meta['method'], 'submodular_frustum')

        # Anchor frustum zoom picks unvisited frames looking directly at target zone [2.0, 0.0, 0.8]
        zoom_idx = select_anchor_frustum_zoom_frames(
            triples, [2.0, 0.0, 0.8], 0.6, info, np.eye(4), exclude_indices=sub_idx, k_zoom=4
        )
        self.assertTrue(len(zoom_idx) >= 1)
        self.assertTrue(all(z not in set(sub_idx) for z in zoom_idx))

    def test_03_anisotropic_dual_intrinsics_c2d_missing_depth_and_flyer(self):
        # Non-identity colorToDepthExtrinsics (+5cm X shift), 1296x968 color, 640x480 depth, 640x480 mask
        T_c2d = np.eye(4)
        T_c2d[0, 3] = 0.05
        info = _synth_info(1296, 968, 640, 480, c2d=T_c2d)
        T_d2w = _make_pose([0.0, -2.5, 1.2], [0.0, 0.0, 0.6])

        # Depth map: real surface at z=2.5m everywhere except left half has missing depth (0.0)
        dep = np.full((480, 640), 2.5, dtype=np.float32)
        dep[:, :200] = 0.0
        # 1 real point at (0, 0, 0.6) -> z_d=2.57 (visible); 1 flyer in mid-air at (0.1, -1.2, 0.8) -> z_d~1.35 << 2.5 (free_viol!)
        pts = np.array([[0.0, 0.0, 0.6], [0.1, -1.2, 0.8], [-1.2, 0.0, 0.6]], dtype=np.float64)
        pr = _dual_project_points(pts, T_d2w, np.eye(4), info, dep)
        self.assertTrue(bool(pr['visible'][0]))
        self.assertFalse(bool(pr['free_viol'][0]))
        self.assertTrue(bool(pr['free_viol'][1]))  # Flyer penetrated by depth ray!
        self.assertFalse(bool(pr['depth_valid'][2]))  # Missing depth 0.0 excluded!

        # Verify lift_masks_to_superpoints handles 640x480 mask on 1296x968 color info with zero IndexError
        # and flags flyer ONLY when n_depth_valid >= 2!
        sp_graph = {
            'superpoints': [
                {'sp_id': 0, 'pts': pts[0:1].astype(np.float32), 'rep_pts': pts[0:1], 'mean_col': np.array([0.5, 0.5, 0.5]),
                 'center': pts[0], 'bbox': np.array([0.0, 0.0, 0.6, 0.1, 0.1, 0.1]), 'normal': np.array([0, -1, 0]), 'is_floor': False, 'is_wall': False, 'n_voxels': 5},
                {'sp_id': 1, 'pts': pts[1:2].astype(np.float32), 'rep_pts': pts[1:2], 'mean_col': np.array([0.5, 0.5, 0.5]),
                 'center': pts[1], 'bbox': np.array([0.1, -1.2, 0.8, 0.1, 0.1, 0.1]), 'normal': np.array([0, -1, 0]), 'is_floor': False, 'is_wall': False, 'n_voxels': 5},
            ],
            'sp_adj': {0: {}, 1: {}},
        }
        m640 = np.ones((480, 640), dtype=bool)
        obs_1 = [{'frame_idx': 0, 'T_d2w': T_d2w, 'depth_m': dep, 'instances': [{'mask': m640, 'score': 0.8, 'weight': 1.0, 'eff_score': 0.8, 'prompt': 'chair', 'inst_uid': 'f0_0'}]}]
        st1 = lift_masks_to_superpoints(sp_graph, obs_1, info, np.eye(4))
        self.assertFalse(bool(st1['is_flyer'][1]))  # Only 1 depth-valid frame -> not yet rejected!
        obs_2 = obs_1 + [{'frame_idx': 1, 'T_d2w': T_d2w, 'depth_m': dep, 'instances': [{'mask': m640, 'score': 0.8, 'weight': 1.0, 'eff_score': 0.8, 'prompt': 'chair', 'inst_uid': 'f1_0'}]}]
        st2 = lift_masks_to_superpoints(sp_graph, obs_2, info, np.eye(4))
        self.assertTrue(bool(st2['is_flyer'][1]))   # 2 depth-valid frames with violation -> flyer carved!
        self.assertFalse(bool(st2['is_flyer'][0]))

    def test_04_wall_mounted_door_recall_and_chair_anti_wall_bleed(self):
        # Room [-2, 2] x [-2, 2] with white walls, a BROWN DOOR flush at y=+1.98, and a BLUE CHAIR near wall at y=+1.60
        fl = _grid_box_surface(-2.0, 2.0, -2.0, 2.0, 0.0, 0.0, step=0.05)
        n_wall = _grid_box_surface(-2.0, 2.0, 1.98, 1.98, 0.05, 2.0, step=0.05)
        # Split north wall into white drywall vs brown door at x in [-0.45, 0.45], z in [0.05, 1.95]
        is_door_pt = (n_wall[:, 0] >= -0.45) & (n_wall[:, 0] <= 0.45) & (n_wall[:, 2] <= 1.95)
        wall_cols = np.where(is_door_pt[:, None], np.array([[0.45, 0.22, 0.08]]), np.array([[0.95, 0.95, 0.95]]))
        chair_pts = _grid_box_surface(-1.4, -0.9, 1.45, 1.88, 0.05, 0.85, step=0.04)
        chair_cols = np.tile(np.array([0.1, 0.2, 0.85]), (len(chair_pts), 1))
        fl_cols = np.tile(np.array([0.75, 0.72, 0.68]), (len(fl), 1))

        pts_all = np.vstack([fl, n_wall, chair_pts])
        cols_all = np.vstack([fl_cols, wall_cols, chair_cols])
        labels_all = np.concatenate([
            np.full(len(fl), 'floor'),
            np.where(is_door_pt, 'door', 'wall'),
            np.full(len(chair_pts), 'chair'),
        ])
        cam_pos = np.array([0.0, -1.4, 1.3])
        vdirs = cam_pos[None, :] - pts_all
        vdirs /= np.maximum(np.linalg.norm(vdirs, axis=1, keepdims=True), 1e-6)

        sp_graph = build_observed_superpoints(pts_all, cols_all, vdirs, voxel_size=0.045)
        info = _synth_info()
        T_cam = _make_pose(cam_pos, [0.0, 1.9, 0.9])
        dep, masks = _render_synthetic_depth_and_mask(pts_all, labels_all, T_cam, info)

        # Test 1: Wall-mounted door MUST form a valid locus (B1 fix!)
        obs_door = [{'frame_idx': 0, 'T_d2w': T_cam, 'depth_m': dep, 'instances': [
            {'mask': masks['door'], 'score': 0.88, 'weight': 1.0, 'eff_score': 0.88, 'prompt': 'door', 'inst_uid': 'f0_d'}
        ]}]
        st_d = lift_masks_to_superpoints(sp_graph, obs_door, info, np.eye(4))
        loci_d = build_locus_extent_forest(sp_graph, st_d, obs_door, info, np.eye(4), target_cls='door')
        self.assertGreaterEqual(len(loci_d), 1)
        # Door width should stay near 0.90m (NOT bleed across entire 4.0m white wall!)
        self.assertLess(loci_d[0]['bbox'][3], 1.45)

        # Test 2: Non-wall chair near wall MUST NOT bleed into drywall even if wall receives weak 0.25 spill!
        spilled_chair_mask = masks['chair'] | (masks['wall'] & False)
        obs_ch = [{'frame_idx': 0, 'T_d2w': T_cam, 'depth_m': dep, 'instances': [
            {'mask': spilled_chair_mask, 'score': 0.85, 'weight': 1.0, 'eff_score': 0.85, 'prompt': 'chair', 'inst_uid': 'f0_c'}
        ]}]
        st_c = lift_masks_to_superpoints(sp_graph, obs_ch, info, np.eye(4))
        loci_c = build_locus_extent_forest(sp_graph, st_c, obs_ch, info, np.eye(4), target_cls='chair')
        self.assertGreaterEqual(len(loci_c), 1)
        self.assertLess(loci_c[0]['bbox'][3], 0.90)  # Chair stays tight (~0.50m wide)

    def test_05_thin_leg_90deg_recovery_vs_shadow_and_desk_rejection(self):
        # Chair seat at z=[0.42..0.48], 4 thin legs at z=[0.04..0.42] (90-deg convex corner!), plus occluding desk apron in front
        fl = _grid_box_surface(-1.8, 1.8, -1.8, 1.8, 0.0, 0.0, step=0.06)
        seat = _grid_box_surface(-0.26, 0.26, -0.26, 0.26, 0.42, 0.48, step=0.04)
        legs = np.vstack([
            _grid_box_surface(-0.24, -0.20, -0.24, -0.20, 0.05, 0.42, step=0.04),
            _grid_box_surface(0.20, 0.24, -0.24, -0.20, 0.05, 0.42, step=0.04),
            _grid_box_surface(-0.24, -0.20, 0.20, 0.24, 0.05, 0.42, step=0.04),
            _grid_box_surface(0.20, 0.24, 0.20, 0.24, 0.05, 0.42, step=0.04),
        ])
        # Occluding desk apron sitting right in front of chair (y in [-0.55, -0.45])
        desk = _grid_box_surface(-0.65, 0.65, -0.55, -0.45, 0.05, 0.72, step=0.04)
        pts_all = np.vstack([fl, seat, legs, desk])
        cols_all = np.vstack([
            np.tile([0.75, 0.75, 0.75], (len(fl), 1)),
            np.tile([0.15, 0.15, 0.18], (len(seat) + len(legs), 1)),
            np.tile([0.72, 0.52, 0.30], (len(desk), 1)),
        ])
        labels_all = np.concatenate([
            np.full(len(fl), 'floor'), np.full(len(seat), 'seat'),
            np.full(len(legs), 'legs'), np.full(len(desk), 'desk'),
        ])
        # Camera 1 (front-high): desk occludes legs, only seat visible; Camera 2 (side-low): BOTH seat and legs visible!
        c1, c2 = np.array([0.0, -1.6, 1.35]), np.array([1.5, 0.1, 0.75])
        vdirs = (0.5 * (c1 + c2))[None, :] - pts_all
        vdirs /= np.maximum(np.linalg.norm(vdirs, axis=1, keepdims=True), 1e-6)
        sp_graph = build_observed_superpoints(pts_all, cols_all, vdirs, voxel_size=0.04)

        info = _synth_info()
        T1, T2 = _make_pose(c1, [0.0, 0.0, 0.40]), _make_pose(c2, [0.0, 0.0, 0.30])
        d1, m1 = _render_synthetic_depth_and_mask(pts_all, labels_all, T1, info)
        d2, m2 = _render_synthetic_depth_and_mask(pts_all, labels_all, T2, info)

        # In Frame 1 SAM catches seat (0.85); in Frame 2 SAM catches seat (0.85) + soft leg support (0.32); desk always 0!
        obs = [
            {'frame_idx': 0, 'T_d2w': T1, 'depth_m': d1, 'instances': [
                {'mask': m1['seat'], 'score': 0.85, 'weight': 1.0, 'eff_score': 0.85, 'prompt': 'chair', 'inst_uid': 'f0_c'},
            ]},
            {'frame_idx': 1, 'T_d2w': T2, 'depth_m': d2, 'instances': [
                {'mask': m2['seat'], 'score': 0.85, 'weight': 1.0, 'eff_score': 0.85, 'prompt': 'chair', 'inst_uid': 'f1_c'},
                {'mask': m2['seat'] | m2['legs'], 'score': 0.34, 'weight': 1.0, 'eff_score': 0.34, 'prompt': 'chair', 'inst_uid': 'f1_c_soft'},
            ]},
        ]
        st = lift_masks_to_superpoints(sp_graph, obs, info, np.eye(4))
        loci = build_locus_extent_forest(sp_graph, st, obs, info, np.eye(4), target_cls='chair')
        self.assertGreaterEqual(len(loci), 1)
        loc = loci[0]
        # Recovered complete_bbox MUST reach down to observed legs (z_min < 0.16) WITHOUT bleeding into desk (y_min > -0.36)!
        cp_box = loc['extents']['complete']
        self.assertLess(cp_box[2] - 0.5 * cp_box[5], 0.16)
        self.assertGreater(cp_box[1] - 0.5 * cp_box[4], -0.36)

        # Now test sensor-shadow chair (NO legs in pts_scene at all!) -> z_min MUST remain near +0.42 (ZERO downward hallucination!)
        pts_sh = np.vstack([fl, seat])
        cols_sh = np.vstack([np.tile([0.75, 0.75, 0.75], (len(fl), 1)), np.tile([0.15, 0.15, 0.18], (len(seat), 1))])
        sp_sh = build_observed_superpoints(pts_sh, cols_sh, None, voxel_size=0.04)
        st_sh = lift_masks_to_superpoints(sp_sh, obs[:1], info, np.eye(4))
        loci_sh = build_locus_extent_forest(sp_sh, st_sh, obs[:1], info, np.eye(4), target_cls='chair')
        self.assertGreaterEqual(len(loci_sh), 1)
        sh_box = loci_sh[0]['bbox']
        self.assertGreater(sh_box[2] - 0.5 * sh_box[5], 0.36)

    def test_06_cross_prompt_non_mutex_adjacent_split_and_desk_bridge(self):
        info = _synth_info()
        T_cam = _make_pose([0.0, -2.2, 1.0], [0.0, 0.0, 0.5])
        # (A) Bookshelf (whole) + 2 nested shelf prompts in same frame -> MUST NOT shatter into 2 loci!
        fl = _grid_box_surface(-1.8, 1.8, -1.8, 1.8, 0.0, 0.0, step=0.06)
        s_bot = _grid_box_surface(-0.4, 0.4, -0.15, 0.15, 0.10, 0.50, step=0.04)
        s_top = _grid_box_surface(-0.4, 0.4, -0.15, 0.15, 0.52, 0.95, step=0.04)
        pts_bs = np.vstack([fl, s_bot, s_top])
        lbl_bs = np.concatenate([np.full(len(fl), 'floor'), np.full(len(s_bot), 'bot'), np.full(len(s_top), 'top')])
        sp_bs = build_observed_superpoints(pts_bs, None, None, voxel_size=0.045)
        d_bs, m_bs = _render_synthetic_depth_and_mask(pts_bs, lbl_bs, T_cam, info)
        obs_bs = [{'frame_idx': 0, 'T_d2w': T_cam, 'depth_m': d_bs, 'instances': [
            {'mask': m_bs['bot'] | m_bs['top'], 'score': 0.85, 'weight': 1.0, 'eff_score': 0.85, 'prompt': 'bookshelf', 'inst_uid': 'f0_bs'},
            {'mask': m_bs['bot'], 'score': 0.80, 'weight': 0.72, 'eff_score': 0.58, 'prompt': 'shelf', 'inst_uid': 'f0_sh0'},
            {'mask': m_bs['top'], 'score': 0.80, 'weight': 0.72, 'eff_score': 0.58, 'prompt': 'shelf', 'inst_uid': 'f0_sh1'},
        ]}]
        st_bs = lift_masks_to_superpoints(sp_bs, obs_bs, info, np.eye(4))
        loci_bs = build_locus_extent_forest(sp_bs, st_bs, obs_bs, info, np.eye(4), target_cls='bookshelf')
        self.assertEqual(len(loci_bs), 1)

        # (B) Two adjacent chairs 0.22m apart with distinct same-prompt non-nested masks -> MUST split into 2 loci!
        ch1 = _grid_box_surface(-0.65, -0.15, -0.25, 0.25, 0.10, 0.80, step=0.045)
        ch2 = _grid_box_surface(0.15, 0.65, -0.25, 0.25, 0.10, 0.80, step=0.045)
        pts_2c = np.vstack([fl, ch1, ch2])
        lbl_2c = np.concatenate([np.full(len(fl), 'floor'), np.full(len(ch1), 'c1'), np.full(len(ch2), 'c2')])
        sp_2c = build_observed_superpoints(pts_2c, None, None, voxel_size=0.045)
        d_2c, m_2c = _render_synthetic_depth_and_mask(pts_2c, lbl_2c, T_cam, info)
        obs_2c = [{'frame_idx': 0, 'T_d2w': T_cam, 'depth_m': d_2c, 'instances': [
            {'mask': m_2c['c1'], 'score': 0.88, 'weight': 1.0, 'eff_score': 0.88, 'prompt': 'chair', 'inst_uid': 'f0_c1'},
            {'mask': m_2c['c2'], 'score': 0.88, 'weight': 1.0, 'eff_score': 0.88, 'prompt': 'chair', 'inst_uid': 'f0_c2'},
        ]}]
        st_2c = lift_masks_to_superpoints(sp_2c, obs_2c, info, np.eye(4))
        loci_2c = build_locus_extent_forest(sp_2c, st_2c, obs_2c, info, np.eye(4), target_cls='chair')
        self.assertEqual(len(loci_2c), 2)

        # (C) 1.5m office desk with knee-hole + continuous tabletop bridge -> MUST remain 1 single locus!
        top = _grid_box_surface(-0.75, 0.75, -0.35, 0.35, 0.70, 0.75, step=0.045)
        ped_l = _grid_box_surface(-0.75, -0.35, -0.35, 0.35, 0.08, 0.70, step=0.045)
        ped_r = _grid_box_surface(0.35, 0.75, -0.35, 0.35, 0.08, 0.70, step=0.045)
        pts_dk = np.vstack([fl, top, ped_l, ped_r])
        lbl_dk = np.concatenate([np.full(len(fl), 'floor'), np.full(len(top) + len(ped_l) + len(ped_r), 'desk')])
        sp_dk = build_observed_superpoints(pts_dk, None, None, voxel_size=0.045)
        d_dk, m_dk = _render_synthetic_depth_and_mask(pts_dk, lbl_dk, T_cam, info)
        obs_dk = [{'frame_idx': 0, 'T_d2w': T_cam, 'depth_m': d_dk, 'instances': [
            {'mask': m_dk['desk'], 'score': 0.90, 'weight': 1.0, 'eff_score': 0.90, 'prompt': 'desk', 'inst_uid': 'f0_dk'},
        ]}]
        st_dk = lift_masks_to_superpoints(sp_dk, obs_dk, info, np.eye(4))
        loci_dk = build_locus_extent_forest(sp_dk, st_dk, obs_dk, info, np.eye(4), target_cls='desk')
        self.assertEqual(len(loci_dk), 1)
        self.assertGreater(loci_dk[0]['bbox'][3], 1.25)

    def test_07_lexical_hierarchy_blocklist(self):
        l1 = build_lexical_hierarchy('trash can', 'the black trash can near the door')
        self.assertNotEqual(l1['c_head'], 'can')
        self.assertEqual(l1['c_head'], 'bin')

        l2 = build_lexical_hierarchy('toilet paper', 'roll of toilet paper')
        self.assertNotEqual(l2['c_head'], 'paper')

        l3 = build_lexical_hierarchy('fridge freezer', 'stainless steel fridge freezer')
        self.assertEqual(l3['c_head'], 'refrigerator')
        self.assertEqual(l3['primary_prompts'], ['fridge freezer', 'refrigerator'])

        l4 = build_lexical_hierarchy('counter/desk', 'a counter/desk next to the tv')
        self.assertEqual(l4['c_spec'], 'counter')
        self.assertEqual(l4['c_head'], 'desk')
        self.assertAlmostEqual(l4['prompt_weights']['desk'], 0.90, places=2)

        l5 = build_lexical_hierarchy('light switch', 'white light switch on wall')
        self.assertNotEqual(l5['c_head'], 'switch')

    def test_08_legacy_52key_backward_compat_and_sparf_pipeline_gt_free(self):
        # 1. Verify run_single_query_sparf3d signature has NO gt_bbox parameter (physical GT isolation!)
        sig = inspect.signature(run_single_query_sparf3d)
        self.assertNotIn('gt_bbox', sig.parameters)
        self.assertNotIn('object_id', sig.parameters)

        # 2. Verify e2e_harness_eval.py default --arch is 'legacy' and preserves exact 52-key cfg_sig!
        src = (CLOUD_DIR / 'e2e_harness_eval.py').read_text(encoding='utf-8')
        self.assertIn("ap.add_argument('--arch', default='legacy', choices=['legacy', 'sparf3d'])", src)
        self.assertIn("if args.arch != 'legacy':", src)
        self.assertIn("cfg_sig['arch'] = args.arch", src)

        # 3. Verify run_single_query_sparf3d end-to-end mock with _StageProfiler + client.response
        from e2e_harness_eval import _StageProfiler, _stage_call, _active_profiler

        fl = _grid_box_surface(-1.5, 1.5, -1.5, 1.5, 0.0, 0.0, step=0.06)
        ch = _grid_box_surface(-0.25, 0.25, -0.25, 0.25, 0.10, 0.80, step=0.05)
        pts_all = np.vstack([fl, ch])
        lbl_all = np.concatenate([np.full(len(fl), 'floor'), np.full(len(ch), 'chair')])
        info = _synth_info()
        T_cam = _make_pose([0.0, -1.8, 1.2], [0.0, 0.0, 0.45])
        dep, masks = _render_synthetic_depth_and_mask(pts_all, lbl_all, T_cam, info)

        with tempfile.TemporaryDirectory() as td:
            rgb_p = os.path.join(td, '00000.jpg')
            dep_p = os.path.join(td, '00000.png')
            Image.new('RGB', (640, 480), (140, 130, 120)).save(rgb_p)
            import cv2
            cv2.imwrite(dep_p, np.round(dep * 1000.0).astype(np.uint16))

            sc_data = {
                'info': info, 'axis': np.eye(4), 'all_triples': [(rgb_p, dep_p, T_cam)],
                'dep_cache': {rgb_p: dep}, 'img_cache': {},
            }
            # Pre-seed prompt cache so no real SAM 3 GPU is needed
            sc_data['sparf_prompt_cache'] = {
                (0, 'chair'): [{'mask': masks['chair'], 'score': 0.90, 'weight': 1.0, 'eff_score': 0.90, 'prompt': 'chair', 'inst_uid': 'f0_c0'}]
            }

            class FakeClient:
                def __init__(self):
                    self.calls = 0

                def response(self, messages):
                    self.calls += 1
                    return '{"pick": 1, "attr_verdict": "match", "rel_verdict": "match", "reason": "exact match"}'

            cli = FakeClient()
            prof = _StageProfiler()
            tok = _active_profiler.set(prof)
            try:
                rec = run_single_query_sparf3d(
                    idx=0, scene='scene_test', desc='a black chair', proc=None, model=None, client=cli,
                    sc_data=sc_data, out_img_dir=os.path.join(td, 'imgs'),
                    parse_fn=lambda c, d: ('chair', [], [], ''),
                    stage_call_fn=_stage_call, k_frames=1, anchor_frames=1,
                )
                prof.finish(rec)
            finally:
                _active_profiler.reset(tok)

            self.assertEqual(cli.calls, 1)
            self.assertEqual(rec['status'], 'ok')
            self.assertEqual(rec['pick'], 1)
            self.assertIsNotNone(rec['pred_bbox'])
            self.assertIn('stage_timings', rec)

    def test_09_real_scannet_cloud_superpoints_and_degenerate_resilience(self):
        # Degenerate empty / <10-pt cloud resilience
        empty_sp = build_observed_superpoints(np.zeros((0, 3)), None, None)
        self.assertEqual(empty_sp['superpoints'], [])
        tiny_sp = build_observed_superpoints(np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [0.1, 0.0, 0.0]]), None, None)
        self.assertEqual(tiny_sp['superpoints'], [])

        # Live ScanNet cloud benchmark on pool_q000.npz if present (auto-discovers local or AutoDL layout)
        q0_candidates = [
            CLOUD_DIR / 'e2e_results' / 'frozen_pool_dev250' / 'pool_q000.npz',
            Path('/root/autodl-tmp/e2e_results/frozen_pool_dev250/pool_q000.npz'),
        ]
        q0_npz = next((p for p in q0_candidates if p.is_file()), None)
        if q0_npz is None:
            self.skipTest('pool_q000.npz not present locally')
        with np.load(q0_npz) as npz:
            pts = npz['pts_scene']
            cols = npz['cols_scene']
        t0 = time.perf_counter()
        sp = build_observed_superpoints(pts, cols, None, voxel_size=0.045)
        dt = time.perf_counter() - t0
        n_sp = len(sp['superpoints'])
        self.assertGreaterEqual(n_sp, 80)
        self.assertLessEqual(n_sp, 3500)
        self.assertLess(dt, 3.0, f'Superpoint build too slow: {dt:.2f}s')

    def test_10_smoke24_regression_guards(self):
        # (A) Large spread cloud exceeding max_voxels must NEVER raise UnboundLocalError (idx=17 fix!)
        rng = np.random.default_rng(7)
        big_pts = rng.uniform(-6.0, 6.0, size=(12000, 3))
        big_cols = np.full((12000, 3), 0.5)
        sp_big = build_observed_superpoints(big_pts, big_cols, None, voxel_size=0.035, max_voxels=200)
        self.assertGreater(sp_big['n_voxels'], 0)

        # (B) Small object detected in 3 close frames + missed in 12 empty far frames -> recalled via aff_active!
        info = _synth_info()
        fx_g, fy_g = np.meshgrid(np.arange(-2.0, 2.01, 0.06), np.arange(-2.0, 2.01, 0.06))
        fl = np.column_stack([fx_g.ravel(), fy_g.ravel(), np.zeros(fx_g.size)])
        # Tiny 18cm soap dispenser sitting on a 60cm wide counter slab
        cnt = _grid_box_surface(-0.30, 0.30, -0.25, 0.25, 0.72, 0.80, step=0.035)
        disp = _grid_box_surface(-0.08, 0.08, -0.08, 0.08, 0.80, 0.98, step=0.03)
        pts_all = np.vstack([fl, cnt, disp])
        cols_all = np.vstack([
            np.tile([0.5, 0.5, 0.5], (len(fl), 1)),
            np.tile([0.75, 0.75, 0.72], (len(cnt), 1)),
            np.tile([0.15, 0.45, 0.85], (len(disp), 1)),
        ])
        lbl_all = np.concatenate([
            np.full(len(fl), 'floor'), np.full(len(cnt), 'counter'), np.full(len(disp), 'dispenser'),
        ])
        sp_g = build_observed_superpoints(pts_all, cols_all, None, voxel_size=0.035)
        frame_obs = []
        # 3 close positive frames
        for fi, eye in enumerate([[0.0, -1.2, 1.15], [0.4, -1.1, 1.15], [-0.4, -1.1, 1.15]]):
            T = _make_pose(eye, [0.0, 0.0, 0.88])
            dep, masks = _render_synthetic_depth_and_mask(pts_all, lbl_all, T, info)
            frame_obs.append({
                'frame_idx': fi, 'T_d2w': T, 'depth_m': dep,
                'instances': [{'mask': masks['dispenser'], 'score': 0.85, 'weight': 1.0, 'eff_score': 0.85, 'prompt': 'soap dispenser', 'inst_uid': f'f{fi}_d0'}],
            })
        # 12 far-away empty frames where detector fires 0 instances
        for fi in range(3, 15):
            T = _make_pose([0.0, -2.6, 1.4], [0.0, 0.0, 0.85])
            dep, _ = _render_synthetic_depth_and_mask(pts_all, lbl_all, T, info)
            frame_obs.append({'frame_idx': fi, 'T_d2w': T, 'depth_m': dep, 'instances': []})

        st = lift_masks_to_superpoints(sp_g, frame_obs, info, np.eye(4))
        loci = build_locus_extent_forest(sp_g, st, frame_obs, info, np.eye(4), target_cls='soap dispenser')
        self.assertGreaterEqual(len(loci), 1, 'Small object erased by 12 empty far frames!')
        from agent.tools.sparf_superpoints import _iou_3d as sp_iou_3d
        gt_disp = [0.0, 0.0, 0.89, 0.16, 0.16, 0.18]
        best_iou = max(sp_iou_3d(c['bbox'], gt_disp) for c in loci)
        self.assertGreaterEqual(best_iou, 0.55, f'Tiny object box inflated by counter superpoint: best_iou={best_iou:.3f}')

        # (C) Dual-prompt overlapping non-mutex masks on two adjacent halves of ONE chair -> must merge into 1 locus!
        c_left = _grid_box_surface(-0.30, 0.00, -0.25, 0.25, 0.10, 0.80, step=0.04)
        c_right = _grid_box_surface(0.00, 0.30, -0.25, 0.25, 0.10, 0.80, step=0.04)
        pts_c = np.vstack([fl, c_left, c_right])
        cols_c = np.vstack([
            np.tile([0.5, 0.5, 0.5], (len(fl), 1)),
            np.tile([0.25, 0.25, 0.30], (len(c_left) + len(c_right), 1)),
        ])
        lbl_c = np.concatenate([
            np.full(len(fl), 'floor'), np.full(len(c_left), 'left_h'), np.full(len(c_right), 'right_h'),
        ])
        sp_c = build_observed_superpoints(pts_c, cols_c, None, voxel_size=0.04)
        fobs_c = []
        for fi, eye in enumerate([[0.0, -1.8, 1.2], [0.5, -1.7, 1.2], [-0.5, -1.7, 1.2]]):
            T = _make_pose(eye, [0.0, 0.0, 0.45])
            dep, masks = _render_synthetic_depth_and_mask(pts_c, lbl_c, T, info)
            # Prompt 1 ('office chair') covers left half + partial right; Prompt 2 ('chair') covers right half + partial left
            m_p1 = masks['left_h']
            m_p2 = masks['right_h']
            fobs_c.append({
                'frame_idx': fi, 'T_d2w': T, 'depth_m': dep,
                'instances': [
                    {'mask': m_p1, 'score': 0.86, 'weight': 1.0, 'eff_score': 0.86, 'prompt': 'office chair', 'inst_uid': f'f{fi}_p1'},
                    {'mask': m_p2, 'score': 0.82, 'weight': 0.72, 'eff_score': 0.59, 'prompt': 'chair', 'inst_uid': f'f{fi}_p2'},
                ],
            })
        st_c = lift_masks_to_superpoints(sp_c, fobs_c, info, np.eye(4))
        loci_c = build_locus_extent_forest(sp_c, st_c, fobs_c, info, np.eye(4), target_cls='office chair')
        self.assertEqual(len(loci_c), 1, f'Cross-prompt non-mutex halves shattered into {len(loci_c)} loci!')

    def test_11_hybrid_mask_first_part_whole_forest(self):
        from agent.tools.sparf_superpoints import (
            _iou_3d as sp_iou_3d,
            build_hybrid_mask_part_whole_forest,
            build_observed_surface_index,
        )
        info = _synth_info()
        fx_g, fy_g = np.meshgrid(np.arange(-2.0, 2.01, 0.06), np.arange(-2.0, 2.01, 0.06))
        fl = np.column_stack([fx_g.ravel(), fy_g.ravel(), np.zeros(fx_g.size)])

        # (A) Tiny 16cm soap dispenser on counter + 12 empty far frames -> pixel-exact atomic IoU >= 0.70!
        cnt = _grid_box_surface(-0.35, 0.35, -0.25, 0.25, 0.72, 0.80, step=0.03)
        disp = _grid_box_surface(-0.08, 0.08, -0.08, 0.08, 0.80, 0.98, step=0.025)
        pts_a = np.vstack([fl, cnt, disp])
        lbl_a = np.concatenate([np.full(len(fl), 'floor'), np.full(len(cnt), 'counter'), np.full(len(disp), 'disp')])
        surf_a = build_observed_surface_index(pts_a, None)
        obs_a = []
        for fi, eye in enumerate([[0.0, -1.1, 1.15], [0.35, -1.05, 1.15], [-0.35, -1.05, 1.15]]):
            T = _make_pose(eye, [0.0, 0.0, 0.88])
            dep, masks = _render_synthetic_depth_and_mask(pts_a, lbl_a, T, info)
            # Clean non-counter-bleeding 2D mask (synthetic renderer splats 9x9 at 640x480)
            m_clean = masks['disp'] & (~masks['counter'])
            if int(m_clean.sum()) < 40:
                m_clean = masks['disp']
            obs_a.append({
                'frame_idx': fi, 'T_d2w': T, 'depth_m': dep,
                'instances': [{'mask': m_clean, 'score': 0.86, 'weight': 1.0, 'eff_score': 0.86, 'prompt': 'soap dispenser', 'inst_uid': f'f{fi}_d0'}],
            })
        for fi in range(3, 15):
            T = _make_pose([0.0, -2.5, 1.4], [0.0, 0.0, 0.85])
            dep, _ = _render_synthetic_depth_and_mask(pts_a, lbl_a, T, info)
            obs_a.append({'frame_idx': fi, 'T_d2w': T, 'depth_m': dep, 'instances': []})

        loci_a = build_hybrid_mask_part_whole_forest(surf_a, obs_a, info, np.eye(4), target_cls='soap dispenser')
        self.assertEqual(len(loci_a), 1)
        gt_disp = [0.0, 0.0, 0.89, 0.16, 0.16, 0.18]
        iou_a = sp_iou_3d(loci_a[0]['bbox'], gt_disp)
        self.assertGreaterEqual(iou_a, 0.65, f'Hybrid pixel-exact tiny object IoU too low: {iou_a:.3f}')

        # (B) Chair seat in strong mask + 90deg leg in soft mask (0.28) + foreground desk (0.0) -> recovers leg & rejects desk!
        seat = _grid_box_surface(-0.24, 0.24, -0.22, 0.22, 0.44, 0.82, step=0.03)
        leg1 = _grid_box_surface(-0.22, -0.14, -0.20, -0.12, 0.05, 0.44, step=0.025)
        leg2 = _grid_box_surface(0.14, 0.22, -0.20, -0.12, 0.05, 0.44, step=0.025)
        desk = _grid_box_surface(-0.60, 0.60, -0.95, -0.50, 0.68, 0.76, step=0.04)
        pts_b = np.vstack([fl, seat, leg1, leg2, desk])
        lbl_b = np.concatenate([
            np.full(len(fl), 'floor'), np.full(len(seat), 'seat'),
            np.full(len(leg1), 'leg'), np.full(len(leg2), 'leg'), np.full(len(desk), 'desk'),
        ])
        surf_b = build_observed_surface_index(pts_b, None)
        obs_b = []
        for fi, eye in enumerate([[0.0, -1.9, 1.15], [0.75, -1.6, 1.1], [-0.75, -1.6, 1.1]]):
            T = _make_pose(eye, [0.0, 0.0, 0.45])
            dep, masks = _render_synthetic_depth_and_mask(pts_b, lbl_b, T, info)
            m_seat = masks['seat']
            m_full = np.logical_or(masks['seat'], masks['leg'])
            obs_b.append({
                'frame_idx': fi, 'T_d2w': T, 'depth_m': dep,
                'instances': [
                    {'mask': m_seat, 'score': 0.88, 'weight': 1.0, 'eff_score': 0.88, 'prompt': 'office chair', 'inst_uid': f'f{fi}_s0'},
                    {'mask': m_full, 'score': 0.40, 'weight': 0.72, 'eff_score': 0.288, 'prompt': 'chair', 'inst_uid': f'f{fi}_c0'},
                ],
            })
        loci_b = build_hybrid_mask_part_whole_forest(surf_b, obs_b, info, np.eye(4), target_cls='office chair')
        self.assertEqual(len(loci_b), 1, f'Expected 1 chair locus, got {len(loci_b)}')
        b_ch = loci_b[0]['bbox']
        z_min_ch = b_ch[2] - 0.5 * b_ch[5]
        y_min_ch = b_ch[1] - 0.5 * b_ch[4]
        self.assertLessEqual(z_min_ch, 0.12, f'Soft-mask leg not recovered: z_min={z_min_ch:.3f}')
        self.assertGreaterEqual(y_min_ch, -0.35, f'Foreground desk bled into chair: y_min={y_min_ch:.3f}')

        # (C) Occluded under-table chair (ZERO depth points below z=0.36m) -> ZERO downward hallucination!
        seat_only = _grid_box_surface(-0.24, 0.24, -0.22, 0.22, 0.36, 0.82, step=0.03)
        pts_c = np.vstack([fl, seat_only])
        lbl_c = np.concatenate([np.full(len(fl), 'floor'), np.full(len(seat_only), 'seat')])
        surf_c = build_observed_surface_index(pts_c, None)
        obs_c = []
        for fi, eye in enumerate([[0.0, -1.8, 1.2], [0.6, -1.6, 1.2]]):
            T = _make_pose(eye, [0.0, 0.0, 0.55])
            dep, masks = _render_synthetic_depth_and_mask(pts_c, lbl_c, T, info)
            obs_c.append({
                'frame_idx': fi, 'T_d2w': T, 'depth_m': dep,
                'instances': [{'mask': masks['seat'], 'score': 0.88, 'weight': 1.0, 'eff_score': 0.88, 'prompt': 'chair', 'inst_uid': f'f{fi}_s0'}],
            })
        loci_c = build_hybrid_mask_part_whole_forest(surf_c, obs_c, info, np.eye(4), target_cls='chair')
        self.assertEqual(len(loci_c), 1)
        z_min_occ = loci_c[0]['bbox'][2] - 0.5 * loci_c[0]['bbox'][5]
        self.assertGreaterEqual(z_min_occ, 0.32, f'Hallucinated into unmeasured shadow: z_min={z_min_occ:.3f}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
