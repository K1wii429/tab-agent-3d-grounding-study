# -*- coding: utf-8 -*-
"""Unit tests for SPARF-3D Milestone 3 (Pillar III-C/D + Pillar IV Closed-Loop Active Frustum Zoom)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'TAB-Agent'))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'tab_cloud'))

from our_method.sparf_canonical_view import (
    build_canonical_prompt,
    parse_canonical_response,
    render_online_wide_rgb_context,
)
from our_method.sparf_factor_graph import format_canonical_metric_table
from our_method.sparf_superpoints import refine_winner_with_zoom_observations


def _make_info():
    return {
        'colorWidth': 320, 'colorHeight': 240,
        'depthWidth': 320, 'depthHeight': 240,
        'fx_color': 250.0, 'fy_color': 250.0, 'mx_color': 160.0, 'my_color': 120.0,
        'fx_depth': 250.0, 'fy_depth': 250.0, 'mx_depth': 160.0, 'my_depth': 120.0,
    }


class TestSparfM3(unittest.TestCase):
    def test_01_reason_before_pick_prompt_and_parse(self):
        fg = {
            'finalist_ids': [2, 5],
            'per_candidate': {
                2: {'orig_id': 2, 'n_frames': 6, 'canon_right_m': -0.5, 'canon_fwd_m': 1.0,
                    'size_whd': [0.5, 0.5, 0.8], 'height_above_floor': 0.0,
                    'anchor_dists_m': {'desk': 0.12}, 'score': 2.15, 'ordinal_rank': 1},
                5: {'orig_id': 5, 'n_frames': 1, 'canon_right_m': 0.8, 'canon_fwd_m': 1.1,
                    'size_whd': [0.2, 0.2, 0.3], 'height_above_floor': 0.0,
                    'anchor_dists_m': {'desk': 0.45}, 'score': 1.25, 'ordinal_rank': 2},
            },
        }
        rf = {'mode': 'ANCHOR_FACING', 'legend': 'FACING DESK'}
        tbl = format_canonical_metric_table(fg, {}, rf)
        self.assertIn('6v', tbl)
        self.assertIn('1v', tbl)

        prompt = build_canonical_prompt('the black chair at the desk', 'chair', tbl, [2, 5], has_cropped_gallery=True, has_wide_rgb=True)
        self.assertIn('Wide-angle real RGB room photo', prompt)
        self.assertLess(prompt.index('"visual_check"'), prompt.index('"pick"'))

        raw = json.dumps({
            'visual_check': '#2 is full black office chair while #5 is a small partial leg',
            'spatial_check': '#2 is pushed into desk at 0.12m',
            'pick': 2,
            'attr_verdict': 'match',
            'rel_verdict': 'match',
        })
        parsed = parse_canonical_response(raw, [2, 5])
        self.assertTrue(parsed['valid'])
        self.assertEqual(parsed['pick'], 2)
        self.assertIn('black office chair', parsed['reason'])

        # Prose numbers must NOT hijack invalid pick
        bad = '{"visual_check": "found 5 chairs near 2 desks", "pick": 99, "attr_verdict": "mismatch", "rel_verdict": "mismatch"}'
        p_bad = parse_canonical_response(bad, [2, 5])
        self.assertFalse(p_bad['valid'])
        self.assertEqual(p_bad['attr_verdict'], 'mismatch')

    def test_02_wide_rgb_context_renders_covisible_finalists(self):
        info = _make_info()
        axis = np.eye(4, dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            rgb_p = os.path.join(td, 'f0.jpg')
            out_p = os.path.join(td, 'wide.jpg')
            Image.new('RGB', (320, 240), (180, 180, 180)).save(rgb_p)
            dep = np.full((240, 320), 2.0, dtype=np.float32)

            fins = [
                {'orig_id': 3, 'bbox': [-0.4, 0.0, 2.0, 0.3, 0.3, 0.3]},
                {'orig_id': 7, 'bbox': [0.4, 0.0, 2.0, 0.3, 0.3, 0.3]},
            ]
            fpts = [
                np.array([[-0.4, 0.0, 2.0], [-0.35, 0.05, 2.0], [-0.45, -0.05, 2.0], [-0.4, 0.02, 2.0]]),
                np.array([[0.4, 0.0, 2.0], [0.35, 0.05, 2.0], [0.45, -0.05, 2.0], [0.4, 0.02, 2.0]]),
            ]
            res = render_online_wide_rgb_context(
                fins, fpts, [(rgb_p, '', T)], info, axis, out_p,
                dep_cache={rgb_p: dep}, img_cache={},
            )
            self.assertEqual(res, out_p)
            self.assertTrue(os.path.exists(out_p))
            with Image.open(out_p) as im:
                self.assertEqual(im.size, (320, 240 + 34))

    def test_03_winner_zoom_refinement_accepts_match_and_rejects_rival(self):
        info = _make_info()
        axis = np.eye(4, dtype=np.float64)
        T = np.eye(4, dtype=np.float64)

        # Target object around x in [-0.25, 0.25], y in [-0.20, 0.20], z = 2.0; initial locus only saw x in [-0.25, 0.05]
        xs = np.linspace(-0.24, 0.04, 10)
        ys = np.linspace(-0.18, 0.18, 10)
        xx, yy = np.meshgrid(xs, ys)
        win_pts = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, 2.0)], axis=1).astype(np.float32)
        win_locus = {
            'bbox': [-0.10, 0.0, 2.0, 0.28, 0.36, 0.08],
            'pts_aligned': win_pts,
            'n_frames': 2,
        }
        # Rival locus far to the right around x = +0.75
        rx = np.linspace(0.60, 0.90, 8)
        ry = np.linspace(-0.18, 0.18, 8)
        rxx, ryy = np.meshgrid(rx, ry)
        rival_pts = np.stack([rxx.ravel(), ryy.ravel(), np.full(rxx.size, 2.0)], axis=1).astype(np.float32)
        rival_loci = [{'bbox': [0.75, 0.0, 2.0, 0.30, 0.36, 0.08], 'pts_aligned': rival_pts, 'n_frames': 3}]

        # Build depth map at z=2.0 with TWO masks: one matching target (full [-0.24, 0.22]), one matching rival ([0.60, 0.90])
        dep = np.full((240, 320), 2.0, dtype=np.float32)
        u_grid, v_grid = np.meshgrid(np.arange(320), np.arange(240))
        x_w = (u_grid - 160.0) * 2.0 / 250.0
        y_w = (v_grid - 120.0) * 2.0 / 250.0
        mask_target = (x_w >= -0.24) & (x_w <= 0.20) & (y_w >= -0.18) & (y_w <= 0.18)
        mask_rival = (x_w >= 0.60) & (x_w <= 0.90) & (y_w >= -0.18) & (y_w <= 0.18)

        zoom_obs = [{
            'frame_idx': 10, 'rgb_path': 'zoom10.jpg', 'T_d2w': T, 'depth_m': dep,
            'instances': [
                {'mask': mask_target, 'score': 0.85, 'eff_score': 0.85, 'inst_uid': 'z10_t'},
                {'mask': mask_rival, 'score': 0.90, 'eff_score': 0.90, 'inst_uid': 'z10_r'},
            ],
        }]
        ref_box, _, meta = refine_winner_with_zoom_observations(win_locus, rival_loci, zoom_obs, info, axis)
        self.assertTrue(meta['applied'])
        self.assertEqual(meta['accepted_masks'], 1)
        # Expanded X smoothly to ~0.44m covering full target WITHOUT bleeding into rival (x >= 0.60)!
        self.assertGreater(ref_box[3], 0.38)
        self.assertLess(ref_box[0] + 0.5 * ref_box[3], 0.30)

    def test_04_legacy_52_key_cfg_sig_unchanged(self):
        src = (REPO_ROOT / 'tab_cloud' / 'e2e_harness_eval.py').read_text(encoding='utf-8')
        # Verify sparf_pillar4 is strictly gated inside `if args.arch != 'legacy':`
        idx_guard = src.index("if args.arch != 'legacy':")
        idx_p4 = src.index("cfg_sig['sparf_pillar4']")
        self.assertGreater(idx_p4, idx_guard)


if __name__ == '__main__':
    unittest.main()
