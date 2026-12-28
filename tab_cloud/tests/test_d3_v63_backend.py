# -*- coding: utf-8 -*-
"""Unit tests for D3 zero-GPU E2E-v6.3 holistic dual-view backend transplant on sparf_pool_v2."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CLOUD_DIR = Path(__file__).resolve().parents[1]
TAB_DIR = CLOUD_DIR.parent / 'TAB-Agent'
os.environ.setdefault('TAB_DIR', str(TAB_DIR))
for _p in (str(TAB_DIR), str(CLOUD_DIR), str(CLOUD_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from our_method.sparf_pool_v2 import write_sparf_pool_v2_query  # noqa: E402
import eval_d3_v63_backend_on_pool as d3  # noqa: E402


def _make_pool_with_5_loci(td: str):
    """Create a synthetic sparf_pool_v2 with 5 loci and 2 opposite-angle real RGB-D frames."""
    rgb1 = os.path.join(td, '000000.jpg')
    dep1 = os.path.join(td, '000000.png')
    rgb2 = os.path.join(td, '000001.jpg')
    dep2 = os.path.join(td, '000001.png')
    Image.fromarray(np.full((480, 640, 3), 170, dtype=np.uint8)).save(rgb1, quality=90)
    Image.fromarray(np.full((480, 640, 3), 140, dtype=np.uint8)).save(rgb2, quality=90)
    cv2.imwrite(dep1, np.full((480, 640), 3200, dtype=np.uint16))
    cv2.imwrite(dep2, np.full((480, 640), 3200, dtype=np.uint16))

    # Frame 1 at (0, -3.2, 1.4) facing +Y; Frame 2 at (2.26, -2.26, 1.4) facing (-0.707, +0.707) (45 deg complementary!)
    T1 = np.array([
        [1.0,  0.0, 0.0,  0.0],
        [0.0,  0.0, 1.0, -3.2],
        [0.0, -1.0, 0.0,  1.4],
        [0.0,  0.0, 0.0,  1.0],
    ], dtype=np.float64)
    s = 1.0 / np.sqrt(2.0)
    T2 = np.array([
        [ s,  0.0, -s,  2.26],
        [ s,  0.0,  s, -2.26],
        [0.0, -1.0, 0.0,  1.4],
        [0.0,  0.0, 0.0,  1.0],
    ], dtype=np.float64)
    info = {
        'colorWidth': 640, 'colorHeight': 480,
        'depthWidth': 640, 'depthHeight': 480,
        'fx_color': 520.0, 'fy_color': 520.0, 'mx_color': 320.0, 'my_color': 240.0,
        'fx_depth': 520.0, 'fy_depth': 520.0, 'mx_depth': 320.0, 'my_depth': 240.0,
    }
    axis = np.eye(4, dtype=np.float64)
    rng = np.random.default_rng(11)

    def _box_pts(c, s, n=80):
        return np.asarray(c)[None, :] + (rng.random((n, 3)) - 0.5) * np.asarray(s)[None, :]

    xs = [-1.2, -0.6, 0.0, 0.6, 1.2]
    loci = []
    ranked = []
    all_pts = [_box_pts([0.0, 0.0, 0.0], [4.0, 4.0, 0.05], 200)]
    for i, xv in enumerate(xs, 1):
        bb = [xv, 0.0, 0.5, 0.4, 0.4, 0.8]
        pts = _box_pts(bb[:3], bb[3:])
        all_pts.append(pts)
        loci.append({
            'id': i, 'orig_id': i, 'cand_id': i, 'bbox': bb,
            'extents': {'selected': 'atomic', 'atomic': bb, 'complete': bb},
            'pts': pts, 'pts_aligned': pts, 'n_frames': 4, 'mean_score': 0.9 - 0.02 * i,
            'seg_prompt': 'chair',
        })
        ranked.append({
            'orig_id': i, 'bbox': bb, 'total_score': 0.9 - 0.02 * i,
            'dx': xv, 'dy': 0.0, 'global_lr_rank': i, 'n_views': 4, 'anchor_dist': abs(xv),
        })
    pts_scene = np.vstack(all_pts)
    cols_scene = np.full((len(pts_scene), 3), 130, dtype=np.uint8)
    anchors_meta = [{'label': 'table', 'bbox': [0.0, 0.6, 0.4, 1.2, 0.6, 0.7]}]
    anchors_pts = [_box_pts([0.0, 0.6, 0.4], [1.2, 0.6, 0.7], 60)]
    ref_frame = {'mode': 'ANCHOR_FACING', 'fwd_2d': [0.0, 1.0], 'right_2d': [1.0, 0.0], 'origin_xy': [0.0, 0.6], 'primary_anchor_idx': 0}
    fg = {'ranked': ranked, 'finalists': ranked[:5], 'margin_top1_top2': 0.02, 'active_anchor_indices': [0]}
    cues = {'directions': ['left'], 'ordinals': [], 'between': False}

    pool_dir = os.path.join(td, 'pool_v2')
    write_sparf_pool_v2_query(
        pool_dir=pool_dir, idx=0, scene='scene0001_00', desc='leftmost chair near table',
        sanitized_parse={'target_cls': 'chair', 'alt_target_class': '', 'anchors': ['table'], 'explicit_anchors': ['table']},
        lex={'prompts': ['chair'], 'weights': {'chair': 1.0}}, cues=cues,
        base_frame_indices=[0, 1], zoom_frame_indices=[], active_frame_indices=[0, 1],
        all_triples=[(rgb1, dep1, T1), (rgb2, dep2, T2)],
        loci=loci, anchors_meta=anchors_meta, anchors_pts=anchors_pts,
        pts_scene=pts_scene, cols_scene=cols_scene, info=info, axis=axis,
        ref_frame=ref_frame, fg=fg,
        zoom_triggered=False, zoom_reason='', synonym_fallback_used=False, dep_cache={},
    )
    anno_p = os.path.join(td, 'anno.json')
    with open(anno_p, 'w', encoding='utf-8') as f:
        json.dump([{'scene_id': 'scene0001_00', 'description': 'leftmost chair near table', 'type': 'multiple', 'gt_bbox': loci[0]['bbox']}], f)
    return pool_dir, anno_p


class TestD3V63BackendOnPool(unittest.TestCase):
    def test_01_dual_view_disagreement_recovers_gt_and_resumes_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            pool_dir, anno_p = _make_pool_with_5_loci(td)
            out_p = os.path.join(td, 'd3_out.jsonl')

            class FakeClient:
                def __init__(self):
                    self.calls = 0

                def response(self, messages):
                    self.calls += 1
                    # Call 1 (View-A shortlist): returns medium conf pick=#2, finalists=[1,2]
                    if self.calls == 1:
                        return '{"finalists": [1, 2], "pick": 2, "confidence": "medium", "reason": "view A uncertain"}'
                    # Call 2 (View-A finalist judge): picks #2 (wrong!)
                    if self.calls == 2:
                        return '{"pick": 2, "match_quality": "strong", "reason": "view A still #2"}'
                    # Call 3 (View-B complementary shortlist): picks #1 (disagrees!)
                    if self.calls == 3:
                        return '{"finalists": [1, 2], "pick": 1, "confidence": "high", "reason": "view B sees #1"}'
                    # Call 4 (1v1 Head-to-Head duel with View A + View B): recovers GT #1!
                    return '{"pick": 1, "match_quality": "strong", "reason": "duel confirms #1"}'

            cli = FakeClient()
            args = d3.build_arg_parser().parse_args([
                '--pool_dir', pool_dir, '--anno', anno_p, '--out', out_p,
                '--img_dir', os.path.join(td, 'imgs'), '--top_k', '12',
                '--dual_view_verify', '--thinking', '0', '--quiet',
            ])
            summary = d3.run_d3_eval(args, client=cli)
            self.assertEqual(cli.calls, 4)
            self.assertEqual(summary['acc50'], 100.0)
            self.assertEqual(summary['single_view_acc50'], 0.0)
            self.assertEqual(summary['dual_view_triggered'], 1)
            self.assertEqual(summary['dual_view_disagreed'], 1)
            self.assertEqual(summary['dual_view_gain'], 1)
            self.assertEqual(summary['dual_view_loss'], 0)

            # Verify --resume skips completed row with 0 new API calls
            cli2 = FakeClient()
            args_r = d3.build_arg_parser().parse_args([
                '--pool_dir', pool_dir, '--anno', anno_p, '--out', out_p,
                '--img_dir', os.path.join(td, 'imgs'), '--top_k', '12',
                '--dual_view_verify', '--thinking', '0', '--resume', '--quiet',
            ])
            d3.run_d3_eval(args_r, client=cli2)
            self.assertEqual(cli2.calls, 0)


if __name__ == '__main__':
    unittest.main()
