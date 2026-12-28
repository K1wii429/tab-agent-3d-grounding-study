# -*- coding: utf-8 -*-
"""Comprehensive CPU unit tests for SPARF-3D Stage E-2 backend upgrades (E2-A/B/C/D).

Covers:
  T01. E2-A dense-room Top-7 expansion (N >= 10) vs Top-5 in sparse rooms (N < 10).
  T02. E2-A spatial-diversity MMR promotes spatially distinct distant candidates in 30-chair flat room.
  T03. E2-A preserves slots 0..3 strictly in FG order & applies 3D IoU NMS deduplication.
  T04. E2-B dual-frame diagnostics detects ~180 deg disagreement & computes accurate camera LR rank.
  T05. E2-B detects anchor-near-room-center warning even without a wide camera.
  T06. E2-C selective Pass-2 gate skips high-confidence clear Pass-1 match (anti-flip protection).
  T07. E2-C selective Pass-2 gate triggers 3-way verification in dense rooms (N >= 8) on low margin / disagreement.
  T08. E2-C context-preserving BEV renders greyed non-finalist background clusters & prompt has anti-flip rule.
  T09. E2-D decoupled extent selector triggers independent of Pass-2 when IoU < 0.85 & valid vol ratio.
  T10. E2-D skips near-identical or exploding volume ratios & strict JSON parser rejects invalid extents.
  T11. End-to-end adjudicate_sparf_v3_from_state (E2-A+B+C+D) with fake VLM verifies extent upgrade & telemetry.
  T12. Full sparf_pool_v2 -> eval_sparf_stage_e.py roundtrip (dry_run_geometry + full VLM eval + mandatory deltas).
"""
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
for _p in (str(TAB_DIR), str(CLOUD_DIR), str(CLOUD_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from our_method.sparf_backend_v3 import (  # noqa: E402
    adjudicate_sparf_v3_from_state,
    build_context_preserving_pass2_prompt,
    build_v3_pass1_prompt,
    compute_dual_frame_diagnostics,
    format_v3_metric_table,
    parse_extent_response,
    render_canonical_bev_v3,
    select_finalists_adaptive_mmr,
    should_trigger_extent_selector,
    should_trigger_pass2_gated,
)
from our_method.sparf_pool_v2 import write_sparf_pool_v2_query  # noqa: E402
import eval_sparf_stage_e as ese  # noqa: E402


def _make_synthetic_scene(td: str):
    """Create a real on-disk RGB + uint16 mm depth + pinhole camera looking at 3 boxes."""
    rgb_p = os.path.join(td, '000000.jpg')
    dep_p = os.path.join(td, '000000.png')
    Image.fromarray(np.full((480, 640, 3), 180, dtype=np.uint8)).save(rgb_p, quality=90)
    dep_mm = np.full((480, 640), 3000, dtype=np.uint16)
    cv2.imwrite(dep_p, dep_mm)

    # Camera at (0, -3.0, 1.4) looking toward +Y (world Z up)
    # In ScanNet camera frame: +X right, +Y down, +Z forward
    T_d2w = np.array([
        [1.0,  0.0, 0.0,  0.0],
        [0.0,  0.0, 1.0, -3.0],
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

    rng = np.random.default_rng(7)
    def _box_pts(c, s, n=60):
        return np.asarray(c)[None, :] + (rng.random((n, 3)) - 0.5) * np.asarray(s)[None, :]

    pts1 = _box_pts([-0.8, 0.0, 0.5], [0.5, 0.5, 0.8])
    pts2 = _box_pts([0.8, 0.0, 0.5], [0.5, 0.5, 0.8])
    pts_scene = np.vstack([pts1, pts2, _box_pts([0.0, 0.0, 0.0], [4.0, 4.0, 0.05], 200)])
    cols_scene = np.full((len(pts_scene), 3), 120, dtype=np.uint8)
    loci = [
        {
            'id': 1, 'orig_id': 1, 'cand_id': 1, 'bbox': [-0.8, 0.0, 0.5, 0.5, 0.5, 0.8],
            'atomic_bbox': [-0.8, 0.0, 0.5, 0.5, 0.5, 0.8],
            'complete_bbox': [-0.8, 0.0, 0.6, 0.65, 0.65, 1.1],
            'extent_selected': 'atomic',
            'extents': {
                'selected': 'atomic',
                'atomic': {'bbox': [-0.8, 0.0, 0.5, 0.5, 0.5, 0.8]},
                'complete': {'bbox': [-0.8, 0.0, 0.6, 0.65, 0.65, 1.1]},
            },
            'pts': pts1, 'pts_aligned': pts1, 'n_views': 6, 'score': 0.9,
        },
        {
            'id': 2, 'orig_id': 2, 'cand_id': 2, 'bbox': [0.8, 0.0, 0.5, 0.5, 0.5, 0.8],
            'atomic_bbox': [0.8, 0.0, 0.5, 0.5, 0.5, 0.8],
            'complete_bbox': [0.8, 0.0, 0.5, 0.5, 0.5, 0.8],
            'extent_selected': 'atomic',
            'extents': {
                'selected': 'atomic',
                'atomic': {'bbox': [0.8, 0.0, 0.5, 0.5, 0.5, 0.8]},
                'complete': {'bbox': [0.8, 0.0, 0.5, 0.5, 0.5, 0.8]},
            },
            'pts': pts2, 'pts_aligned': pts2, 'n_views': 5, 'score': 0.85,
        },
    ]
    fg = {
        'ranked': [
            {'orig_id': 1, 'bbox': loci[0]['bbox'], 'total_score': 0.80, 'dx': -0.8, 'dy': 0.0, 'global_lr_rank': 1, 'n_views': 6, 'anchor_dist': 0.5},
            {'orig_id': 2, 'bbox': loci[1]['bbox'], 'total_score': 0.72, 'dx': 0.8, 'dy': 0.0, 'global_lr_rank': 2, 'n_views': 5, 'anchor_dist': 0.9},
        ],
        'finalists': [
            {'orig_id': 1, 'bbox': loci[0]['bbox'], 'total_score': 0.80, 'dx': -0.8, 'dy': 0.0, 'global_lr_rank': 1, 'n_views': 6, 'anchor_dist': 0.5},
            {'orig_id': 2, 'bbox': loci[1]['bbox'], 'total_score': 0.72, 'dx': 0.8, 'dy': 0.0, 'global_lr_rank': 2, 'n_views': 5, 'anchor_dist': 0.9},
        ],
        'margin_top1_top2': 0.08,
        'active_anchor_indices': [0],
    }
    anchors_meta = [{'label': 'table', 'bbox': [0.0, 0.5, 0.4, 1.0, 0.8, 0.7]}]
    anchors_pts = [_box_pts([0.0, 0.5, 0.4], [1.0, 0.8, 0.7], 40)]
    ref_frame = {
        'mode': 'ANCHOR_FACING',
        'fwd_2d': [0.0, -1.0],  # Intentionally 180 deg opposite to camera (+Y)!
        'right_2d': [-1.0, 0.0],
        'origin_xy': [0.0, 0.5],
        'primary_anchor_idx': 0,
        'legend': 'ANCHOR_FACING [table]',
    }
    cues = {'directions': ['left'], 'ordinals': [], 'between': False}
    return rgb_p, dep_p, T_d2w, info, axis, pts_scene, cols_scene, loci, fg, anchors_meta, anchors_pts, ref_frame, cues


class TestSparfStageE2(unittest.TestCase):
    def test_01_e2a_dense_top7_vs_sparse_top5(self):
        sparse_fg = {'ranked': [{'orig_id': i + 1, 'bbox': [float(i), 0, 0.5, 0.4, 0.4, 0.8], 'total_score': 1.0 - 0.05 * i} for i in range(7)]}
        fins_s, meta_s = select_finalists_adaptive_mmr(sparse_fg, top_m_base=5, top_m_dense=7, dense_n_thresh=10)
        self.assertEqual(len(fins_s), 5)
        self.assertEqual(meta_s['top_m_used'], 5)

        dense_fg = {'ranked': [{'orig_id': i + 1, 'bbox': [float(i), 0, 0.5, 0.4, 0.4, 0.8], 'total_score': 1.0 - 0.02 * i} for i in range(15)]}
        fins_d, meta_d = select_finalists_adaptive_mmr(dense_fg, top_m_base=5, top_m_dense=7, dense_n_thresh=10)
        self.assertEqual(len(fins_d), 7)
        self.assertEqual(meta_d['top_m_used'], 7)

    def test_02_e2a_mmr_promotes_spatially_diverse_distant_chair(self):
        # 14 chairs clustered near (0,0) + 1 slightly lower-scored chair at (5.0, 5.0)
        ranked = []
        for i in range(14):
            ranked.append({
                'orig_id': i + 1,
                'bbox': [0.1 * i, 0.0, 0.5, 0.4, 0.4, 0.8],
                'total_score': 1.00 - 0.005 * i,
            })
        ranked.append({'orig_id': 15, 'bbox': [5.0, 5.0, 0.5, 0.4, 0.4, 0.8], 'total_score': 0.90})
        fins, meta = select_finalists_adaptive_mmr({'ranked': ranked}, top_m_dense=7, mmr_lambda=0.25, nms_iou=0.95)
        fin_ids = [int(f['orig_id']) for f in fins]
        self.assertEqual(fin_ids[:4], [1, 2, 3, 4])  # First 4 strictly locked
        self.assertIn(15, fin_ids)
        self.assertIn(15, meta['mmr_added_ids'])

    def test_03_e2a_nms_deduplicates_near_identical_boxes(self):
        ranked = [
            {'orig_id': 1, 'bbox': [0.0, 0.0, 0.5, 0.6, 0.6, 0.8], 'total_score': 1.0},
            {'orig_id': 2, 'bbox': [0.02, 0.01, 0.5, 0.6, 0.6, 0.8], 'total_score': 0.99},  # duplicate of #1
            {'orig_id': 3, 'bbox': [2.0, 0.0, 0.5, 0.6, 0.6, 0.8], 'total_score': 0.80},
        ]
        fins, meta = select_finalists_adaptive_mmr({'ranked': ranked}, top_m_base=5, nms_iou=0.45)
        self.assertEqual([f['orig_id'] for f in fins], [1, 3])
        self.assertEqual(meta['nms_suppressed_ids'], [2])

    def test_04_e2b_dual_frame_180_disagreement_and_cam_lr(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, T_d2w, _, axis, pts_scene, _, _, fg, anchors_meta, _, ref_frame, _ = _make_synthetic_scene(td)
            diag = compute_dual_frame_diagnostics(ref_frame, fg['finalists'], anchors_meta, T_d2w, axis, pts_scene=pts_scene)
            self.assertTrue(diag['has_wide_cam'])
            self.assertGreaterEqual(diag['frame_disagreement_deg'], 175.0)
            self.assertTrue(diag['needs_frame_warning'])
            self.assertIn('OPPOSITE', diag['warning_text'])
            # Candidate #1 is at x=-0.8 (left in +Y camera), #2 at x=+0.8 (right)
            self.assertEqual(diag['cam_coords_by_id'][1]['cam_lr_rank'], 1)
            self.assertEqual(diag['cam_coords_by_id'][2]['cam_lr_rank'], 2)

    def test_05_e2b_anchor_near_center_warning_without_camera(self):
        pts_scene = np.array([[-2, -2, 0], [2, 2, 0]] * 10, dtype=np.float64)
        anchors_meta = [{'label': 'table', 'bbox': [0.1, 0.1, 0.5, 0.8, 0.8, 0.7]}]
        ref_frame = {'mode': 'ANCHOR_FACING', 'fwd_2d': [0, 1], 'right_2d': [1, 0], 'origin_xy': [0.1, 0.1], 'primary_anchor_idx': 0}
        fins = [{'orig_id': 1, 'bbox': [1.0, 0.0, 0.5, 0.5, 0.5, 0.8]}]
        diag = compute_dual_frame_diagnostics(ref_frame, fins, anchors_meta, None, np.eye(4), pts_scene=pts_scene)
        self.assertTrue(diag['anchor_near_center'])
        self.assertTrue(diag['needs_frame_warning'])

    def test_06_e2c_gate_skips_high_confidence_clear_p1(self):
        run, reason, _ = should_trigger_pass2_gated(
            p1_pick=1,
            p1_parsed={'attr_verdict': 'match', 'rel_verdict': 'match', 'runner_up': None},
            fg_result={'margin_top1_top2': 0.30},
            cues={'directions': [], 'ordinals': [], 'between': False},
            n_clusters=3,
            finalist_ids=[1, 2, 3],
            dual_frame_diag={'needs_frame_warning': False},
        )
        self.assertFalse(run)
        self.assertEqual(reason, 'skip_high_conf_p1')

    def test_07_e2c_gate_triggers_dense_top3_on_disagreement(self):
        run, reason, contenders = should_trigger_pass2_gated(
            p1_pick=4,
            p1_parsed={'attr_verdict': 'match', 'rel_verdict': 'match', 'runner_up': 7},
            fg_result={'margin_top1_top2': 0.05},
            cues={'directions': ['left'], 'ordinals': [], 'between': False},
            n_clusters=12,
            finalist_ids=[1, 4, 7, 9, 10],
            dual_frame_diag={'needs_frame_warning': True},
        )
        self.assertTrue(run)
        self.assertEqual(contenders, [4, 7, 1])  # Top-3: p1_pick, vlm_runner_up, fg_top1
        self.assertIn('p1_disagrees_fg_top1', reason)
        self.assertIn('frame_disagreement_dir', reason)

    def test_08_e2c_context_bev_and_antiflip_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, _, _, _, pts_scene, cols_scene, _, fg, anchors_meta, _, ref_frame, cues = _make_synthetic_scene(td)
            out_p = os.path.join(td, 'ctx_bev.jpg')
            render_canonical_bev_v3(
                pts_scene, cols_scene, fg['finalists'][:1], anchors_meta, ref_frame, out_p,
                all_clusters=fg['ranked'], draw_bg_clusters=True, banner_prefix='PASS-2 CONTEXT',
            )
            self.assertTrue(os.path.exists(out_p))
            tbl = format_v3_metric_table(fg, fg['finalists'], cues, ref_frame)
            self.assertIn('Global_L->R', tbl)
            prompt = build_context_preserving_pass2_prompt('left chair', 'chair', 1, 'clear match', [1, 2], tbl, ref_frame)
            self.assertIn('KEEP Pass-1 pick #1 UNLESS', prompt)

    def test_09_e2d_decoupled_extent_trigger_bounds(self):
        good_wider = {'atomic_bbox': [0, 0, 0.5, 0.5, 0.5, 0.8], 'complete_bbox': [0, 0, 0.6, 0.65, 0.65, 1.0]}
        trig, meta = should_trigger_extent_selector(good_wider)
        self.assertTrue(trig)
        self.assertLess(meta['iou'], 0.85)
        # Symmetric tighter trimmed complete box (8/9 Dev-250 multiExt opps have vol_ratio in 0.36..0.77)
        good_tighter = {'atomic_bbox': [0, 0, 0.5, 0.8, 0.8, 1.2], 'complete_bbox': [0, 0, 0.5, 0.6, 0.6, 1.0]}
        trig2, meta2 = should_trigger_extent_selector(good_tighter)
        self.assertTrue(trig2)
        self.assertLess(meta2['vol_ratio'], 1.0)

    def test_10_e2d_skips_identical_or_exploding_and_strict_parser(self):
        ident = {'atomic_bbox': [0, 0, 0.5, 0.5, 0.5, 0.8], 'complete_bbox': [0, 0, 0.5, 0.5, 0.5, 0.8]}
        self.assertFalse(should_trigger_extent_selector(ident)[0])
        huge = {'atomic_bbox': [0, 0, 0.5, 0.5, 0.5, 0.8], 'complete_bbox': [0, 0, 0.5, 2.0, 2.0, 2.0]}
        self.assertFalse(should_trigger_extent_selector(huge)[0])

        self.assertEqual(parse_extent_response('{"reason":"full door","extent":"complete"}')['extent'], 'complete')
        self.assertEqual(parse_extent_response('{"reason":"tight","extent":"atomic"}')['extent'], 'atomic')
        self.assertEqual(parse_extent_response('{"extent":"bogus"}')['extent'], 'atomic')
        self.assertEqual(parse_extent_response('no json here')['extent'], 'atomic')

    def test_11_e2_full_adjudication_triggers_p2_and_decoupled_extent(self):
        with tempfile.TemporaryDirectory() as td:
            rgb_p, dep_p, T_d2w, info, axis, pts_scene, cols_scene, loci, fg, anchors_meta, anchors_pts, ref_frame, cues = _make_synthetic_scene(td)

            class FakeClient:
                def __init__(self):
                    self.calls = 0

                def response(self, messages):
                    self.calls += 1
                    txt = str(messages[0]['content'][-1]['text'])
                    if 'extent' in txt and 'Panel A (CYAN' in txt:
                        return '{"reason": "Panel B covers full chair legs cleanly", "extent": "complete"}'
                    if 'ANTI-FLIP VERIFICATION RULES' in txt:
                        return '{"visual_diff": "#1 clear", "spatial_check": "#1 left", "attr_verdict": "match", "rel_verdict": "match", "pick": 1}'
                    return '{"reason": "#1 matches left chair", "attr_verdict": "match", "rel_verdict": "match", "runner_up": 2, "pick": 1}'

            cli = FakeClient()
            res = adjudicate_sparf_v3_from_state(
                idx=0, desc='left chair', target_cls='chair',
                pts_scene=pts_scene, cols_scene=cols_scene, loci=loci, fg=fg, cues=cues,
                ref_frame=ref_frame, anchors_meta=anchors_meta, anchors_pts=anchors_pts,
                active_triples=[(rgb_p, dep_p, T_d2w)], info=info, axis=axis,
                out_img_dir=os.path.join(td, 'imgs'), client=cli,
                enable_e2a=True, enable_e2b=True, enable_e2c=True, enable_e2d=True,
            )
            self.assertEqual(cli.calls, 3)  # Pass-1 + Pass-2 + Decoupled Extent
            self.assertEqual(res['pick'], 1)
            self.assertTrue(res['two_pass_used'])
            self.assertTrue(res['needs_frame_warning'])
            self.assertEqual(res['extent_selected'], 'complete')
            self.assertEqual(res['pred_bbox'], loci[0]['complete_bbox'])

    def test_12_pool_v2_to_eval_stage_e_roundtrip_and_deltas(self):
        with tempfile.TemporaryDirectory() as td:
            rgb_p, dep_p, T_d2w, info, axis, pts_scene, cols_scene, loci, fg, anchors_meta, anchors_pts, ref_frame, cues = _make_synthetic_scene(td)
            pool_dir = os.path.join(td, 'pool_v2')
            write_sparf_pool_v2_query(
                pool_dir=pool_dir, idx=0, scene='scene0001_00', desc='left chair',
                sanitized_parse={'target_cls': 'chair', 'alt_target_class': '', 'anchors': ['table'], 'explicit_anchors': ['table']},
                lex={'prompts': ['chair'], 'weights': {'chair': 1.0}},
                cues=cues,
                base_frame_indices=[0], zoom_frame_indices=[], active_frame_indices=[0],
                all_triples=[(rgb_p, dep_p, T_d2w)],
                loci=loci, anchors_meta=anchors_meta, anchors_pts=anchors_pts,
                pts_scene=pts_scene, cols_scene=cols_scene,
                info=info, axis=axis, ref_frame=ref_frame, fg=fg,
                zoom_triggered=False, zoom_reason='', synonym_fallback_used=False,
                dep_cache={},
            )
            anno_p = os.path.join(td, 'anno.json')
            # GT matches complete_bbox so E2-D extent switch becomes constructive!
            with open(anno_p, 'w', encoding='utf-8') as f:
                json.dump([{'scene_id': 'scene0001_00', 'description': 'left chair', 'type': 'multiple', 'gt_bbox': loci[0]['complete_bbox']}], f)

            # 1) Dry-run geometry check (0 API)
            args_dry = ese.build_arg_parser().parse_args([
                '--pool_dir', pool_dir, '--anno', anno_p, '--all_e2', '--dry_run_geometry',
            ])
            dry_res = ese.run_stage_e_eval(args_dry)
            self.assertEqual(dry_res['n'], 1)
            self.assertEqual(dry_res['mext50'], 1)

            # 2) Full VLM eval check with fake client
            class FakeClient:
                def response(self, messages):
                    txt = str(messages[0]['content'][-1]['text'])
                    if 'Panel A (CYAN' in txt:
                        return '{"reason": "full", "extent": "complete"}'
                    return '{"reason": "#1", "attr_verdict": "match", "rel_verdict": "match", "pick": 1}'

            out_jsonl = os.path.join(td, 'stage_e_out.jsonl')
            args_vlm = ese.build_arg_parser().parse_args([
                '--pool_dir', pool_dir, '--anno', anno_p, '--out', out_jsonl,
                '--img_dir', os.path.join(td, 'imgs'), '--all_e2',
            ])
            summary = ese.run_stage_e_eval(args_vlm, client=FakeClient())
            self.assertEqual(summary['acc50'], 100.0)
            self.assertIn('TAB-Official (released)', summary['deltas'])
            self.assertTrue(os.path.exists(out_jsonl + '.manifest.json'))

    def test_13_a1_a2_palette8_prompt_and_pass2_color_invariance(self):
        # A1: Top-7 Pass-1 prompt must use PALETTE_8_NAMES (TEAL, GOLD), NEVER wrap to BLUE/ORANGE!
        fids = [10, 20, 30, 40, 50, 60, 70]
        slot_map = {cid: i for i, cid in enumerate(fids)}
        p1 = build_v3_pass1_prompt('left chair', 'chair', 'tbl', fids, slot_map=slot_map, has_wide_rgb=True)
        self.assertIn('#60=TEAL', p1)
        self.assertIn('#70=GOLD', p1)
        self.assertNotIn('#60=BLUE', p1)
        # A2: Pass-2 contenders [#60, #70] MUST preserve TEAL and GOLD from Pass-1!
        p2 = build_context_preserving_pass2_prompt('left chair', 'chair', 60, 'why', [60, 70], 'tbl', {}, slot_map=slot_map)
        self.assertIn('#60=TEAL', p2)
        self.assertIn('#70=GOLD', p2)
        self.assertNotIn('#60=BLUE', p2)

    def test_14_a3_a6_e2d_forces_thinking0_and_strips_think_tags(self):
        # A6: strip <think> and reject bool/non-string
        self.assertEqual(parse_extent_response('<think>check box</think>{"reason":"full","extent":"complete"}')['extent'], 'complete')
        self.assertEqual(parse_extent_response('{"extent": true}')['extent'], 'atomic')
        # A3: verify E2-D forces TAB_THINKING=0 and restores TAB_THINKING=1 afterwards
        with tempfile.TemporaryDirectory() as td:
            rgb_p, dep_p, T_d2w, info, axis, pts_scene, cols_scene, loci, fg, anchors_meta, anchors_pts, ref_frame, cues = _make_synthetic_scene(td)
            seen_thinking = []

            class SpyClient:
                def response(self, messages):
                    txt = str(messages[0]['content'][-1]['text'])
                    if 'Panel A (CYAN' in txt:
                        seen_thinking.append((os.environ.get('TAB_THINKING'), os.environ.get('TAB_API_MAX_TOKENS'), os.environ.get('TAB_THINKING_BUDGET')))
                        return '{"reason":"full","extent":"complete"}'
                    return '{"reason":"#1","attr_verdict":"match","rel_verdict":"match","pick":1}'

            old_env = {k: os.environ.get(k) for k in ('TAB_THINKING', 'TAB_API_MAX_TOKENS', 'TAB_THINKING_BUDGET')}
            try:
                os.environ['TAB_THINKING'] = '1'
                os.environ['TAB_API_MAX_TOKENS'] = '2048'
                os.environ['TAB_THINKING_BUDGET'] = '1024'
                adjudicate_sparf_v3_from_state(
                    idx=0, desc='left chair', target_cls='chair',
                    pts_scene=pts_scene, cols_scene=cols_scene, loci=loci, fg=fg, cues=cues,
                    ref_frame=ref_frame, anchors_meta=anchors_meta, anchors_pts=anchors_pts,
                    active_triples=[(rgb_p, dep_p, T_d2w)], info=info, axis=axis,
                    out_img_dir=os.path.join(td, 'imgs'), client=SpyClient(),
                    enable_e2a=True, enable_e2b=True, enable_e2c=False, enable_e2d=True,
                )
                self.assertEqual(seen_thinking, [('0', '256', None)])
                self.assertEqual(os.environ.get('TAB_THINKING'), '1')
                self.assertEqual(os.environ.get('TAB_API_MAX_TOKENS'), '2048')
                self.assertEqual(os.environ.get('TAB_THINKING_BUDGET'), '1024')
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_15_a4_incremental_resume_trim_and_run_id_guard(self):
        with tempfile.TemporaryDirectory() as td:
            rgb_p, dep_p, T_d2w, info, axis, pts_scene, cols_scene, loci, fg, anchors_meta, anchors_pts, ref_frame, cues = _make_synthetic_scene(td)
            pool_dir = os.path.join(td, 'pool_v2')
            write_sparf_pool_v2_query(
                pool_dir=pool_dir, idx=0, scene='scene0001_00', desc='left chair',
                sanitized_parse={'target_cls': 'chair', 'alt_target_class': '', 'anchors': ['table'], 'explicit_anchors': ['table']},
                lex={'prompts': ['chair'], 'weights': {'chair': 1.0}}, cues=cues,
                base_frame_indices=[0], zoom_frame_indices=[], active_frame_indices=[0],
                all_triples=[(rgb_p, dep_p, T_d2w)], loci=loci, anchors_meta=anchors_meta, anchors_pts=anchors_pts,
                pts_scene=pts_scene, cols_scene=cols_scene, info=info, axis=axis, ref_frame=ref_frame, fg=fg,
                zoom_triggered=False, zoom_reason='', synonym_fallback_used=False, dep_cache={},
            )
            anno_p = os.path.join(td, 'anno.json')
            with open(anno_p, 'w', encoding='utf-8') as f:
                json.dump([{'scene_id': 'scene0001_00', 'description': 'left chair', 'type': 'multiple', 'gt_bbox': loci[0]['complete_bbox']}], f)
            out_jsonl = os.path.join(td, 'res.jsonl')

            class CountClient:
                def __init__(self):
                    self.calls = 0

                def response(self, messages):
                    self.calls += 1
                    txt = str(messages[0]['content'][-1]['text'])
                    if 'Panel A (CYAN' in txt:
                        return '{"reason":"full","extent":"complete"}'
                    return '{"reason":"#1","attr_verdict":"match","rel_verdict":"match","pick":1}'

            c1 = CountClient()
            args1 = ese.build_arg_parser().parse_args([
                '--pool_dir', pool_dir, '--anno', anno_p, '--out', out_jsonl,
                '--img_dir', os.path.join(td, 'imgs'), '--all_e2', '--thinking', '0',
            ])
            ese.run_stage_e_eval(args1, client=c1)
            self.assertGreater(c1.calls, 0)

            # Append a corrupted trailing line and verify --resume trims it and skips idx=0 (0 new calls!)
            with open(out_jsonl, 'ab') as f:
                f.write(b'{"idx": 999, "truncated')
            c2 = CountClient()
            args2 = ese.build_arg_parser().parse_args([
                '--pool_dir', pool_dir, '--anno', anno_p, '--out', out_jsonl,
                '--img_dir', os.path.join(td, 'imgs'), '--all_e2', '--thinking', '0', '--resume',
            ])
            ese.run_stage_e_eval(args2, client=c2)
            self.assertEqual(c2.calls, 0)

            # Changing --thinking 1 must fail fast on --resume (run_id mismatch!)
            args3 = ese.build_arg_parser().parse_args([
                '--pool_dir', pool_dir, '--anno', anno_p, '--out', out_jsonl,
                '--img_dir', os.path.join(td, 'imgs'), '--all_e2', '--thinking', '1', '--resume',
            ])
            with self.assertRaises(ValueError):
                ese.run_stage_e_eval(args3, client=c2)

    def test_16_a5_low_p1_confidence_triggers_pass2_gate(self):
        run, reason, _ = should_trigger_pass2_gated(
            p1_pick=1,
            p1_parsed={'attr_verdict': 'match', 'rel_verdict': 'match', 'confidence': 'low', 'runner_up': None},
            fg_result={'margin_top1_top2': 0.35},
            cues={'directions': [], 'ordinals': [], 'between': False},
            n_clusters=3,
            finalist_ids=[1, 2, 3],
            dual_frame_diag={'needs_frame_warning': False},
        )
        self.assertTrue(run)
        self.assertIn('low_p1_confidence', reason)

    def test_17_v31_hard30_fixes_proximity_no_warn_runner_up_skip_multi_anchor(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, T_d2w, _, axis, pts_scene, _, _, fg, _, _, ref_frame, cues = _make_synthetic_scene(td)
            # 1) PROXIMITY_ONLY with 180 deg camera must NOT trigger viewpoint warning (protects idx=239)
            prox_rf = dict(ref_frame, mode='PROXIMITY_ONLY')
            diag = compute_dual_frame_diagnostics(prox_rf, fg['finalists'], [], T_d2w, axis, pts_scene=pts_scene)
            self.assertGreaterEqual(diag['frame_disagreement_deg'], 175.0)
            self.assertFalse(diag['needs_frame_warning'])
            # 2) Standalone vlm_runner_up with high confidence + high margin + FG agreement must SKIP Pass-2
            run, reason, _ = should_trigger_pass2_gated(
                p1_pick=1,
                p1_parsed={'attr_verdict': 'match', 'rel_verdict': 'match', 'confidence': 'high', 'runner_up': 2},
                fg_result={'margin_top1_top2': 0.30},
                cues={'directions': ['left'], 'ordinals': [], 'between': False},
                n_clusters=3,
                finalist_ids=[1, 2, 3],
                dual_frame_diag=diag,
            )
            self.assertFalse(run)
            self.assertEqual(reason, 'skip_high_conf_p1')
            # 3) Multi-anchor surface distances + plural (x2) count appear in metric table
            multi_anc = [
                {'label': 'monitor', 'bbox': [-0.8, 0.5, 0.5, 0.4, 0.2, 0.4]},
                {'label': 'monitor', 'bbox': [-0.4, 0.5, 0.5, 0.4, 0.2, 0.4]},
                {'label': 'bucket', 'bbox': [0.8, 0.4, 0.3, 0.3, 0.3, 0.4]},
            ]
            tbl = format_v3_metric_table(fg, fg['finalists'], cues, ref_frame, anchors_meta=multi_anc)
            self.assertIn('monitor:', tbl)
            self.assertIn('(x2)', tbl)
            self.assertIn('bucket:', tbl)


if __name__ == '__main__':
    unittest.main()
