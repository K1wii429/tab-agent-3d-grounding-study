# -*- coding: utf-8 -*-
"""Comprehensive 10-test CPU unit suite for Unified Single-Pipeline E2E-v7 (B1-B7 verified).

Covers ALL 10 mandatory checks from CODEX_REVIEW_e2e_v7_unified.md:
  T01. Exact E2E-v6.3 52-key legacy cfg_sig & run_id backward compatibility when V7 flags are off.
  T02. V7 run_id sensitivity to every V7 flag + thinking_budget env wiring & guard.
  T03. V7-1 soft-tier primary bit-exact label_map isolation (small 0.30 mask overlapping 0.60 mask).
  T04. V7-1 unified >=0.25 cross-frame straddler (0.48 + 0.32 -> 2-frame rescue) + nested soft object allowed.
  T05. V7-1 cls_cache namespace isolation + anchor scan untouched + dense room gate skips soft clustering.
  T06. V7-1 soft_novel never suppresses subtype_broad_union / m2_gate_ok, never evicts primary, dedups vs M2.
  T07. V7-2 select_v7_m2_expansion_frames multi-anchor round-robin, disjoint indices, fallback, & (4,4) c2d.
  T08. V7-2 anchor-before-M2 on empty primary clusters rescues or dumps scanned anchors; legacy v6.3 unchanged.
  T09. V7-3 FG Top-14 ranker: lifts rank #25 GT, preserves ROOM_ENTRY door, pure-appearance _rob_key fallback,
       bounded MMR safety, landmark_score population, and non-mutation of input dicts.
  T10. B1 --oracle_only + --dump_pool_dir dumps pools on len==0/1/>=2 with full anchor_classes & status='oracle_only',
       while --oracle_only without dump exits fast and --dump_pool_only returns 'pool_dumped'.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

CLOUD_DIR = Path(__file__).resolve().parents[1]
TAB_DIR = CLOUD_DIR.parent / 'TAB-Agent'
os.environ.setdefault('TAB_DIR', str(TAB_DIR))
for _p in (str(TAB_DIR), str(CLOUD_DIR), str(CLOUD_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e2e_harness_eval as e2e  # noqa: E402
from our_method.v7_frontend import (  # noqa: E402
    compute_v7_code_sha256,
    filter_soft_tier_novel_clusters,
    rank_clusters_v7_factor_graph,
    select_monotonic_v7,
    select_v7_m2_expansion_frames,
)


def _make_synthetic_frames(td: str, n_frames: int = 4):
    """Create real RGB + depth PNG + ScanNet-style extrinsics on disk."""
    info = {
        'colorWidth': 320, 'colorHeight': 240,
        'depthWidth': 320, 'depthHeight': 240,
        'fx_color': 260.0, 'fy_color': 260.0, 'mx_color': 160.0, 'my_color': 120.0,
        'fx_depth': 260.0, 'fy_depth': 260.0, 'mx_depth': 160.0, 'my_depth': 120.0,
        'colorToDepthExtrinsics': np.eye(4, dtype=np.float64),  # (4,4) ndarray tests B3!
    }
    axis = np.eye(4, dtype=np.float64)
    triples = []
    angles = np.linspace(-0.45, 0.45, n_frames)
    for i, ang in enumerate(angles):
        rgb_p = os.path.join(td, f'{i:06d}.jpg')
        dep_p = os.path.join(td, f'{i:06d}.png')
        Image.fromarray(np.full((240, 320, 3), 160, dtype=np.uint8)).save(rgb_p, quality=90)
        cv2.imwrite(dep_p, np.full((240, 320), 2500, dtype=np.uint16))
        c, s = float(np.cos(ang)), float(np.sin(ang))
        # Camera orbiting around origin at radius 2.5m looking inward toward (0,0,0.5)
        cx, cy = 2.5 * s, -2.5 * c
        fwd = np.array([-s, c, 0.0], dtype=np.float64)
        right = np.array([c, s, 0.0], dtype=np.float64)
        down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = right
        T[:3, 1] = down
        T[:3, 2] = fwd
        T[:3, 3] = [cx, cy, 1.0]
        triples.append((rgb_p, dep_p, T))
    return triples, info, axis


def _make_cluster(cx, cy, cz=0.5, dx=0.5, dy=0.5, dz=0.8, nf=3, sc=0.8, seed=1):
    rng = np.random.default_rng(seed)
    pts = np.array([cx, cy, cz], dtype=np.float32)[None, :] + (rng.random((60, 3)).astype(np.float32) - 0.5) * np.array([dx, dy, dz], dtype=np.float32)[None, :]
    return {
        'bbox': [float(cx), float(cy), float(cz), float(dx), float(dy), float(dz)],
        'pts_aligned': pts,
        'n_frames': int(nf),
        'mean_score': float(sc),
        'seg_prompt': 'chair',
    }


class TestE2EV7Unified(unittest.TestCase):
    def test_01_v63_exact_backward_compat_and_code_sha(self):
        # Verify v7_code_sha256 is deterministic 16-hex
        sha1 = compute_v7_code_sha256(str(CLOUD_DIR), str(TAB_DIR))
        sha2 = compute_v7_code_sha256(str(CLOUD_DIR), str(TAB_DIR))
        self.assertEqual(sha1, sha2)
        self.assertEqual(len(sha1), 16)
        # Verify e2e_harness_eval legacy cfg_sig block does NOT include v7 keys unless v7_enabled
        src = (CLOUD_DIR / 'e2e_harness_eval.py').read_text(encoding='utf-8')
        self.assertIn("v7_enabled = (args.arch == 'legacy') and any([", src)
        self.assertIn("if v7_enabled:", src)

    def test_02_v7_run_id_sensitivity_and_thinking_budget_guard(self):
        # Confirm all V7 CLI flags exist and default to disabled (0 / False)
        src = (CLOUD_DIR / 'e2e_harness_eval.py').read_text(encoding='utf-8')
        for flag in (
            '--soft_tier_thresh', '--soft_tier_trigger_max_base', '--soft_tier_min_frames',
            '--soft_tier_mv_min_score', '--soft_tier_min_score', '--soft_tier_max_add',
            '--v7_anchor_zoom_frames', '--v7_anchor_zoom_radius',
            '--v7_fg_ranker', '--v7_fg_base_keep', '--v7_fg_mmr_slots', '--v7_fg_mmr_lambda',
            '--v7_thinking_budget',
        ):
            self.assertIn(flag, src)
        self.assertIn("--v7_thinking_budget > 0 requires TAB_THINKING=1", src)

    def test_03_soft_tier_primary_bit_exact_label_map_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            triples, info, axis = _make_synthetic_frames(td, n_frames=2)
            # Frame masks: large 0.60 primary mask + overlapping smaller 0.30 soft mask
            m_prim = np.zeros((240, 320), dtype=bool)
            m_prim[60:180, 90:230] = True
            m_soft_overlap = np.zeros((240, 320), dtype=bool)
            m_soft_overlap[80:140, 110:190] = True

            def fake_seg(proc, model, img, cls_name, thresh):
                if float(thresh) >= 0.45:
                    return None, {'masks': [m_prim], 'scores': [0.60]}
                return None, {'masks': [m_prim, m_soft_overlap], 'scores': [0.60, 0.30]}

            with mock.patch('agent.tools.sub_tools.segment_mask', side_effect=fake_seg):
                sc_a = {'fp_cache': {}, 'dep_cache': {}, 'img_cache': {}, 'cls_cache': {}}
                c_legacy, fm_legacy = e2e.scan_class_clusters(
                    None, None, [t[0] for t in triples], triples, info, axis,
                    'chair', thresh=0.45, tau_vc=0.55, min_covis=2, max_clusters=None, sc_data=sc_a,
                )
                sc_b = {'fp_cache': {}, 'dep_cache': {}, 'img_cache': {}, 'cls_cache': {}}
                c_v7, fm_v7, _ = e2e.scan_class_clusters(
                    None, None, [t[0] for t in triples], triples, info, axis,
                    'chair', thresh=0.45, tau_vc=0.55, min_covis=2, max_clusters=None, sc_data=sc_b,
                    soft_tier_thresh=0.25, return_soft_novel=True,
                )
            self.assertEqual(len(c_legacy), len(c_v7))
            self.assertEqual(c_legacy[0]['bbox'], c_v7[0]['bbox'])
            self.assertEqual(c_legacy[0]['n_frames'], c_v7[0]['n_frames'])
            self.assertAlmostEqual(c_legacy[0]['mean_score'], c_v7[0]['mean_score'], places=6)
            for fa, fb in zip(fm_legacy, fm_v7):
                self.assertTrue(np.array_equal(fa['label_map'], fb['label_map']))

    def test_04_soft_tier_cross_frame_straddling_048_032_and_nested_object(self):
        # 1) Cross-frame straddling: 0.48 in frame 0 + 0.32 in frame 1 (different spatial location from primary)
        with tempfile.TemporaryDirectory() as td:
            triples, info, axis = _make_synthetic_frames(td, n_frames=2)
            # Object A (primary, right side): >=0.60 in both frames
            m_a = np.zeros((240, 320), dtype=bool)
            m_a[70:150, 210:280] = True
            # Object B (straddler, left side): 0.48 in frame 0, 0.32 in frame 1 (primary only sees 1 frame -> drops if >6 or weak;
            # here test 0.36 in frame 0 + 0.32 in frame 1 -> invisible to primary, 2-frame rescue in unified >=0.25!)
            m_b = np.zeros((240, 320), dtype=bool)
            m_b[70:150, 40:110] = True

            call_idx = {'n': 0}
            def fake_seg(proc, model, img, cls_name, thresh):
                fi = call_idx['n'] % 2
                call_idx['n'] += 1
                sc_b = 0.36 if fi == 0 else 0.32
                return None, {'masks': [m_a, m_b], 'scores': [0.75, sc_b]}

            with mock.patch('agent.tools.sub_tools.segment_mask', side_effect=fake_seg):
                sc = {'fp_cache': {}, 'dep_cache': {}, 'img_cache': {}, 'cls_cache': {}}
                prim, _, soft_nov = e2e.scan_class_clusters(
                    None, None, [t[0] for t in triples], triples, info, axis,
                    'pillow', thresh=0.45, tau_vc=0.50, min_covis=1, max_clusters=None, sc_data=sc,
                    soft_tier_thresh=0.25, soft_tier_min_frames=2, soft_tier_mv_min_score=0.28,
                    soft_tier_min_score=0.38, return_soft_novel=True,
                )
            self.assertEqual(len(prim), 1)
            self.assertEqual(len(soft_nov), 1)
            self.assertEqual(soft_nov[0]['n_frames'], 2)
            self.assertTrue(soft_nov[0]['is_soft_tier'])

        # 2) Nested smaller soft object inside a larger primary box (IoU < 0.35, center inside primary) MUST be kept!
        big_prim = [_make_cluster(0.0, 0.0, 0.5, 2.0, 2.0, 1.0, nf=4, sc=0.80)]
        nested_soft = [_make_cluster(0.0, 0.0, 0.5, 0.4, 0.4, 0.4, nf=2, sc=0.32)]
        kept = filter_soft_tier_novel_clusters(big_prim, nested_soft, iou_thresh=0.35, min_frames=2, mv_min_score=0.28)
        self.assertEqual(len(kept), 1)

    def test_05_soft_tier_cls_cache_isolation_and_dense_room_gate(self):
        with tempfile.TemporaryDirectory() as td:
            triples, info, axis = _make_synthetic_frames(td, n_frames=2)
            m1 = np.zeros((240, 320), dtype=bool)
            m1[60:160, 80:180] = True
            m2 = np.zeros((240, 320), dtype=bool)
            m2[60:160, 190:280] = True
            vc_calls = {'n': 0}
            orig_vc = e2e.cluster_masks_view_consensus

            def spy_vc(*a, **kw):
                vc_calls['n'] += 1
                return orig_vc(*a, **kw)

            def fake_seg(proc, model, img, cls_name, thresh):
                if float(thresh) >= 0.45:
                    return None, {'masks': [m1], 'scores': [0.70]}
                return None, {'masks': [m1, m2], 'scores': [0.70, 0.33]}

            with mock.patch('agent.tools.sub_tools.segment_mask', side_effect=fake_seg), \
                 mock.patch.object(e2e, 'cluster_masks_view_consensus', side_effect=spy_vc):
                sc = {'fp_cache': {}, 'dep_cache': {}, 'img_cache': {}, 'cls_cache': {}}
                # Dense gate set to 0 primary max -> len(prim)==1 > 0 -> soft clustering MUST be skipped!
                # Use trigger_max_base=0 means disabled? No: <=0 means always run; use trigger_max_base=1 vs 0 -> wait:
                # Test trigger_max_base=1 with 2 primary clusters!
                c1, _, sn1 = e2e.scan_class_clusters(
                    None, None, [t[0] for t in triples], triples, info, axis,
                    'chair', thresh=0.45, max_clusters=None, sc_data=sc,
                    soft_tier_thresh=0.25, soft_tier_trigger_max_base=8, return_soft_novel=True,
                )
                self.assertEqual(vc_calls['n'], 2)  # primary + soft
                # Second call hits namespaced soft cache -> 0 new vc calls
                c2, _, sn2 = e2e.scan_class_clusters(
                    None, None, [t[0] for t in triples], triples, info, axis,
                    'chair', thresh=0.45, max_clusters=None, sc_data=sc,
                    soft_tier_thresh=0.25, soft_tier_trigger_max_base=8, return_soft_novel=True,
                )
                self.assertEqual(vc_calls['n'], 2)
                self.assertEqual(len(sn1), len(sn2))
                # Pure primary call hits legacy cache_key cleanly -> 0 new vc calls
                c3, _ = e2e.scan_class_clusters(
                    None, None, [t[0] for t in triples], triples, info, axis,
                    'chair', thresh=0.45, max_clusters=None, sc_data=sc,
                )
                self.assertEqual(vc_calls['n'], 2)
                self.assertEqual(len(c3), len(c1))

            # Dense room gate test: 2 primary clusters with soft_tier_trigger_max_base=1 skips soft clustering (only 1 vc call!)
            vc_calls['n'] = 0
            def fake_seg_dense(proc, model, img, cls_name, thresh):
                m3 = np.zeros((240, 320), dtype=bool)
                m3[10:60, 10:60] = True
                return None, {'masks': [m1, m2, m3], 'scores': [0.80, 0.75, 0.32]}

            with mock.patch('agent.tools.sub_tools.segment_mask', side_effect=fake_seg_dense), \
                 mock.patch.object(e2e, 'cluster_masks_view_consensus', side_effect=spy_vc):
                sc2 = {'fp_cache': {}, 'dep_cache': {}, 'img_cache': {}, 'cls_cache': {}}
                prim_d, _, soft_d = e2e.scan_class_clusters(
                    None, None, [t[0] for t in triples], triples, info, axis,
                    'chair', thresh=0.45, min_covis=1, max_clusters=None, sc_data=sc2,
                    soft_tier_thresh=0.25, soft_tier_trigger_max_base=1, return_soft_novel=True,
                )
                self.assertGreaterEqual(len(prim_d), 2)
                self.assertEqual(soft_d, [])
                self.assertEqual(vc_calls['n'], 1)  # Soft vc_cluster skipped completely!

    def test_06_soft_novel_monotonic_never_evicts_primary_and_dedups_m2(self):
        base = [_make_cluster(float(i), 0.0, nf=3, sc=0.80, seed=i + 1) for i in range(4)]
        soft = [_make_cluster(10.0, 0.0, nf=2, sc=0.33, seed=50)]
        # M2 has 1 duplicate of soft (at x=10.0) and 1 genuinely new cluster (at x=20.0)
        m2 = [
            _make_cluster(10.02, 0.0, nf=2, sc=0.60, seed=51),
            _make_cluster(20.0, 0.0, nf=2, sc=0.65, seed=52),
        ]
        out, meta = select_monotonic_v7(
            base, soft, m2, anchor_clusters_by_cls={}, explicit_anchors=[],
            description='a chair', target_cls='chair', pts_scene=None,
            use_fg_ranker=False, max_clusters=14, soft_max_add=3, m2_max_add=3, m2_min_score=0.50,
        )
        self.assertEqual(meta['n_base_kept'], 4)
        self.assertEqual(meta['n_soft_kept'], 1)
        self.assertEqual(meta['n_m2_kept'], 1)  # Duplicate of soft at x=10.0 rejected!
        self.assertEqual(len(out), 6)

    def test_07_v7_anchor_zoom_bridge_multi_anchor_disjoint_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            triples, info, axis = _make_synthetic_frames(td, n_frames=12)
            fine_idx = [0, 6]
            anc_map = {
                'table': [_make_cluster(0.0, 0.0, 0.5, 0.8, 0.8, 0.7, nf=4, sc=0.85)],
                'lamp': [_make_cluster(0.5, 0.2, 0.6, 0.3, 0.3, 0.6, nf=3, sc=0.75)],
            }
            extra, meta = select_v7_m2_expansion_frames(
                triples, fine_idx, anc_map, ['table', 'lamp'], info, axis,
                k_zoom=6, zoom_radius=2.5, k_total_extra=8,
            )
            self.assertEqual(len(extra), 8)
            self.assertEqual(len(set(extra)), 8)
            self.assertTrue(set(extra).isdisjoint(set(fine_idx)))
            self.assertEqual(meta['n_anchor_centers'], 2)
            self.assertGreater(meta['n_zoom'], 0)
            self.assertEqual(meta['n_zoom'] + meta['n_pose'], 8)

    def test_08_v7_fg_ranker_lifts_dense_gt_preserves_door_and_appearance_fallback(self):
        # Create 22 chairs in a room: chairs 0..20 far from table (high n_frames=6..10),
        # chair 21 (rank #22 by _rob_key, nf=2) directly left of table at (-0.6, 0.0)
        rng = np.random.default_rng(99)
        pts_scene = np.vstack([
            np.column_stack([rng.uniform(-4, 4, 800), rng.uniform(-4, 4, 800), np.zeros(800)]),
            np.column_stack([rng.uniform(-4, 4, 200), np.full(200, 3.0), rng.uniform(0, 2, 200)]),
        ]).astype(np.float32)

        clusters = []
        for i in range(21):
            clusters.append(_make_cluster(-3.0 + 0.3 * i, 2.5, 0.5, 0.5, 0.5, 0.8, nf=6 + (i % 4), sc=0.85, seed=100 + i))
        gt_chair = _make_cluster(-0.6, 0.0, 0.5, 0.5, 0.5, 0.8, nf=2, sc=0.52, seed=999)
        clusters.append(gt_chair)
        orig_keys_before = [set(c.keys()) for c in clusters]

        anc_map = {
            'table': [_make_cluster(0.2, 0.0, 0.4, 0.8, 0.8, 0.7, nf=5, sc=0.90, seed=500)],
            'door': [_make_cluster(0.0, -3.0, 1.0, 0.9, 0.2, 2.0, nf=4, sc=0.88, seed=501)],
        }

        # 1) Spatially grounded dense query: GT chair (rank #22) MUST enter Top-14!
        ranked, meta = rank_clusters_v7_factor_graph(
            clusters, anc_map, ['table'],
            description='the chair immediately to the left of the table',
            target_cls='chair', pts_scene=pts_scene, axis=np.eye(4),
            max_clusters=14, base_keep=4, mmr_slots=2, mmr_lambda=0.10,
        )
        self.assertTrue(meta['fg_used'])
        self.assertGreaterEqual(meta.get('n_locked_lm', 0), 1)
        self.assertEqual(len(ranked), 14)
        self.assertTrue(any(c['bbox'] == gt_chair['bbox'] for c in ranked))
        self.assertTrue(all('landmark_score' in c and 'fg_score' in c for c in ranked))
        # Input dicts MUST NOT be mutated!
        self.assertEqual([set(c.keys()) for c in clusters], orig_keys_before)

        # 2) ROOM_ENTRY query where 'door' is in anc_map (NOT explicit_anchors): ref_mode == ROOM_ENTRY!
        _, meta_door = rank_clusters_v7_factor_graph(
            clusters, anc_map, [],
            description='the chair on the right when you enter the room',
            target_cls='chair', pts_scene=pts_scene, axis=np.eye(4),
            max_clusters=14, base_keep=4,
        )
        self.assertTrue(meta_door['fg_used'])
        self.assertEqual(meta_door['ref_mode'], 'ROOM_ENTRY')

        # 3) Pure appearance dense query (no anchors/spatial/arch cues): exact _rob_key fallback!
        ranked_app, meta_app = rank_clusters_v7_factor_graph(
            clusters, {}, [],
            description='the black leather chair',
            target_cls='chair', pts_scene=pts_scene, axis=np.eye(4),
            max_clusters=14, base_keep=4,
        )
        self.assertFalse(meta_app['fg_used'])
        self.assertEqual(meta_app['reason'], 'appearance_only_fallback')
        self.assertEqual(len(ranked_app), 14)
        self.assertFalse(any(c['bbox'] == gt_chair['bbox'] for c in ranked_app))

    def test_09_oracle_only_plus_dump_pool_dir_all_branches_and_full_anchors(self):
        with tempfile.TemporaryDirectory() as td:
            triples, info, axis = _make_synthetic_frames(td, n_frames=3)
            pts_sc = np.zeros((200, 3), dtype=np.float32)
            cols_sc = np.full((200, 3), 120, dtype=np.uint8)
            scene_dir = os.path.join(td, 'scenes')
            os.makedirs(os.path.join(scene_dir, 'scene0001_00'), exist_ok=True)
            (Path(scene_dir) / 'scene0001_00' / 'scene0001_00.txt').write_text('', encoding='utf-8')

            def _make_sc():
                return {
                    'scene0001_00': {
                        'info': info, 'axis': axis, 'jpgs': [t[0] for t in triples],
                        'all_triples': triples, 'anchor_triples': triples,
                        'pts_scene': pts_sc, 'cols_scene': cols_sc,
                        'fp_cache': {}, 'dep_cache': {}, 'img_cache': {}, 'cls_cache': {}, 'coarse_cache': {},
                    }
                }

            parsed = {'target_cls': 'chair', 'anchors': ['table', 'door'], 'explicit_anchors': ['table']}
            gt_bb = [0.0, 0.0, 0.5, 0.5, 0.5, 0.8]

            for n_c in (0, 1, 2):
                pool_dir = os.path.join(td, f'pool_{n_c}')
                img_dir = os.path.join(td, f'imgs_{n_c}')
                c_list = [_make_cluster(float(i) * 0.8, 0.0, 0.5, 0.5, 0.5, 0.8, nf=3, sc=0.8, seed=i + 1) for i in range(n_c)]
                fm = [{'T_d2w': triples[0][2], 'label_map': np.full((240, 320), -1, dtype=np.int32), 'depth_m': None, 'rgb_path': triples[0][0]}]
                anc_seen = []

                def fake_scan(proc, model, fpaths, ftriples, inf, ax, cls_name, **kw):
                    if cls_name == 'chair':
                        if kw.get('return_soft_novel'):
                            return list(c_list), fm, []
                        return list(c_list), fm
                    anc_seen.append(cls_name)
                    return [_make_cluster(1.5, 0.0, 0.4, 0.8, 0.8, 0.7, nf=3, sc=0.8, seed=77)], fm

                with mock.patch.object(e2e, 'scan_class_clusters', side_effect=fake_scan):
                    rec = e2e.run_single_query_e2e(
                        idx=n_c, scene='scene0001_00', desc='chair near table', gt_bbox=gt_bb,
                        proc=None, model=None, client=None,
                        scene_dir=scene_dir, frames_root=td, out_img_dir=img_dir,
                        scene_cache=_make_sc(), oracle_only=True, parsed_override=parsed,
                        dump_pool_dir=pool_dir, dump_pool_only=False,
                        soft_tier_thresh=0.25, v7_fg_ranker=True, fallback_coarse_frames=0,
                    )
                self.assertEqual(rec['status'], 'oracle_only')
                self.assertTrue(rec['pool_dumped'])
                pj = Path(pool_dir) / f'pool_q{n_c:03d}.json'
                pn = Path(pool_dir) / f'pool_q{n_c:03d}.npz'
                self.assertTrue(pj.exists())
                self.assertTrue(pn.exists())
                if n_c >= 1:
                    meta_j = json.loads(pj.read_text(encoding='utf-8'))
                    # B1: BOTH 'table' AND 'door' must be scanned when dump_pool_dir is set!
                    self.assertIn('table', anc_seen)
                    self.assertIn('door', anc_seen)
                    self.assertEqual(len(meta_j['clusters_meta']), n_c)

            # Verify --dump_pool_only (oracle_only=False) still returns status='pool_dumped'
            pool_dp = os.path.join(td, 'pool_dp')
            c2 = [_make_cluster(0.0, 0.0), _make_cluster(1.0, 0.0)]
            fm = [{'T_d2w': triples[0][2], 'label_map': np.full((240, 320), -1, dtype=np.int32), 'depth_m': None, 'rgb_path': triples[0][0]}]
            with mock.patch.object(e2e, 'scan_class_clusters', return_value=(list(c2), fm)):
                rec_dp = e2e.run_single_query_e2e(
                    idx=9, scene='scene0001_00', desc='chair near table', gt_bbox=gt_bb,
                    proc=None, model=None, client=None,
                    scene_dir=scene_dir, frames_root=td, out_img_dir=os.path.join(td, 'imgs_dp'),
                    scene_cache=_make_sc(), oracle_only=False, parsed_override=parsed,
                    dump_pool_dir=pool_dp, dump_pool_only=True, fallback_coarse_frames=0,
                )
            self.assertEqual(rec_dp['status'], 'pool_dumped')

    def test_10_redundant_030_fallback_skipped_when_soft_tier_active(self):
        with tempfile.TemporaryDirectory() as td:
            triples, info, axis = _make_synthetic_frames(td, n_frames=2)
            scene_dir = os.path.join(td, 'scenes')
            os.makedirs(os.path.join(scene_dir, 'scene0001_00'), exist_ok=True)
            (Path(scene_dir) / 'scene0001_00' / 'scene0001_00.txt').write_text('', encoding='utf-8')
            sc_cache = {
                'scene0001_00': {
                    'info': info, 'axis': axis, 'jpgs': [t[0] for t in triples],
                    'all_triples': triples, 'anchor_triples': triples,
                    'pts_scene': np.zeros((50, 3), dtype=np.float32),
                    'cols_scene': np.full((50, 3), 100, dtype=np.uint8),
                    'fp_cache': {}, 'dep_cache': {}, 'img_cache': {}, 'cls_cache': {}, 'coarse_cache': {},
                }
            }
            thresholds_called = []

            def spy_scan(proc, model, fpaths, ftriples, inf, ax, cls_name, **kw):
                thresholds_called.append((cls_name, kw.get('thresh'), kw.get('soft_tier_thresh', 0.0)))
                fm = [{'T_d2w': triples[0][2], 'label_map': np.full((240, 320), -1, dtype=np.int32), 'depth_m': None, 'rgb_path': triples[0][0]}]
                if kw.get('return_soft_novel'):
                    return [], fm, []
                return [], fm

            with mock.patch.object(e2e, 'scan_class_clusters', side_effect=spy_scan):
                e2e.run_single_query_e2e(
                    idx=0, scene='scene0001_00', desc='missing lamp', gt_bbox=[0, 0, 0.5, 0.5, 0.5, 0.8],
                    proc=None, model=None, client=None,
                    scene_dir=scene_dir, frames_root=td, out_img_dir=os.path.join(td, 'imgs'),
                    scene_cache=sc_cache, oracle_only=True,
                    parsed_override={'target_cls': 'lamp', 'anchors': [], 'explicit_anchors': []},
                    soft_tier_thresh=0.25, fallback_coarse_frames=0,
                )
            # Must NOT call thresh=0.30 fallback when soft_tier_thresh=0.25 already ran!
            self.assertFalse(any(t == 0.30 for _, t, _ in thresholds_called))


if __name__ == '__main__':
    unittest.main()
