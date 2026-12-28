# -*- coding: utf-8 -*-
"""Regression test suite for B1-B5 blocking fixes and sparf_pool_v2 lossless CPU replay (T01-T15)."""
import hashlib
import io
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

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'TAB-Agent'))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'tab_cloud'))

import e2e_harness_eval as harness
from agent.client import Client
from our_method.sparf_canonical_view import (
    parse_canonical_response,
    render_online_rgb_finalist_strip,
    render_pairwise_verification_strip,
)
from our_method.sparf_factor_graph import build_reference_frame, extract_spatial_cues, score_candidates_factor_graph
from our_method.sparf_frustum import select_submodular_frustum_frames
from our_method.sparf_pipeline import (
    _scan_prompts_cached,
    adjudicate_sparf_from_state,
    run_single_query_sparf3d,
)
from our_method.sparf_pool_v2 import (
    load_sparf_pool_v2_query,
    reconstruct_active_triples,
    write_sparf_pool_v2_manifest,
    write_sparf_pool_v2_query,
)
from build_locked_val_split import attach_gt_bboxes_object_disjoint
from eval_sparf_pool_v2 import replay_single_query


def _make_info(w=160, h=120):
    return {
        'colorWidth': w, 'colorHeight': h,
        'depthWidth': w, 'depthHeight': h,
        'fx_color': 140.0, 'fy_color': 140.0, 'mx_color': w * 0.5, 'my_color': h * 0.5,
        'fx_depth': 140.0, 'fy_depth': 140.0, 'mx_depth': w * 0.5, 'my_depth': h * 0.5,
    }


def _make_synthetic_rgbd_frames(td, n_frames=3):
    triples = []
    for fi in range(n_frames):
        rgb_p = os.path.join(td, f'frame_{fi:04d}.jpg')
        dep_p = os.path.join(td, f'frame_{fi:04d}.png')
        arr = np.zeros((120, 160, 3), dtype=np.uint8)
        arr[:, :, 0] = np.clip(np.arange(160)[None, :] + fi * 15, 0, 255)
        arr[:, :, 1] = np.clip(np.arange(120)[:, None] + 40, 0, 255)
        arr[:, :, 2] = 120
        Image.fromarray(arr).save(rgb_p, quality=92)
        dep_u16 = np.full((120, 160), 2000, dtype=np.uint16)  # 2.0m plane
        cv2.imwrite(dep_p, dep_u16)
        T = np.eye(4, dtype=np.float64)
        T[0, 3] = 0.05 * fi
        triples.append((rgb_p, dep_p, T))
    return triples


def _make_box_pts(cx, cy, cz, sx=0.30, sy=0.30, sz=0.25, n=6):
    xs = np.linspace(cx - 0.5 * sx, cx + 0.5 * sx, n)
    ys = np.linspace(cy - 0.5 * sy, cy + 0.5 * sy, n)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, cz)], axis=1).astype(np.float32)


class TestSparfB1B5AndPoolV2(unittest.TestCase):
    def test_01_legacy_52_key_cfg_sig_preserved(self):
        src = (REPO_ROOT / 'tab_cloud' / 'e2e_harness_eval.py').read_text(encoding='utf-8')
        guard_i = src.index("if args.arch != 'legacy':")
        for key in (
            "cfg_sig['sparf_schema_rev']",
            "cfg_sig['sparf_code_sha256']",
            "cfg_sig['env_thinking_budget']",
            "cfg_sig['cached_parse_sha256']",
            "cfg_sig['rescue_policy']",
        ):
            self.assertGreater(src.index(key), guard_i)

    def test_02_sparf_run_id_differentiates_budget_and_pass2_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            anno_p = os.path.join(td, 'anno.json')
            desc = 'the chair left of the desk'
            json.dump([{'idx': 1, 'scene_id': 'scene0001_00', 'description': desc, 'gt_bbox': [0, 0, 0, 1, 1, 1]}], open(anno_p, 'w'))
            cp_p = os.path.join(td, 'cp.jsonl')
            with open(cp_p, 'w', encoding='utf-8') as f:
                f.write(json.dumps({
                    'idx': 1, 'scene_id': 'scene0001_00', 'target_cls': 'chair', 'alt_target_class': '',
                    'anchors': ['desk'], 'explicit_anchors': ['desk'],
                    'description_sha256': hashlib.sha256(desc.encode('utf-8')).hexdigest(),
                }) + '\n')

            def _get_run_id(out_name, extra_args, env_patch):
                out_p = os.path.join(td, out_name)
                fake_sam_mod = mock.MagicMock()
                fake_sam_mod.Sam3Processor.from_pretrained.return_value = mock.MagicMock()
                fake_sam_mod.Sam3Model.from_pretrained.return_value = mock.MagicMock()
                fake_torch = mock.MagicMock()
                fake_torch.float16 = 'fp16'
                argv = [
                    'e2e_harness_eval.py', '--arch', 'sparf3d', '--oracle_only', '--require_zero_api',
                    '--anno', anno_p, '--cached_parse', cp_p, '--out', out_p, '--img_dir', os.path.join(td, 'imgs'),
                ] + extra_args
                with mock.patch.dict(os.environ, env_patch, clear=False), \
                     mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_sam_mod}), \
                     mock.patch.object(sys, 'argv', argv), \
                     mock.patch.object(harness, '_run_sparf3d_query_wrapper', return_value={'idx': 1, 'scene_id': 'scene0001_00', 'status': 'ok', 'pred_bbox': None, 'pred_iou': 0.0}):
                    harness.main()
                return json.load(open(out_p + '.manifest.json', encoding='utf-8'))['run_id']

            r_b512 = _get_run_id('r1.jsonl', ['--sparf_pass2_mode', 'binary_v1'], {'TAB_THINKING': '1', 'TAB_THINKING_BUDGET': '512'})
            r_b1024 = _get_run_id('r2.jsonl', ['--sparf_pass2_mode', 'binary_v1'], {'TAB_THINKING': '1', 'TAB_THINKING_BUDGET': '1024'})
            r_p2off = _get_run_id('r3.jsonl', ['--sparf_pass2_mode', 'off'], {'TAB_THINKING': '1', 'TAB_THINKING_BUDGET': '1024'})
            self.assertNotEqual(r_b512, r_b1024)
            self.assertNotEqual(r_b1024, r_p2off)

    def test_03_incompatible_resume_and_duplicate_idx_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            anno_p = os.path.join(td, 'anno.json')
            desc = 'a red chair'
            json.dump([{'idx': 1, 'scene_id': 'scene0001_00', 'description': desc}], open(anno_p, 'w'))
            cp_p = os.path.join(td, 'cp.jsonl')
            with open(cp_p, 'w', encoding='utf-8') as f:
                f.write(json.dumps({
                    'idx': 1, 'scene_id': 'scene0001_00', 'target_cls': 'chair', 'anchors': [], 'explicit_anchors': [],
                    'description_sha256': hashlib.sha256(desc.encode('utf-8')).hexdigest(),
                }) + '\n')
            out_p = os.path.join(td, 'out.jsonl')
            json.dump({'run_id': 'deadbeef00000000', 'planned_ids': [1], 'cfg': {}}, open(out_p + '.manifest.json', 'w'))
            argv = ['e2e_harness_eval.py', '--arch', 'sparf3d', '--oracle_only', '--require_zero_api', '--anno', anno_p, '--cached_parse', cp_p, '--out', out_p]
            with mock.patch.object(sys, 'argv', argv):
                with self.assertRaises(RuntimeError):
                    harness.main()

    def test_04_empty_explicit_anchors_preserved_and_gt_fields_stripped(self):
        dirty = {
            'target_cls': 'chair', 'alt_target_class': 'seat',
            'anchors': ['table', 'door'], 'explicit_anchors': [],
            'gt_bbox': [1, 2, 3, 1, 1, 1], 'pred_iou': 0.99, 'object_id': '7', 'type': 'unique',
        }
        clean = harness._sanitize_parsed_override(dirty)
        self.assertEqual(clean['explicit_anchors'], [])
        self.assertEqual(clean['alt_target_class'], 'seat')
        for forbidden in ('gt_bbox', 'pred_iou', 'object_id', 'type'):
            self.assertNotIn(forbidden, clean)

        # Verify pipeline preserves explicit_anchors=[] instead of substituting ['table', 'door']!
        with tempfile.TemporaryDirectory() as td:
            triples = _make_synthetic_rgbd_frames(td, n_frames=2)
            sc_data = {'info': _make_info(), 'axis': np.eye(4), 'all_triples': triples}
            with mock.patch('our_method.sparf_pipeline._scan_prompts_cached', return_value=([], {'shared_vision_used': True, 'shared_vision_cache_hits': 0, 'shared_vision_fallbacks': 0})):
                rec = run_single_query_sparf3d(
                    idx=5, scene='scene0001_00', desc='a chair', proc=None, model=None, client=None,
                    sc_data=sc_data, out_img_dir=td, parse_fn=lambda *a: None,
                    parsed_override=clean, oracle_only=True, enable_pillar4=False,
                )
            self.assertEqual(rec['explicit_anchors'], [])
            self.assertEqual(rec['anchors'], ['table', 'door'])
            self.assertEqual(rec['alt_target_class'], 'seat')

    def test_05_cached_parse_validation_rejects_dup_scene_or_sha_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            anno_p = os.path.join(td, 'anno.json')
            desc = 'a blue lamp'
            json.dump([{'idx': 1, 'scene_id': 'scene0001_00', 'description': desc}], open(anno_p, 'w'))
            cp_bad_scene = os.path.join(td, 'cp_bad.jsonl')
            with open(cp_bad_scene, 'w', encoding='utf-8') as f:
                f.write(json.dumps({
                    'idx': 1, 'scene_id': 'scene9999_00', 'target_cls': 'lamp', 'anchors': [], 'explicit_anchors': [],
                    'description_sha256': hashlib.sha256(desc.encode('utf-8')).hexdigest(),
                }) + '\n')
            argv = ['e2e_harness_eval.py', '--arch', 'sparf3d', '--oracle_only', '--anno', anno_p, '--cached_parse', cp_bad_scene, '--out', os.path.join(td, 'o.jsonl')]
            with mock.patch.object(sys, 'argv', argv):
                with self.assertRaises(ValueError):
                    harness.main()

    def test_06_threshold_aware_sam3_cache_order_invariant(self):
        with tempfile.TemporaryDirectory() as td:
            triples = _make_synthetic_rgbd_frames(td, n_frames=1)
            m_hi = np.zeros((120, 160), dtype=bool); m_hi[10:40, 10:40] = True
            m_lo = np.zeros((120, 160), dtype=bool); m_lo[60:90, 60:90] = True

            def _fake_seg(proc, model, img, prompts, weights, thr, f_idx):
                out = {}
                for p in prompts:
                    insts = []
                    if 0.65 >= thr:
                        insts.append({'mask': m_hi, 'score': 0.65, 'weight': 1.0, 'eff_score': 0.65, 'prompt': p, 'inst_uid': f'f{f_idx}_{p}_0'})
                    if 0.28 >= thr:
                        insts.append({'mask': m_lo, 'score': 0.28, 'weight': 1.0, 'eff_score': 0.28, 'prompt': p, 'inst_uid': f'f{f_idx}_{p}_1'})
                    out[p] = insts
                return {'instances_by_prompt': out, 'shared_vision_used': True}

            # Order A: anchor (0.35) FIRST, then target (0.22)
            sc_a = {}
            with mock.patch('our_method.sparf_pipeline.segment_multi_prompt_shared_vision', side_effect=_fake_seg):
                obs_a_anc, _ = _scan_prompts_cached(None, None, [0], triples, ['chair'], {'chair': 1.0}, sc_a, soft_thresh=0.35)
                obs_a_tgt, meta_a = _scan_prompts_cached(None, None, [0], triples, ['chair'], {'chair': 1.0}, sc_a, soft_thresh=0.22)
            # Order B: target (0.22) FIRST, then anchor (0.35)
            sc_b = {}
            with mock.patch('our_method.sparf_pipeline.segment_multi_prompt_shared_vision', side_effect=_fake_seg):
                obs_b_tgt, _ = _scan_prompts_cached(None, None, [0], triples, ['chair'], {'chair': 1.0}, sc_b, soft_thresh=0.22)
                obs_b_anc, meta_b = _scan_prompts_cached(None, None, [0], triples, ['chair'], {'chair': 1.0}, sc_b, soft_thresh=0.35)

            self.assertEqual(len(obs_a_anc[0]['instances']), 1)
            self.assertEqual(len(obs_b_anc[0]['instances']), 1)
            self.assertEqual(len(obs_a_tgt[0]['instances']), 2)
            self.assertEqual(len(obs_b_tgt[0]['instances']), 2)
            self.assertEqual(meta_a['shared_vision_cache_hits'], 1)
            self.assertEqual(meta_b['shared_vision_cache_hits'], 1)

    def test_07_frustum_all_frames_filters_nonfinite_poses(self):
        bad_T = np.eye(4); bad_T[0, 3] = np.nan
        triples = [('a.jpg', '', np.eye(4)), ('b.jpg', '', bad_T)]
        ids, meta = select_submodular_frustum_frames(triples, _make_info(), np.eye(4), k_frames=5)
        self.assertEqual(ids, [0])
        self.assertEqual(meta['method'], 'all_frames')

    def test_08_and_09_pass2_destructive_flip_and_runner_up_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            triples = _make_synthetic_rgbd_frames(td, n_frames=2)
            info = _make_info()
            axis = np.eye(4, dtype=np.float64)
            pts1 = _make_box_pts(-0.35, 0.0, 2.0)
            pts2 = _make_box_pts(0.35, 0.0, 2.0)
            loci = [
                {'bbox': [-0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'pts_aligned': pts1, 'n_frames': 3, 'mean_score': 0.85,
                 'extents': {'atomic': [-0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'complete': [-0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'selected': 'atomic'}},
                {'bbox': [0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'pts_aligned': pts2, 'n_frames': 3, 'mean_score': 0.82,
                 'extents': {'atomic': [0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'complete': [0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'selected': 'atomic'}},
            ]
            pts_sc = np.vstack([pts1, pts2, np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)])
            cols_sc = np.full((len(pts_sc), 3), 150, dtype=np.uint8)
            cues = extract_spatial_cues('the cart on the left', 'cart', explicit_anchors=[])
            rf = build_reference_frame(pts_sc, [], [], cues, clusters_pts=[pts1, pts2], explicit_anchors=[], T_best=triples[0][2], axis=axis)
            fg = score_candidates_factor_graph(loci, [pts1, pts2], [], [], pts_sc, cues, rf, explicit_anchors=[], top_m=5)

            # Mock client: Pass-1 picks #1 (correct, null runner_up -> fg_fallback), Pass-2 destructively flips to #2!
            fake_cli = mock.MagicMock()
            fake_cli.response.side_effect = [
                json.dumps({'visual_check': 'c1 ok', 'spatial_check': 'left', 'pick': 1, 'runner_up': None, 'confidence': 'medium', 'attr_verdict': 'match', 'rel_verdict': 'match'}),
                json.dumps({'visual_check': 'c2 looks closer', 'spatial_check': 'uncertain', 'pick': 2, 'attr_verdict': 'uncertain', 'rel_verdict': 'mismatch'}),
            ]
            adj = adjudicate_sparf_from_state(
                42, 'the cart on the left', 'cart', pts_sc, cols_sc, loci, fg, cues, rf, [], [], triples, info, axis, td, fake_cli,
            )
            self.assertEqual(adj['pass1_pick'], 1)
            self.assertEqual(adj['pass2_pick'], 2)
            self.assertEqual(adj['p1_record']['runner_up'], 2)
            self.assertEqual(adj['p1_record']['runner_up_source'], 'fg_fallback')
            self.assertTrue(adj['p2_record']['flipped'])
            # Top-level verdicts MUST come from applied P2 (NOT stale P1 match/match!)
            self.assertEqual(adj['attr_verdict'], 'uncertain')
            self.assertEqual(adj['rel_verdict'], 'mismatch')
            self.assertEqual(adj['p1_record']['attr_verdict'], 'match')
            flip_cls = harness._classify_p2_flip(1.0, 0.0, True)
            self.assertEqual(flip_cls, 'harmful')

    def test_10_strict_parser_rejects_booleans_and_invalid_json_pick(self):
        p_bool = parse_canonical_response('{"pick": true, "runner_up": false, "attr_verdict": "match"}', [1, 2])
        self.assertFalse(p_bool['valid'])
        self.assertIsNone(p_bool['pick'])
        # Valid JSON with out-of-range pick must NOT fall through to #1 in prose!
        p_bad = parse_canonical_response('{"visual_check": "Candidate #1 looks ok", "pick": 99}', [1, 2])
        self.assertFalse(p_bad['valid'])
        self.assertIsNone(p_bad['pick'])

    def test_11_pairwise_strip_rejects_blank_panel(self):
        with tempfile.TemporaryDirectory() as td:
            triples = _make_synthetic_rgbd_frames(td, n_frames=1)
            info = _make_info()
            axis = np.eye(4, dtype=np.float64)
            fin_vis = {'orig_id': 1, 'bbox': [0.0, 0.0, 2.0, 0.3, 0.3, 0.25], 'n_frames': 2}
            pts_vis = _make_box_pts(0.0, 0.0, 2.0)
            # Second finalist is BEHIND the camera (z = -2.0) -> blank panel!
            fin_off = {'orig_id': 2, 'bbox': [0.0, 0.0, -2.0, 0.3, 0.3, 0.25], 'n_frames': 1}
            pts_off = _make_box_pts(0.0, 0.0, -2.0)
            rendered = []
            res = render_pairwise_verification_strip(
                fin_vis, pts_vis, fin_off, pts_off, triples, info, axis,
                os.path.join(td, 'pair.jpg'), rendered_ids=rendered,
            )
            self.assertIsNone(res)
            self.assertEqual(rendered, [1])

    def test_12_sparf_pool_v2_lossless_cpu_roundtrip_and_rescue_branch(self):
        with tempfile.TemporaryDirectory() as td:
            src_dir = os.path.join(td, 'src_frames')
            os.makedirs(src_dir)
            triples = _make_synthetic_rgbd_frames(src_dir, n_frames=3)
            pool_dir = os.path.join(td, 'pool_v2')
            info = _make_info()
            axis = np.eye(4, dtype=np.float64)
            pts1 = _make_box_pts(-0.35, 0.0, 2.0)
            pts2 = _make_box_pts(0.35, 0.0, 2.0)
            pts_sc = np.vstack([pts1, pts2, np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)])
            cols_sc = np.full((len(pts_sc), 3), 160, dtype=np.uint8)
            loci = [
                {'bbox': [-0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'pts_aligned': pts1, 'n_frames': 3, 'mean_score': 0.85, 'seg_prompt': 'chair',
                 'extents': {'atomic': [-0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'complete': [-0.35, 0.0, 2.0, 0.34, 0.34, 0.28], 'selected': 'atomic'}},
                {'bbox': [0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'pts_aligned': pts2, 'n_frames': 2, 'mean_score': 0.75, 'seg_prompt': 'chair',
                 'extents': {'atomic': [0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'complete': [0.35, 0.0, 2.0, 0.30, 0.30, 0.25], 'selected': 'atomic'}},
            ]
            cues = extract_spatial_cues('the chair on the left', 'chair', explicit_anchors=[])
            rf = build_reference_frame(pts_sc, [], [], cues, clusters_pts=[pts1, pts2], explicit_anchors=[], T_best=triples[0][2], axis=axis)
            fg = score_candidates_factor_graph(loci, [pts1, pts2], [], [], pts_sc, cues, rf, explicit_anchors=[], top_m=5)
            rescue_b = {'active_frame_indices': [0, 1, 2], 'loci': [loci[1]], 'ref_frame': rf, 'fg': fg, 'trigger_reason': 'post_vlm_falsification'}

            write_sparf_pool_v2_manifest(pool_dir, run_id='test1234', planned_ids=[7], cfg={'arch': 'sparf3d'}, rescue_policy='live_falsification')
            write_sparf_pool_v2_query(
                pool_dir, idx=7, scene='scene0001_00', desc='the chair on the left',
                sanitized_parse={'target_cls': 'chair', 'alt_target_class': '', 'anchors': ['table'], 'explicit_anchors': []},
                lex={'c_spec': 'chair', 'c_head': '', 'synonyms': [], 'primary_prompts': ['chair'], 'prompt_weights': {'chair': 1.0}},
                cues=cues, base_frame_indices=[0, 1], zoom_frame_indices=[], active_frame_indices=[0, 1],
                all_triples=triples, loci=loci, anchors_meta=[], anchors_pts=[],
                pts_scene=pts_sc, cols_scene=cols_sc, info=info, axis=axis, ref_frame=rf, fg=fg,
                zoom_triggered=False, zoom_reason='', synonym_fallback_used=False,
                rescue_policy='live_falsification', rescue_branch=rescue_b, run_id='test1234',
            )

            # Delete original source frames directory to PROVE zero external ScanNet dependency!
            for fn in os.listdir(src_dir):
                os.remove(os.path.join(src_dir, fn))
            os.rmdir(src_dir)

            loaded = load_sparf_pool_v2_query(pool_dir, 7, verify_sha256=True, use_rescue_branch=False)
            self.assertEqual(len(loaded['pts_scene']), len(pts_sc))
            self.assertEqual(loaded['sanitized_parse']['explicit_anchors'], [])
            self.assertEqual(len(loaded['active_triples']), 2)
            # Replay render check purely from pool_dir!
            rec = replay_single_query(
                pool_dir, 7, mode='replay_render_check', out_img_dir=os.path.join(td, 're_imgs'),
                gt_bbox=[-0.35, 0.0, 2.0, 0.30, 0.30, 0.25],
            )
            self.assertEqual(rec['finalists'], fg['finalist_ids'])
            self.assertTrue(os.path.isfile(rec['bev_path']))
            self.assertTrue(os.path.isfile(rec['rgb_strip_path']))
            self.assertEqual(rec['rgb_rendered_ids'], [1, 2])
            self.assertGreaterEqual(rec['top5_oracle_iou'], 0.99)
            # Rescue branch round trip
            loaded_r = load_sparf_pool_v2_query(pool_dir, 7, verify_sha256=True, use_rescue_branch=True)
            self.assertTrue(loaded_r['used_rescue_branch'])
            self.assertEqual(len(loaded_r['loci']), 1)
            self.assertEqual(len(loaded_r['active_triples']), 3)

    def test_13_client_retry_persists_stripped_params_and_logs_finish_reason(self):
        with tempfile.TemporaryDirectory() as td:
            ulog = os.path.join(td, 'usage.jsonl')
            seen_bodies = []

            class _RespCtx:
                def __init__(self, payload):
                    self._b = json.dumps(payload).encode('utf-8')
                def read(self):
                    return self._b
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False

            def _fake_urlopen(req, timeout=600):
                body = json.loads(req.data.decode('utf-8'))
                seen_bodies.append(body)
                if len(seen_bodies) == 1:
                    import urllib.error
                    raise urllib.error.HTTPError(req.full_url, 400, 'Bad Request', {}, io.BytesIO(b'unsupported thinking_budget'))
                if len(seen_bodies) == 2:
                    import urllib.error
                    raise urllib.error.HTTPError(req.full_url, 400, 'Bad Request', {}, io.BytesIO(b'invalid video payload'))
                return _RespCtx({
                    'choices': [{'message': {'content': '{"pick": 1}'}, 'finish_reason': 'length'}],
                    'usage': {'prompt_tokens': 100, 'completion_tokens': 50},
                })

            env = {'DASHSCOPE_API_KEY': 'test_key', 'TAB_THINKING': '1', 'TAB_THINKING_BUDGET': '512', 'TAB_USAGE_LOG': ulog}
            with mock.patch.dict(os.environ, env, clear=False), mock.patch('urllib.request.urlopen', side_effect=_fake_urlopen):
                cli = Client('api:qwen3.5-35b-a3b')
                out = cli.response([{'role': 'user', 'content': [{'type': 'video', 'video': ['https://example.invalid/1.jpg']}, {'type': 'text', 'text': 'hi'}]}])
            self.assertEqual(out, '{"pick": 1}')
            self.assertIn('thinking_budget', seen_bodies[0])
            self.assertNotIn('thinking_budget', seen_bodies[1])
            # Crucially, after video fallback rebuilds body, thinking_budget MUST stay stripped!
            self.assertNotIn('thinking_budget', seen_bodies[2])
            u_rec = json.loads(open(ulog, encoding='utf-8').readline())
            self.assertEqual(u_rec['finish_reason'], 'length')
            self.assertTrue(u_rec['truncated'])
            self.assertIn('thinking_budget', u_rec['stripped_params'])

    def test_14_split_v_attach_preserves_type_and_writes_mesh_type(self):
        rows = [{'idx': 0, 'scene_id': 'scene0001_00', 'object_id': '0', 'object_name': 'chair', 'description': 'a chair', 'type': 'unique'}]
        def _fake_loader(sc):
            return (['chair', 'chair'], [[0, 0, 0, 1, 1, 1], [2, 0, 0, 1, 1, 1]])
        attached = attach_gt_bboxes_object_disjoint(rows, '', dev_anno=[], holdout_anno=[], loader_fn=_fake_loader)
        self.assertEqual(attached[0]['type'], 'unique')
        self.assertEqual(attached[0]['mesh_type'], 'multiple')

    def test_15_shell_scripts_pure_lf_and_updated_labels(self):
        for name in (
            'run_sparf3d_full250_dev.sh',
            'run_sparf3d_locked_val_300.sh',
            'run_sparf_pool_v2_pilot16.sh',
            'run_sparf_pool_v2_dev250.sh',
        ):
            p = REPO_ROOT / 'tab_cloud' / name
            raw = p.read_bytes()
            self.assertEqual(raw.count(b'\r\n'), 0, f'{name} contains CRLF')
            txt = raw.decode('utf-8')
            self.assertNotIn('arch=sparf3d_m3', txt, f'{name} has stale arch=sparf3d_m3 label')
            self.assertIn('trap cleanup_shutdown EXIT', txt)


if __name__ == '__main__':
    unittest.main()
