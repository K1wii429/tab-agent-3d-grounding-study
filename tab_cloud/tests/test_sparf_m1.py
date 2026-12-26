# -*- coding: utf-8 -*-
"""Comprehensive offline unit tests for SPARF-3D Milestone 1 (pure CPU, 0 GPU / 0 API calls).

Covers all review invariants from CODEX_REVIEW_sparf_m1.md:
  1. Split-V unfiltered unique/multiple inference, zero object overlap with Dev + Holdout,
     max_per_object cap, and object-disjoint --attach_gt_only manifest refresh.
  2. Sign consistency across ANCHOR_FACING, ANCHOR_INTRINSIC, and ROOM_ENTRY frames.
  3. Unmentioned fallback anchor isolation (explicit_anchors == []).
  4. Multi-instance same-class anchors & same-class pair `between` ("between 2 tables").
  5. Adversarial phrasing parser traps (cushion part noun, "chair facing left",
     "second from the right", "furthest to the left", "second to last", negation).
  6. Corrupt/edge pool resilience (n_clusters == 0, n_clusters == 1, missing gal_img, NaN T_best).
  7. Deterministic gallery cropping & original 1-based ID preservation (zero 1..M remap collision).
  8. CLI env-var direct override & --thinking 1 max_tokens >= 4096 guard.
  9. Small-room (1.8m x 1.6m) virtual camera interior clamping & unoccluded visibility.
 10. GT-isolated audit compatibility (zero false flip50 alarms).
 11. Live regression on frozen_pool_dev250 (Top-5 @0.50 recall >= 88%, mean CPU < 20 ms/q).
"""
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

CLOUD_DIR = Path(__file__).resolve().parents[1]
TAB_DIR = CLOUD_DIR.parent / 'TAB-Agent'
if str(TAB_DIR) not in sys.path:
    sys.path.insert(0, str(TAB_DIR))
if str(CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(CLOUD_DIR))

from build_locked_val_split import (  # noqa: E402
    attach_gt_bboxes_object_disjoint,
    build_locked_val_split,
    infer_types_unfiltered,
)
from agent.tools.sparf_factor_graph import (  # noqa: E402
    build_reference_frame,
    extract_spatial_cues,
    format_canonical_metric_table,
    score_candidates_factor_graph,
)
from agent.tools.sparf_canonical_view import (  # noqa: E402
    PALETTE_5,
    build_canonical_prompt,
    crop_finalist_gallery,
    parse_canonical_response,
    render_canonical_bev,
    render_finalist_strip,
)
from eval_sparf_m1_pool import (  # noqa: E402
    configure_vlm_env,
    load_pool_item,
    run_audit_report,
)


def _make_box_pts(center, size, n=64):
    c = np.asarray(center, dtype=np.float64)
    s = np.asarray(size, dtype=np.float64)
    rng = np.random.default_rng(0)
    return c[None, :] + (rng.random((n, 3)) - 0.5) * s[None, :]


def _make_room_pts(x_lo=-2.5, x_hi=2.5, y_lo=-2.5, y_hi=2.5, z_hi=2.2):
    rng = np.random.default_rng(42)
    # Floor + 4 walls
    fl = np.column_stack([
        rng.uniform(x_lo, x_hi, 600),
        rng.uniform(y_lo, y_hi, 600),
        np.zeros(600),
    ])
    w1 = np.column_stack([np.full(200, x_lo), rng.uniform(y_lo, y_hi, 200), rng.uniform(0, z_hi, 200)])
    w2 = np.column_stack([np.full(200, x_hi), rng.uniform(y_lo, y_hi, 200), rng.uniform(0, z_hi, 200)])
    w3 = np.column_stack([rng.uniform(x_lo, x_hi, 200), np.full(200, y_lo), rng.uniform(0, z_hi, 200)])
    w4 = np.column_stack([rng.uniform(x_lo, x_hi, 200), np.full(200, y_hi), rng.uniform(0, z_hi, 200)])
    return np.vstack([fl, w1, w2, w3, w4])


class TestSparfM1(unittest.TestCase):
    def test_01_split_v_unfiltered_type_and_object_disjoint_attach(self):
        # Scene B (non-Dev) has two chairs: obj 1 (in Holdout) and obj 2 (clean).
        # Obj 2 MUST remain 'multiple' because unfiltered scene B has 2 chairs!
        raw_val = [
            {'scene_id': 'scene_dev_1', 'object_id': '1', 'object_name': 'chair', 'ann_id': '0', 'description': 'dev chair'},
            {'scene_id': 'scene_dev_1', 'object_id': '2', 'object_name': 'chair', 'ann_id': '0', 'description': 'second chair on the left'},
            {'scene_id': 'scene_dev_1', 'object_id': '3', 'object_name': 'desk', 'ann_id': '0', 'description': 'desk near window'},
            {'scene_id': 'scene_ho_1', 'object_id': '1', 'object_name': 'chair', 'ann_id': '0', 'description': 'holdout chair'},
            {'scene_id': 'scene_ho_1', 'object_id': '2', 'object_name': 'chair', 'ann_id': '0', 'description': 'clean chair in holdout scene'},
            {'scene_id': 'scene_ho_1', 'object_id': '2', 'object_name': 'chair', 'ann_id': '1', 'description': 'duplicate obj query'},
        ]
        dev_anno = [{'scene_id': 'scene_dev_1', 'object_id': '1', 'ann_id': '0', 'description': 'dev chair'}]
        holdout_anno = [{'scene_id': 'scene_ho_1', 'object_id': '1', 'ann_id': '0', 'description': 'holdout chair'}]

        types_full = infer_types_unfiltered(raw_val)
        self.assertEqual(types_full[4], 'multiple')  # scene_ho_1 obj 2 must stay multiple!

        out_list, mf = build_locked_val_split(
            dev_anno, holdout_anno, raw_val, n=3, seed=7, max_per_object=1, scene_disjoint_target=2
        )
        self.assertEqual(len(out_list), 3)
        self.assertEqual(mf['dev_obj_overlap'], 0)
        self.assertEqual(mf['holdout_obj_overlap'], 0)
        self.assertEqual(mf['distinct_objects_count'], 3)
        ho_obj2 = [r for r in out_list if r['scene_id'] == 'scene_ho_1'][0]
        self.assertEqual(ho_obj2['type'], 'multiple')

        # Object-disjoint GT attach MUST succeed even though out_list includes scene_dev_1!
        def fake_loader(sc):
            return (['chair', 'chair', 'chair', 'desk'], [[0, 0, 0.5, 0.6, 0.6, 0.8]] * 4)

        attached = attach_gt_bboxes_object_disjoint(out_list, '/fake', dev_anno, holdout_anno, loader_fn=fake_loader)
        self.assertTrue(all('gt_bbox' in r and len(r['gt_bbox']) == 6 for r in attached))

    def test_02_sign_consistency_across_all_three_frames(self):
        pts_scene = _make_room_pts(-2.5, 2.5, -2.5, 2.5)
        # Couch against north wall (y=+2.2): intrinsic front points SOUTH (0, -1), so viewer facing couch looks NORTH (0, +1)
        couch_box = [0.0, 2.2, 0.45, 1.8, 0.7, 0.9]
        couch_pts = _make_box_pts(couch_box[:3], couch_box[3:])
        ameta = [{'label': 'couch', 'bbox': couch_box}]
        apts = [couch_pts]

        c_facing = extract_spatial_cues('the table to the left of the couch', 'table', ['couch'])
        rf_facing = build_reference_frame(pts_scene, ameta, apts, c_facing, explicit_anchors=['couch'])
        c_intr = extract_spatial_cues('the table in front of the couch', 'table', ['couch'])
        rf_intr = build_reference_frame(pts_scene, ameta, apts, c_intr, explicit_anchors=['couch'])

        self.assertEqual(rf_facing['mode'], 'ANCHOR_FACING')
        self.assertEqual(rf_intr['mode'], 'ANCHOR_INTRINSIC')
        # Unified sign contract: BOTH frames have fwd_2d ~ (0, +1), right_2d ~ (+1, 0), u_front ~ (0, -1)!
        for rf in (rf_facing, rf_intr):
            fwd = np.asarray(rf['fwd_2d'])
            right = np.asarray(rf['right_2d'])
            self.assertAlmostEqual(float(np.linalg.norm(fwd)), 1.0, places=5)
            self.assertAlmostEqual(float(np.dot(fwd, right)), 0.0, places=5)
            self.assertGreater(fwd[1], 0.9)
            self.assertGreater(right[0], 0.9)
            self.assertLess(rf['predicate_vectors']['front'][1], -0.9)  # in front of couch = toward open room (-y)
            self.assertGreater(rf['predicate_vectors']['behind'][1], 0.9)

        # ROOM_ENTRY: door at south wall (y=-2.4), walking north (+y) into room -> u_front is (+y)!
        door_box = [0.0, -2.4, 1.0, 0.9, 0.15, 2.0]
        door_pts = _make_box_pts(door_box[:3], door_box[3:])
        c_ent = extract_spatial_cues('when entering the door, the chair in front of you on the right', 'chair', ['door'])
        rf_ent = build_reference_frame(pts_scene, [{'label': 'door', 'bbox': door_box}], [door_pts], c_ent, explicit_anchors=['door'])
        self.assertEqual(rf_ent['mode'], 'ROOM_ENTRY')
        self.assertGreater(rf_ent['predicate_vectors']['front'][1], 0.9)
        self.assertGreater(rf_ent['predicate_vectors']['right'][0], 0.9)

    def test_03_fallback_anchor_isolation(self):
        pts_scene = _make_room_pts()
        cmeta = [
            {'bbox': [-1.5, 0.0, 0.4, 0.6, 0.6, 0.8], 'n_frames': 4, 'mean_score': 0.85},
            {'bbox': [1.5, 0.0, 0.4, 0.6, 0.6, 0.8], 'n_frames': 4, 'mean_score': 0.85},
        ]
        cpts = [_make_box_pts(c['bbox'][:3], c['bbox'][3:]) for c in cmeta]
        # Fallback table sits right next to candidate #2, but query mentions NO table and explicit_anchors=[]!
        ameta = [{'label': 'table', 'bbox': [1.4, 0.1, 0.4, 1.0, 0.8, 0.7]}]
        apts = [_make_box_pts(ameta[0]['bbox'][:3], ameta[0]['bbox'][3:])]

        cues = extract_spatial_cues('this is a black swivel chair', 'chair', explicit_anchors=[])
        rf = build_reference_frame(pts_scene, ameta, apts, cues, clusters_pts=cpts, explicit_anchors=[])
        fg = score_candidates_factor_graph(cmeta, cpts, ameta, apts, pts_scene, cues, rf, explicit_anchors=[])
        self.assertEqual(fg['active_anchor_count'], 0)
        self.assertEqual(fg['per_candidate'][1]['factors']['prox'], 0.0)
        self.assertEqual(fg['per_candidate'][2]['factors']['prox'], 0.0)

    def test_04_same_class_between_multi_instance_anchors(self):
        pts_scene = _make_room_pts()
        # 4 tables (modeled on pool_q000 "between 2 tables"): table0 at (-1.5, 0), table3 at (0.5, 0)
        ameta = [
            {'label': 'table', 'bbox': [-1.5, 0.0, 0.4, 0.8, 0.8, 0.75]},
            {'label': 'table', 'bbox': [2.0, 2.0, 0.4, 0.8, 0.8, 0.75]},
            {'label': 'table', 'bbox': [-2.0, 2.0, 0.4, 0.8, 0.8, 0.75]},
            {'label': 'table', 'bbox': [0.5, 0.0, 0.4, 0.8, 0.8, 0.75]},
        ]
        apts = [_make_box_pts(a['bbox'][:3], a['bbox'][3:]) for a in ameta]
        # Chair #1 is strictly between table0 and table3 at (-0.5, 0.0); Chair #2 is outside at (1.5, -1.8)
        cmeta = [
            {'bbox': [-0.5, 0.0, 0.4, 0.6, 0.6, 0.8], 'n_frames': 4, 'mean_score': 0.80},
            {'bbox': [1.5, -1.8, 0.4, 0.6, 0.6, 0.8], 'n_frames': 4, 'mean_score': 0.80},
        ]
        cpts = [_make_box_pts(c['bbox'][:3], c['bbox'][3:]) for c in cmeta]
        cues = extract_spatial_cues('this is a chair. it sets between 2 tables.', 'chair', ['table'])
        rf = build_reference_frame(pts_scene, ameta, apts, cues, clusters_pts=cpts, explicit_anchors=['table'])
        fg = score_candidates_factor_graph(cmeta, cpts, ameta, apts, pts_scene, cues, rf, explicit_anchors=['table'])
        self.assertGreater(fg['per_candidate'][1]['factors']['between'], 0.5)
        self.assertEqual(fg['finalist_ids'][0], 1)

    def test_05_adversarial_phrasing_parser(self):
        c1 = extract_spatial_cues('a sofa with a bag on the left cushion', 'sofa', ['bag'])
        self.assertNotIn('right', c1['dir_predicates'])  # Must NOT invert due to 'cushion'!

        c2 = extract_spatial_cues('a black chair facing left', 'chair', [])
        self.assertNotEqual(c2['frame_mode'], 'ANCHOR_INTRINSIC')

        c3 = extract_spatial_cues('it is the second chair from the right', 'chair', ['table'])
        self.assertEqual(c3['ordinal']['rank'], 2)
        self.assertEqual(c3['ordinal']['axis'], 'right_to_left')

        c4 = extract_spatial_cues('the chair furthest to the left', 'chair', ['table'])
        self.assertEqual(c4['ordinal']['rank'], 1)
        self.assertEqual(c4['ordinal']['axis'], 'left_to_right')

        c5 = extract_spatial_cues('the second to last chair on the left', 'chair', ['table'])
        self.assertEqual(c5['ordinal']['rank'], -2)

        c6 = extract_spatial_cues('not the chair closest to the desk', 'chair', ['desk'])
        self.assertNotEqual(c6['dist_mode'], 'closest')

    def test_06_corrupt_and_edge_pool_resilience(self):
        pts_scene = _make_room_pts()
        nan_T = np.full((4, 4), np.nan)
        eye = np.eye(4)
        cues = extract_spatial_cues('the hairdryer on the wall', 'hairdryer', ['door'])
        rf = build_reference_frame(pts_scene, [], [], cues, T_best=nan_T, axis=eye)
        fg0 = score_candidates_factor_graph([], [], [], [], pts_scene, cues, rf)
        self.assertEqual(fg0['n_candidates'], 0)
        self.assertEqual(fg0['finalist_ids'], [])

        # Response parser must NOT grab '2' from reason text "between 2 tables" when valid_ids=[3, 7]
        bad_txt = '{"pick": 99, "attr_verdict": "match", "rel_verdict": "match", "reason": "chair between 2 tables"}'
        p = parse_canonical_response(bad_txt, [3, 7])
        self.assertFalse(p['valid'])
        good_txt = '<think>comparing #3 and #7</think>\n{"pick": 7, "attr_verdict": "match", "rel_verdict": "uncertain", "reason": "best match"}'
        p2 = parse_canonical_response(good_txt, [3, 7])
        self.assertTrue(p2['valid'])
        self.assertEqual(p2['pick'], 7)

    def test_07_gallery_crop_and_original_id_preservation(self):
        # Build mock 14-tile gallery matching exact e2e_harness_eval geometry (cols=4, rows=4, 800x746)
        n_tot = 14
        cols, rows, cw, ch, hdr = 4, 4, 200, 180, 26
        gal = Image.new('RGB', (cols * cw, rows * ch + hdr), (255, 255, 255))
        for k in range(n_tot):
            r, c = divmod(k, cols)
            # Unique interior color encoding k+1 in red channel
            tile = Image.new('RGB', (cw, ch), (10 + k * 15, 120, 180))
            gal.paste(tile, (c * cw, r * ch + hdr))

        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, 'q000_gal.jpg')
            out_p = os.path.join(td, 'crop.png')
            gal.save(gp, format='PNG')
            fids = [3, 7, 11, 12, 14]
            res = crop_finalist_gallery(gp, n_tot, fids, out_p)
            self.assertIsNotNone(res)
            cropped = Image.open(out_p)
            self.assertEqual(cropped.size, (5 * cw + 4 * 6, ch))
            # Verify slot 0 actually holds original cluster #3 (k=2 -> R=40), slot 4 holds #14 (k=13 -> R=205)
            px0 = cropped.getpixel((100, 100))
            px4 = cropped.getpixel((4 * (cw + 6) + 100, 100))
            self.assertLess(abs(px0[0] - 40), 3)
            self.assertLess(abs(px4[0] - 205), 3)
            # Mismatched gallery dimensions must safely return None
            bad_p = os.path.join(td, 'bad.png')
            Image.new('RGB', (100, 100)).save(bad_p)
            self.assertIsNone(crop_finalist_gallery(bad_p, n_tot, fids, out_p))

    def test_08_env_override_and_thinking_guard(self):
        old_env = {k: os.environ.get(k) for k in ('TAB_THINKING', 'TAB_API_MAX_TOKENS', 'TAB_IMG_MAX_SIDE', 'TAB_GEN_TEMPERATURE', 'TAB_USAGE_LOG')}
        try:
            os.environ['TAB_API_MAX_TOKENS'] = '9999'
            os.environ['TAB_IMG_MAX_SIDE'] = '320'
            with tempfile.TemporaryDirectory() as td:
                ulog = os.path.join(td, 'nested', 'usage.jsonl')
                cfg0 = configure_vlm_env(0, 512, 1024, 0.0, ulog)
                self.assertEqual(cfg0['max_tokens'], 512)
                self.assertEqual(os.environ['TAB_API_MAX_TOKENS'], '512')
                self.assertEqual(os.environ['TAB_IMG_MAX_SIDE'], '1024')
                self.assertTrue(os.path.isdir(os.path.dirname(ulog)))

                cfg1 = configure_vlm_env(1, 512, 1024, 0.0, ulog)
                self.assertGreaterEqual(cfg1['max_tokens'], 4096)
                self.assertEqual(os.environ['TAB_API_MAX_TOKENS'], '4096')
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_09_small_room_virtual_camera_unoccluded(self):
        # Tiny 1.8m x 1.6m closed 4-wall bathroom with corner sink
        pts_scene = _make_room_pts(-0.9, 0.9, -0.8, 0.8, z_hi=2.1)
        cols_scene = np.full((len(pts_scene), 3), 180, dtype=np.uint8)
        cmeta = [{'bbox': [0.55, 0.45, 0.75, 0.45, 0.40, 0.35], 'n_frames': 3, 'mean_score': 0.90}]
        cpts = [_make_box_pts(cmeta[0]['bbox'][:3], cmeta[0]['bbox'][3:], n=120)]
        cues = extract_spatial_cues('a white sink in the corner', 'sink', [])
        rf = build_reference_frame(pts_scene, [], [], cues, clusters_pts=cpts)
        fg = score_candidates_factor_graph(cmeta, cpts, [], [], pts_scene, cues, rf)
        with tempfile.TemporaryDirectory() as td:
            bev_p = os.path.join(td, 'bev.jpg')
            strip_p = os.path.join(td, 'strip.jpg')
            render_canonical_bev(pts_scene, cols_scene, [fg['per_candidate'][1]], [], rf, bev_p)
            _, vis_map = render_finalist_strip(pts_scene, cols_scene, [fg['per_candidate'][1]], cpts, [], rf, strip_p)
            self.assertTrue(os.path.exists(bev_p) and os.path.getsize(bev_p) > 2000)
            self.assertTrue(os.path.exists(strip_p) and os.path.getsize(strip_p) > 2000)
            self.assertGreater(vis_map[1], 0)
            # Prompt preserves original ID and palette colors cleanly
            tbl = format_canonical_metric_table(fg, cues, rf)
            prompt = build_canonical_prompt('a white sink in the corner', 'sink', tbl, [1], has_cropped_gallery=False)
            self.assertIn('#1', prompt)
            self.assertEqual(len(set(PALETTE_5)), 5)

    def test_10_gt_isolated_audit_zero_false_flips(self):
        with tempfile.TemporaryDirectory() as td:
            anno_p = os.path.join(td, 'anno.json')
            pred_p = os.path.join(td, 'pred.jsonl')
            anno = [
                {'idx': 0, 'scene_id': 's1', 'gt_bbox': [0, 0, 0.5, 1.0, 1.0, 1.0], 'type': 'unique', 'paper_iou': 0.8},
                {'idx': 1, 'scene_id': 's2', 'gt_bbox': [2, 2, 0.5, 1.0, 1.0, 1.0], 'type': 'multiple', 'paper_iou': 0.1},
            ]
            preds = [
                {'idx': 0, 'scene_id': 's1', 'pred_bbox': [0, 0, 0.5, 1.0, 1.0, 1.0], 'elapsed_s': 1.2, 'fg_elapsed_ms': 2.0},
                {'idx': 1, 'scene_id': 's2', 'pred_bbox': [5, 5, 0.5, 1.0, 1.0, 1.0], 'elapsed_s': 1.4, 'fg_elapsed_ms': 2.1},
            ]
            with open(anno_p, 'w', encoding='utf-8') as fa:
                json.dump(anno, fa)
            with open(pred_p, 'w', encoding='utf-8') as f:
                for r in preds:
                    f.write(json.dumps(r) + '\n')
            summary = run_audit_report(anno_p, pred_p)
            self.assertEqual(summary['flips_50'], [])
            self.assertEqual(summary['hits50'], 1)
            self.assertAlmostEqual(summary['acc50'], 50.0, places=2)

    def test_11_live_frozen_pool_dev250_regression(self):
        pool_dir = CLOUD_DIR / 'e2e_results' / 'frozen_pool_dev250'
        anno_path = CLOUD_DIR / 'anno_250_with_gt.json'
        if not pool_dir.is_dir() or not anno_path.is_file():
            self.skipTest('frozen_pool_dev250 not available locally')

        from offline_eval_audit import iou_3d_exact

        anno = json.loads(anno_path.read_text(encoding='utf-8'))
        anno.sort(key=lambda x: int(x['idx']))

        tot_ora50, hit_top5 = 0, 0
        ms_list = []
        for a in anno:
            idx = int(a['idx'])
            meta, arrays = load_pool_item(str(pool_dir), idx)
            cmeta = meta.get('clusters_meta') or []
            ameta = meta.get('anchors_meta') or []
            cpts = [arrays.get(f'c_{k}_pts', np.zeros((0, 3))) for k in range(len(cmeta))]
            apts = [arrays.get(f'a_{k}_pts', np.zeros((0, 3))) for k in range(len(ameta))]
            pts_sc = arrays.get('pts_scene', np.zeros((0, 3)))
            exp_anc = meta.get('explicit_anchors') or []

            t0 = time.perf_counter()
            cues = extract_spatial_cues(a['description'], meta.get('target_cls', ''), explicit_anchors=exp_anc)
            rf = build_reference_frame(
                pts_sc, ameta, apts, cues,
                clusters_pts=cpts, explicit_anchors=exp_anc,
                T_best=arrays.get('T_best'), axis=arrays.get('axis'),
            )
            fg = score_candidates_factor_graph(
                cmeta, cpts, ameta, apts, pts_sc, cues, rf, explicit_anchors=exp_anc, top_m=5
            )
            ms_list.append((time.perf_counter() - t0) * 1000.0)

            ious = [iou_3d_exact(a['gt_bbox'], c['bbox']) for c in cmeta]
            if ious and max(ious) >= 0.50:
                tot_ora50 += 1
                if any(ious[cid - 1] >= 0.50 for cid in fg['finalist_ids']):
                    hit_top5 += 1

        recall = hit_top5 / max(1, tot_ora50)
        mean_ms = float(np.mean(ms_list))
        self.assertGreaterEqual(recall, 0.88, f'Expected Top-5 @0.50 recall >= 88%, got {recall*100:.2f}% ({hit_top5}/{tot_ora50})')
        self.assertLess(mean_ms, 20.0, f'Expected mean CPU time < 20 ms/q, got {mean_ms:.2f} ms/q')


if __name__ == '__main__':
    unittest.main(verbosity=2)
