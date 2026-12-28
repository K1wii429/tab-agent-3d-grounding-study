# -*- coding: utf-8 -*-
"""100% CPU-Only Faithful Offline Replay & Single-Variable Ablation Evaluator for sparf_pool_v2.

Modes:
  - geometry_audit      : Zero GPU, zero API; verifies pool integrity, recomputes exact FG ranking,
                          and reports pool_oracle, top5_oracle, top7_oracle, multi_extent_oracle.
  - replay_render_check : Zero GPU, zero API; re-renders Pass-1 BEV / wide RGB / RGB grid purely
                          from pool_dir (zero external ScanNet paths!) and verifies non-blank outputs.
  - vlm_eval            : Zero GPU, live/mock VLM; executes exact online-equivalent Pass-1 + Pass-2
                          adjudication via shared adjudicate_sparf_from_state(...) with full P1/P2 audit.
"""
import argparse
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TAB_DIR = os.path.join(REPO_ROOT, 'TAB-Agent')
CLOUD_DIR = os.path.join(REPO_ROOT, 'tab_cloud')
for p in (TAB_DIR, CLOUD_DIR, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from our_method.sparf_factor_graph import build_reference_frame, score_candidates_factor_graph
from our_method.sparf_pipeline import adjudicate_sparf_from_state, render_sparf_pass1_bundle
from our_method.sparf_pool_v2 import load_sparf_pool_v2_query


def _iou_3d_f64(g: Optional[Sequence[float]], p: Optional[Sequence[float]]) -> float:
    if g is None or p is None:
        return 0.0
    ga = np.asarray(g, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    if ga.shape != (6,) or pa.shape != (6,) or not (np.isfinite(ga).all() and np.isfinite(pa).all()):
        return 0.0
    inter = np.maximum(
        0.0,
        np.minimum(ga[:3] + 0.5 * ga[3:], pa[:3] + 0.5 * pa[3:])
        - np.maximum(ga[:3] - 0.5 * ga[3:], pa[:3] - 0.5 * pa[3:]),
    )
    vi = float(inter.prod())
    if vi <= 0.0:
        return 0.0
    den = float(ga[3:].prod() + pa[3:].prod() - vi)
    return vi / den if den > 0.0 else 0.0


def _classify_p2_flip(p1_iou: float, p2_iou: Optional[float], flipped: bool) -> str:
    if not flipped or p2_iou is None:
        return 'none'
    p1_ok = p1_iou >= 0.50
    p2_ok = p2_iou >= 0.50
    if (not p1_ok) and p2_ok:
        return 'helpful'
    if p1_ok and (not p2_ok):
        return 'harmful'
    return 'neutral_both_pass' if p1_ok else 'neutral_both_fail'


def discover_pool_indices(pool_dir: str, only_idx: str = '') -> List[int]:
    q_files = sorted(glob.glob(os.path.join(pool_dir, 'queries', 'pool_q*.json')))
    ids = []
    for qf in q_files:
        base = os.path.basename(qf)
        num_s = base.replace('pool_q', '').replace('.json', '')
        if num_s.isdigit():
            ids.append(int(num_s))
    ids = sorted(set(ids))
    if only_idx:
        keep = {int(x) for x in only_idx.replace(' ', '').split(',') if x}
        ids = [i for i in ids if i in keep]
    return ids


def replay_single_query(
    pool_dir: str,
    idx: int,
    *,
    mode: str = 'geometry_audit',
    top_m: int = 5,
    nms_iou: float = 0.45,
    pass2_mode: str = 'binary_v1',
    use_rescue_branch: bool = False,
    out_img_dir: str = '',
    client: Any = None,
    gt_bbox: Optional[Sequence[float]] = None,
    verify_sha256: bool = True,
) -> Dict[str, Any]:
    """Replay one sparf_pool_v2 query purely on CPU (GT strictly isolated to post-hoc audit!)."""
    t0 = time.time()
    q = load_sparf_pool_v2_query(pool_dir, idx, verify_sha256=verify_sha256, use_rescue_branch=use_rescue_branch)
    loci = q['loci']
    anchors_meta = q['anchors_meta']
    anchors_pts = q['anchors_pts']
    pts_scene = q['pts_scene']
    cols_scene = q['cols_scene']
    axis = q['axis']
    info = q['info']
    cues = q['cues']
    lex = q['lex']
    exp_ancs = q['sanitized_parse'].get('explicit_anchors') or []
    active_triples = q['active_triples']
    T_best = active_triples[0][2] if active_triples else None

    if not loci:
        rec = {
            'idx': int(idx), 'scene_id': q['scene_id'], 'status': 'no_clusters',
            'n_clusters': 0, 'finalists': [], 'ranked_ids': [], 'pick': None, 'pred_bbox': None,
            'p1_record': None, 'p2_record': None, 'elapsed_s': round(time.time() - t0, 3),
        }
    else:
        cpts_list = [c['pts_aligned'] for c in loci]
        ref_frame = build_reference_frame(
            pts_scene, anchors_meta, anchors_pts, cues,
            clusters_pts=cpts_list, explicit_anchors=exp_ancs, T_best=T_best, axis=axis,
        )
        fg = score_candidates_factor_graph(
            loci, cpts_list, anchors_meta, anchors_pts, pts_scene, cues, ref_frame,
            explicit_anchors=exp_ancs, top_m=int(top_m), nms_iou=float(nms_iou),
        )
        fg_top7 = score_candidates_factor_graph(
            loci, cpts_list, anchors_meta, anchors_pts, pts_scene, cues, ref_frame,
            explicit_anchors=exp_ancs, top_m=7, nms_iou=float(nms_iou),
        )
        fids = fg['finalist_ids']
        fids7 = fg_top7['finalist_ids']
        rec = {
            'idx': int(idx), 'scene_id': q['scene_id'], 'target_cls': lex['c_spec'],
            'status': 'ok', 'n_clusters': len(loci), 'frame_mode': ref_frame['mode'],
            'ranked_ids': list(fg['ranked_ids']),
            'nms_suppressed_ids': list(fg.get('nms_suppressed_ids') or []),
            'finalists': list(fids), 'finalists_top7': list(fids7),
            'margin_top1_top2': fg['margin_top1_top2'],
            'used_rescue_branch': q['used_rescue_branch'],
        }

        if mode == 'geometry_audit':
            pick_id = int(fids[0])
            rec.update({
                'pick': pick_id, 'pred_bbox': loci[pick_id - 1]['bbox'],
                'p1_record': None, 'p2_record': None, 'two_pass_used': False,
            })
        elif mode == 'replay_render_check':
            bundle = render_sparf_pass1_bundle(
                idx, q['description'], lex['c_spec'], pts_scene, cols_scene, loci, fg, cues,
                ref_frame, anchors_meta, anchors_pts, active_triples, info, axis, out_img_dir,
            )
            pick_id = int(fids[0])
            rec.update({
                'pick': pick_id, 'pred_bbox': loci[pick_id - 1]['bbox'],
                'wide_rgb_used': bundle['wide_rgb_used'],
                'rgb_rendered_ids': bundle['rgb_rendered_ids'],
                'bev_path': bundle['bev_path'],
                'img2_path': bundle['img2_path'],
                'rgb_strip_path': bundle['rgb_strip_path'],
                'p1_record': None, 'p2_record': None, 'two_pass_used': False,
            })
        elif mode == 'vlm_eval':
            if client is None:
                raise ValueError('mode=vlm_eval requires a valid client')
            adj = adjudicate_sparf_from_state(
                idx, q['description'], lex['c_spec'], pts_scene, cols_scene, loci, fg, cues,
                ref_frame, anchors_meta, anchors_pts, active_triples, info, axis, out_img_dir,
                client, pass2_mode=pass2_mode,
            )
            chosen_id = int(adj['chosen_id'])
            rec.update({
                'status': adj['status'], 'pick': chosen_id,
                'pred_bbox': [float(x) for x in loci[chosen_id - 1]['bbox']],
                'pass1_pick': adj['pass1_pick'], 'pass2_pick': adj['pass2_pick'],
                'two_pass_used': adj['two_pass_used'],
                'p1_record': adj['p1_record'], 'p2_record': adj['p2_record'],
                'wide_rgb_used': adj['wide_rgb_used'],
                'attr_verdict': adj['attr_verdict'], 'rel_verdict': adj['rel_verdict'],
                'parse_mode': adj['parse_mode'], 'why': adj['why'],
            })
        else:
            raise ValueError(f'Unknown replay mode: {mode}')

        rec['elapsed_s'] = round(time.time() - t0, 3)

    # Outer GT-isolated post-hoc audit layer
    if gt_bbox is not None:
        cand_boxes = [c['bbox'] for c in loci]
        atom_boxes = [c['extents']['atomic'] for c in loci if isinstance(c.get('extents'), dict) and c['extents'].get('atomic')]
        comp_boxes = [c['extents']['complete'] for c in loci if isinstance(c.get('extents'), dict) and c['extents'].get('complete')]
        c_ious = [_iou_3d_f64(gt_bbox, b) for b in cand_boxes]
        a_ious = [_iou_3d_f64(gt_bbox, b) for b in atom_boxes]
        k_ious = [_iou_3d_f64(gt_bbox, b) for b in comp_boxes]
        p_iou = _iou_3d_f64(gt_bbox, rec.get('pred_bbox'))
        rec['pred_iou'] = round(p_iou, 4)
        rec['oracle_iou'] = round(max(c_ious, default=0.0), 4)
        rec['multi_extent_oracle_iou'] = round(max(c_ious + a_ious + k_ious, default=0.0), 4)
        f5 = rec.get('finalists') or []
        f7 = rec.get('finalists_top7') or f5
        rec['top5_oracle_iou'] = round(max((c_ious[i - 1] for i in f5 if 1 <= i <= len(c_ious)), default=0.0), 4)
        rec['top7_oracle_iou'] = round(max((c_ious[i - 1] for i in f7 if 1 <= i <= len(c_ious)), default=0.0), 4)
        p1_r = rec.get('p1_record')
        p2_r = rec.get('p2_record')
        p1_iou = _iou_3d_f64(gt_bbox, p1_r['pred_bbox']) if (isinstance(p1_r, dict) and p1_r.get('pred_bbox')) else p_iou
        p2_iou = _iou_3d_f64(gt_bbox, p2_r['pred_bbox']) if (isinstance(p2_r, dict) and p2_r.get('pred_bbox')) else None
        rec['p1_pick_iou'] = round(p1_iou, 4)
        rec['p2_pick_iou'] = round(p2_iou, 4) if p2_iou is not None else None
        rec['p2_flip_class'] = _classify_p2_flip(p1_iou, p2_iou, bool(isinstance(p2_r, dict) and p2_r.get('flipped')))
        pk = rec.get('pick')
        if pk is not None and 1 <= int(pk) <= len(loci):
            w_ext = loci[int(pk) - 1].get('extents') if isinstance(loci[int(pk) - 1].get('extents'), dict) else {}
            rec['winner_atomic_iou'] = round(_iou_3d_f64(gt_bbox, w_ext.get('atomic')), 4) if w_ext.get('atomic') else round(p_iou, 4)
            rec['winner_complete_iou'] = round(_iou_3d_f64(gt_bbox, w_ext.get('complete')), 4) if w_ext.get('complete') else round(p_iou, 4)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description='CPU-only faithful replay evaluator for sparf_pool_v2.')
    ap.add_argument('--pool_dir', required=True)
    ap.add_argument('--anno', default='')
    ap.add_argument('--mode', default='geometry_audit', choices=['geometry_audit', 'replay_render_check', 'vlm_eval'])
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    ap.add_argument('--only_idx', default='')
    ap.add_argument('--top_m', type=int, default=5)
    ap.add_argument('--nms_iou', type=float, default=0.45)
    ap.add_argument('--pass2_mode', default='binary_v1', choices=['binary_v1', 'off'])
    ap.add_argument('--use_rescue_branch', action='store_true')
    ap.add_argument('--img_dir', default='')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    gt_map: Dict[int, Any] = {}
    if args.anno and os.path.isfile(args.anno):
        for a in json.load(open(args.anno, encoding='utf-8')):
            if a.get('gt_bbox') is not None:
                gt_map[int(a['idx'])] = a['gt_bbox']

    ids = discover_pool_indices(args.pool_dir, only_idx=args.only_idx)
    client = None
    if args.mode == 'vlm_eval':
        from agent.client import Client
        client = Client(args.model)

    out_f = None
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        out_f = open(args.out, 'w', encoding='utf-8', newline='\n')

    rows = []
    for idx in ids:
        rec = replay_single_query(
            args.pool_dir, idx, mode=args.mode, top_m=args.top_m, nms_iou=args.nms_iou,
            pass2_mode=args.pass2_mode, use_rescue_branch=args.use_rescue_branch,
            out_img_dir=args.img_dir or os.path.join(args.pool_dir, 'replay_imgs'),
            client=client, gt_bbox=gt_map.get(idx),
        )
        rows.append(rec)
        if out_f is not None:
            out_f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
            out_f.flush()
    if out_f is not None:
        out_f.close()

    n = len(rows)
    if n > 0 and gt_map:
        a50 = sum((r.get('pred_iou') or 0.0) >= 0.5 for r in rows)
        o50 = sum((r.get('oracle_iou') or 0.0) >= 0.5 for r in rows)
        t5 = sum((r.get('top5_oracle_iou') or 0.0) >= 0.5 for r in rows)
        t7 = sum((r.get('top7_oracle_iou') or 0.0) >= 0.5 for r in rows)
        me = sum((r.get('multi_extent_oracle_iou') or 0.0) >= 0.5 for r in rows)
        print(
            f'[eval_sparf_pool_v2] mode={args.mode} n={n} | Acc@0.5={100*a50/n:.2f}% ({a50}/{n}) | '
            f'Ora@0.5={100*o50/n:.2f}% ({o50}) | Top5={t5}/{o50} | Top7={t7}/{o50} | mExt@0.5={me}/{n}',
            flush=True,
        )
    else:
        print(f'[eval_sparf_pool_v2] mode={args.mode} n={n} done', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
