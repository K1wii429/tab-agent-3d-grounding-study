# -*- coding: utf-8 -*-
"""D3 Zero-GPU Backend Transplant Diagnostic: Run E2E-v6.3's EXACT Holistic Dual-View
Verification Backend directly on lossless sparf_pool_v2_dev250 (0 GPU cost).

Reuses the exact proven visual renderers, spatial tables, and VLM prompts from
`tab_cloud/e2e_harness_eval.py` and `tab_cloud/gt_b4_harness.py`:
  - Best co-visible first-person RGB frame + camera-aligned Heading-Up BEV (zero BEV/RGB mismatch!)
  - Direct 2-view wide-context HD adjudication for small pools (2 <= N <= 4)
  - Holistic VLM shortlisting (N >= 5, up to K=12/14 candidates) -> 2-view HD finalist adjudication
  - Adaptive complementary-view verification (`dual_view_verify`, +7/-0 p=0.0156 in Suite A)
  - Safe incremental flush + --resume + run_id manifest guard + mandatory AGENTS.md deltas
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

CLOUD_DIR = Path(__file__).resolve().parent
TAB_DIR = CLOUD_DIR.parent / 'TAB-Agent'
os.environ.setdefault('TAB_DIR', str(TAB_DIR))
for _p in (str(TAB_DIR), str(CLOUD_DIR), str(CLOUD_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from our_method.sparf_backend_v3 import (  # noqa: E402
    _get_dual_bboxes,
    box_iou_3d,
    select_finalists_adaptive_mmr,
)
from our_method.sparf_pool_v2 import load_sparf_pool_v2_query  # noqa: E402
from our_method.view_consensus import project_aligned_to_frame  # noqa: E402
from e2e_harness_eval import (  # noqa: E402
    _render_fp_overlay_image,
    render_candidate_gallery,
    render_finalist_wide_context,
    select_complementary_view_frame,
)
from gt_b4_harness import (  # noqa: E402
    ask_b4,
    ask_b4_finalists,
    ask_b4_shortlist,
    build_pairwise_finalist_table,
    build_spatial_table,
    load_font,
    render_heading_bev,
)

REF_BASELINES = {
    'TAB-Official (released)': {'acc50': 45.20, 'acc25': 71.20, 'miou': 0.4213, 'unique': 56.52, 'multiple': 38.61},
    'TAB-Base (repro)':        {'acc50': 41.20, 'acc25': 65.20, 'miou': 0.3977, 'unique': 57.61, 'multiple': 31.65},
    'E2E-v6.3 (frozen)':       {'acc50': 42.40, 'acc25': 58.00, 'miou': 0.3547, 'unique': 51.09, 'multiple': 37.34},
    'SPARF-3D v2 (M4)':        {'acc50': 38.00, 'acc25': 53.20, 'miou': 0.3415, 'unique': 55.43, 'multiple': 27.85},
    'SPARF-E2 v3.1':           {'acc50': 37.60, 'acc25': 54.00, 'miou': 0.3396, 'unique': 54.35, 'multiple': 27.85},
}


def compute_d3_run_id(cfg: Dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()[:16]


def configure_d3_env(args: argparse.Namespace) -> Dict[str, Any]:
    """Match run_e2e_v63.sh VLM environment controls deterministically."""
    os.environ['TAB_THINKING'] = str(int(args.thinking))
    os.environ['TAB_API_MAX_TOKENS'] = str(int(args.max_tokens))
    os.environ['TAB_IMG_MAX_SIDE'] = str(int(args.img_max_side))
    os.environ['TAB_GEN_TEMPERATURE'] = str(float(args.temperature))
    if int(args.thinking_budget) > 0:
        os.environ['TAB_THINKING_BUDGET'] = str(int(args.thinking_budget))
    else:
        os.environ.pop('TAB_THINKING_BUDGET', None)
    if args.usage_log:
        Path(args.usage_log).parent.mkdir(parents=True, exist_ok=True)
        os.environ['TAB_USAGE_LOG'] = str(Path(args.usage_log).resolve())
    return {
        'thinking': int(args.thinking),
        'thinking_budget': int(args.thinking_budget),
        'max_tokens': int(args.max_tokens),
        'img_max_side': int(args.img_max_side),
        'temperature': float(args.temperature),
    }


def _load_depth_m(dep_p: str, dep_cache: Dict[str, Optional[np.ndarray]]) -> Optional[np.ndarray]:
    if dep_p in dep_cache:
        return dep_cache[dep_p]
    dep_m = None
    if dep_p and os.path.exists(dep_p):
        d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
        if d_raw is not None:
            dep_m = d_raw.astype(np.float32) / 1000.0
    if len(dep_cache) < 256:
        dep_cache[dep_p] = dep_m
    return dep_m


def _build_clusters_and_frames_from_pool(
    st: Dict[str, Any],
    top_k: int,
    nms_iou: float,
    dep_cache: Dict[str, Optional[np.ndarray]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[int, Dict[str, Any]], List[int], str]:
    """Convert sparf_pool_v2 query record into exact E2E-v6.3 clusters/inst_dict/frames_meta structures."""
    loci = st.get('loci') or []
    locus_by_id: Dict[int, Dict[str, Any]] = {}
    for i_l, loc in enumerate(loci):
        oid = int(loc.get('cand_id', loc.get('orig_id', loc.get('id', i_l + 1))))
        locus_by_id[oid] = loc

    fg = st.get('fg_saved') or {}
    if top_k > 0 and fg:
        fins, _ = select_finalists_adaptive_mmr(
            fg,
            top_m_base=int(top_k),
            top_m_dense=int(top_k),
            dense_n_thresh=1,
            mmr_lambda=0.0,
            nms_iou=float(nms_iou),
        )
        sel_pairs = [(int(f['orig_id']), float(f.get('total_score', 0.0))) for f in fins if int(f['orig_id']) in locus_by_id]
    else:
        sel_pairs = [(oid, 0.0) for oid in sorted(locus_by_id.keys())]

    clusters: List[Dict[str, Any]] = []
    for oid, fg_sc in sel_pairs:
        loc = locus_by_id[oid]
        ab, _, _ = _get_dual_bboxes(loc)
        bbox = list(ab) if (ab and len(ab) == 6) else list(loc['bbox'])
        pts = np.asarray(loc.get('pts_aligned', loc.get('pts', np.zeros((0, 3)))), dtype=np.float64)
        clusters.append({
            'orig_id': oid,
            'bbox': bbox,
            'pts_aligned': pts,
            'n_frames': int(loc.get('n_frames', loc.get('n_views', 1))),
            'landmark_score': float(fg_sc),
            'seg_prompt': str(loc.get('seg_prompt', '')),
        })

    sp = st.get('sanitized_parse') or {}
    target_cls = str(sp.get('target_cls') or 'object')

    inst_dict: Dict[int, Dict[str, Any]] = {}
    order: List[int] = []
    for i_c, c in enumerate(clusters, 1):
        inst_dict[i_c] = {'label': target_cls, 'pts_aligned': c['pts_aligned']}
        order.append(i_c)

    next_id = 100
    anchors_meta = st.get('anchors_meta') or []
    anchors_pts = st.get('anchors_pts') or []
    for ai, am in enumerate(anchors_meta):
        apts = anchors_pts[ai] if ai < len(anchors_pts) else None
        if apts is None or len(apts) == 0:
            continue
        inst_dict[next_id] = {
            'label': str(am.get('label', 'anchor')),
            'pts_aligned': np.asarray(apts, dtype=np.float64),
        }
        next_id += 1

    frames_meta: List[Dict[str, Any]] = []
    for rgb_p, dep_p, T_d2w in (st.get('active_triples') or []):
        if not rgb_p or not os.path.exists(rgb_p):
            continue
        frames_meta.append({
            'rgb_path': rgb_p,
            'dep_path': dep_p,
            'T_d2w': np.asarray(T_d2w, dtype=np.float64),
            'depth_m': _load_depth_m(dep_p, dep_cache),
        })
    return clusters, frames_meta, inst_dict, order, target_cls


def adjudicate_v63_on_pool_query(
    idx: int,
    st: Dict[str, Any],
    out_img_dir: str,
    client: Any,
    top_k: int = 12,
    nms_iou: float = 0.65,
    direct_finalist_max_n: int = 4,
    shortlist_max_k: int = 3,
    shortlist_pad_min: int = 2,
    use_two_pass: bool = True,
    use_gallery: bool = True,
    dual_view_verify: bool = True,
    dual_view_min_clusters: int = 5,
    dual_view_always: bool = False,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run exact E2E-v6.3 holistic VLM backend on one sparf_pool_v2 query record."""
    dcache = dep_cache if dep_cache is not None else {}
    icache = img_cache if img_cache is not None else {}

    clusters, gallery_frames_meta, inst_dict, order, target_cls = _build_clusters_and_frames_from_pool(
        st, top_k=top_k, nms_iou=nms_iou, dep_cache=dcache,
    )
    if not clusters:
        return {
            'status': 'no_clusters',
            'n_clusters': 0,
            'selected_orig_ids': [],
            'pick': 0,
            'pick_orig_id': None,
            'pred_bbox': None,
            'single_view_pick': 0,
            'single_view_bbox': None,
            'dual_view_triggered': False,
            'dual_view_disagreed': False,
            'why': 'no_clusters',
        }

    desc = str(st.get('description') or '')
    info = st['info']
    axis = np.asarray(st['axis'], dtype=np.float64)
    axis_inv = np.linalg.inv(axis)
    pts_scene = np.asarray(st['pts_scene'], dtype=np.float64)
    cols_scene = np.asarray(st['cols_scene'], dtype=np.uint8)
    all_triples = list(st.get('active_triples') or [])
    sp = st.get('sanitized_parse') or {}
    explicit_anchors = list(sp.get('explicit_anchors') or sp.get('anchors') or [])

    two_pass_used = False
    finalists: List[int] = []
    pass1_pick = 0
    pass2_pick = 0
    pass1_conf = 'none'
    single_view_pick = 0
    dual_view_triggered = False
    dual_view_disagreed = False
    view_b_pick = 0
    view_b_finalists: List[int] = []
    view_b_angle_deg: Optional[float] = None
    why = ''

    if len(clusters) == 1:
        pick = 1
        single_view_pick = 1
        why = 'single_cluster'
    else:
        best_frame = None
        for fm in gallery_frames_meta:
            T_d2w = fm['T_d2w']
            dep_m = fm['depth_m']
            projs, vis_cnt, tot_pts = {}, 0, 0
            for cid in order:
                u, v, _ = project_aligned_to_frame(inst_dict[cid]['pts_aligned'], T_d2w, axis_inv, info, depth_m=dep_m)
                projs[cid] = (u, v)
                if len(u) >= 20:
                    vis_cnt += 1
                tot_pts += min(len(u), 300)
            if best_frame is None or (vis_cnt, tot_pts) > (best_frame['vis'], best_frame['tot']):
                best_frame = {'rgb_path': fm['rgb_path'], 'T': T_d2w, 'projs': projs, 'vis': vis_cnt, 'tot': tot_pts}

        if best_frame is None:
            return {
                'status': 'no_frames',
                'n_clusters': len(clusters),
                'selected_orig_ids': [int(c['orig_id']) for c in clusters],
                'pick': 1,
                'pick_orig_id': int(clusters[0]['orig_id']),
                'pred_bbox': list(clusters[0]['bbox']),
                'single_view_pick': 1,
                'single_view_bbox': list(clusters[0]['bbox']),
                'dual_view_triggered': False,
                'dual_view_disagreed': False,
                'why': 'no_visible_frames_fallback_top1',
            }

        os.makedirs(out_img_dir, exist_ok=True)
        fp_path = os.path.join(out_img_dir, f'd3_q{idx:03d}_fp.jpg')
        bev_path = os.path.join(out_img_dir, f'd3_q{idx:03d}_hbev.jpg')
        gal_path = os.path.join(out_img_dir, f'd3_q{idx:03d}_gal.jpg')

        f_badge = load_font(22)
        _render_fp_overlay_image(best_frame, order, fp_path, f_badge)

        if use_two_pass and 2 <= len(clusters) <= int(direct_finalist_max_n):
            two_pass_used = True
            direct_ids = list(order)
            direct_0based = [fid - 1 for fid in direct_ids]
            finalists = list(direct_ids)
            pass1_pick = 1
            pass1_conf = f'direct_{len(direct_ids)}'
            wctx_path = os.path.join(out_img_dir, f'd3_q{idx:03d}_wctx.jpg')
            fbv_path = os.path.join(out_img_dir, f'd3_q{idx:03d}_fbv.jpg')
            render_finalist_wide_context(
                clusters, direct_0based, all_triples, axis_inv, info, icache,
                wctx_path, dep_cache=dcache,
            )
            fbv_img = render_heading_bev(
                pts_scene, cols_scene, inst_dict, order, target_cls, best_frame['T'], axis,
                size=800, badge_labels={cid: str(cid) for cid in order}, highlight_ids=direct_ids, info=info,
            )
            fbv_img.save(fbv_path, quality=92)
            pw_tbl = build_pairwise_finalist_table(
                pts_scene, inst_dict, direct_ids, target_cls, best_frame['T'], axis,
                all_order=order, info=info,
            )
            pick, why = ask_b4_finalists(client, wctx_path, fbv_path, pw_tbl, desc, direct_ids, fp_path=fp_path)
            pass2_pick = int(pick) if isinstance(pick, (int, np.integer)) else 0
            single_view_pick = pass2_pick if 1 <= pass2_pick <= len(clusters) else 0
        else:
            bev_img = render_heading_bev(
                pts_scene, cols_scene, inst_dict, order, target_cls, best_frame['T'], axis, size=800, info=info,
            )
            bev_img.save(bev_path, quality=92)

            if use_gallery:
                render_candidate_gallery(clusters, gallery_frames_meta, axis_inv, info, icache, gal_path)
            else:
                gal_path = None

            spatial_table = build_spatial_table(
                pts_scene, inst_dict, order, target_cls, best_frame['T'], axis, info=info,
            )

            if use_two_pass:
                top_k_sel, p1_pick, p1_conf, _ = ask_b4_shortlist(
                    client, fp_path, bev_path, spatial_table, desc, len(order),
                    gallery_path=gal_path, max_k=int(shortlist_max_k),
                )
                pass1_pick = int(p1_pick) if isinstance(p1_pick, (int, np.integer)) else 0
                pass1_conf = str(p1_conf or 'medium')
                top_k_clean: List[int] = []
                for fid in (top_k_sel or []):
                    try:
                        fi = int(fid)
                    except Exception:
                        continue
                    if 1 <= fi <= len(clusters) and fi not in top_k_clean:
                        top_k_clean.append(fi)

                max_fin = min(max(1, int(shortlist_max_k)), len(clusters))
                target_fin = min(max(1, int(shortlist_pad_min)), max_fin)
                if len(top_k_clean) < target_fin:
                    p_anchor = top_k_clean[0] if top_k_clean else (pass1_pick if 1 <= pass1_pick <= len(clusters) else 1)
                    if p_anchor not in top_k_clean:
                        top_k_clean.append(p_anchor)
                    p_ctr = np.asarray(clusters[p_anchor - 1]['bbox'][:3], dtype=np.float64)
                    rem_ids = [oid for oid in order if oid not in top_k_clean]
                    rem_ids.sort(
                        key=lambda oid: (
                            float(clusters[oid - 1].get('landmark_score', 0.0)) if explicit_anchors else 0.0,
                            -float(np.linalg.norm(np.asarray(clusters[oid - 1]['bbox'][:3], dtype=np.float64) - p_ctr)),
                            int(clusters[oid - 1].get('n_frames', 1)),
                        ),
                        reverse=True,
                    )
                    for oid in rem_ids:
                        if len(top_k_clean) >= target_fin:
                            break
                        top_k_clean.append(oid)

                finalists = list(top_k_clean[:max_fin])
                judge_ids = sorted(finalists)
                two_pass_used = True
                f_0based = [fid - 1 for fid in judge_ids]
                wctx_path = os.path.join(out_img_dir, f'd3_q{idx:03d}_wctx.jpg')
                fbv_path = os.path.join(out_img_dir, f'd3_q{idx:03d}_fbv.jpg')
                render_finalist_wide_context(
                    clusters, f_0based, all_triples, axis_inv, info, icache,
                    wctx_path, dep_cache=dcache,
                )
                fbv_img = render_heading_bev(
                    pts_scene, cols_scene, inst_dict, order, target_cls, best_frame['T'], axis,
                    size=800, badge_labels={fid: str(fid) for fid in order}, highlight_ids=judge_ids, info=info,
                )
                fbv_img.save(fbv_path, quality=92)
                pw_tbl = build_pairwise_finalist_table(
                    pts_scene, inst_dict, judge_ids, target_cls, best_frame['T'], axis,
                    all_order=order, info=info,
                )
                pick, why = ask_b4_finalists(client, wctx_path, fbv_path, pw_tbl, desc, judge_ids, fp_path=fp_path)
                pass2_pick = int(pick) if isinstance(pick, (int, np.integer)) else 0
                single_view_pick = pass2_pick if 1 <= pass2_pick <= len(clusters) else 0

                if dual_view_verify and len(clusters) >= int(dual_view_min_clusters):
                    skip_high_conf = (not dual_view_always) and (
                        pass1_conf == 'high' and pass1_pick == single_view_pick and 1 <= single_view_pick <= len(clusters)
                    )
                    if not skip_high_conf:
                        alt_frame = select_complementary_view_frame(
                            gallery_frames_meta, inst_dict, order, best_frame, axis_inv, info, axis,
                        )
                        if alt_frame is not None:
                            dual_view_triggered = True
                            view_b_angle_deg = round(float(alt_frame.get('angle_deg', 0.0)), 1)
                            fp_b_path = os.path.join(out_img_dir, f'd3_q{idx:03d}_fp_vb.jpg')
                            bev_b_path = os.path.join(out_img_dir, f'd3_q{idx:03d}_hbev_vb.jpg')
                            _render_fp_overlay_image(alt_frame, order, fp_b_path, f_badge)
                            bev_b_img = render_heading_bev(
                                pts_scene, cols_scene, inst_dict, order, target_cls, alt_frame['T'], axis, size=800, info=info,
                            )
                            bev_b_img.save(bev_b_path, quality=92)
                            spatial_table_b = build_spatial_table(
                                pts_scene, inst_dict, order, target_cls, alt_frame['T'], axis, info=info,
                            )
                            top_k_b, p1_b, _, _ = ask_b4_shortlist(
                                client, fp_b_path, bev_b_path, spatial_table_b, desc, len(order),
                                gallery_path=gal_path, max_k=int(shortlist_max_k),
                            )
                            vb_clean = []
                            for fid in (top_k_b or []):
                                try:
                                    fi = int(fid)
                                except Exception:
                                    continue
                                if 1 <= fi <= len(clusters) and fi not in vb_clean:
                                    vb_clean.append(fi)
                            view_b_finalists = vb_clean
                            try:
                                p1_bi = int(p1_b)
                            except Exception:
                                p1_bi = 0
                            view_b_pick = p1_bi if 1 <= p1_bi <= len(clusters) else 0
                            if 1 <= view_b_pick <= len(clusters) and 1 <= single_view_pick <= len(clusters) and view_b_pick != single_view_pick:
                                dual_view_disagreed = True
                                h2h_ids = sorted([single_view_pick, view_b_pick])
                                h2h_0based = [fid - 1 for fid in h2h_ids]
                                h2h_wctx = os.path.join(out_img_dir, f'd3_q{idx:03d}_dv_wctx.jpg')
                                h2h_fbv = os.path.join(out_img_dir, f'd3_q{idx:03d}_dv_fbv.jpg')
                                render_finalist_wide_context(
                                    clusters, h2h_0based, all_triples, axis_inv, info, icache,
                                    h2h_wctx, dep_cache=dcache,
                                )
                                h2h_bev_img = render_heading_bev(
                                    pts_scene, cols_scene, inst_dict, order, target_cls, best_frame['T'], axis,
                                    size=800, badge_labels={fid: str(fid) for fid in order}, highlight_ids=h2h_ids, info=info,
                                )
                                h2h_bev_img.save(h2h_fbv, quality=92)
                                h2h_pw = build_pairwise_finalist_table(
                                    pts_scene, inst_dict, h2h_ids, target_cls, best_frame['T'], axis,
                                    all_order=order, info=info,
                                )
                                dv_pick, dv_why = ask_b4_finalists(
                                    client, h2h_wctx, h2h_fbv, h2h_pw, desc, h2h_ids,
                                    fp_path=fp_path, alt_fp_path=fp_b_path,
                                )
                                if dv_pick in set(h2h_ids):
                                    why = f"[dv:{single_view_pick}v{view_b_pick}->{dv_pick}] {dv_why}"
                                    pick = int(dv_pick)
            else:
                pick, why = ask_b4(client, fp_path, bev_path, spatial_table, desc, len(order), mode='full', gallery_path=gal_path)
                single_view_pick = int(pick) if isinstance(pick, (int, np.integer)) and 1 <= int(pick) <= len(clusters) else 0

    try:
        pick_int = int(pick)
    except Exception:
        pick_int = 1
    if not (1 <= pick_int <= len(clusters)):
        pick_int = single_view_pick if 1 <= single_view_pick <= len(clusters) else 1

    sv_bbox = list(clusters[single_view_pick - 1]['bbox']) if 1 <= single_view_pick <= len(clusters) else list(clusters[pick_int - 1]['bbox'])
    return {
        'status': 'ok',
        'target_cls': target_cls,
        'n_clusters': len(clusters),
        'selected_orig_ids': [int(c['orig_id']) for c in clusters],
        'pick': pick_int,
        'pick_orig_id': int(clusters[pick_int - 1]['orig_id']),
        'pred_bbox': list(clusters[pick_int - 1]['bbox']),
        'single_view_pick': single_view_pick,
        'single_view_bbox': sv_bbox,
        'two_pass_used': two_pass_used,
        'finalists': finalists,
        'pass1_pick': pass1_pick,
        'pass2_pick': pass2_pick,
        'pass1_conf': pass1_conf,
        'dual_view_triggered': dual_view_triggered,
        'dual_view_disagreed': dual_view_disagreed,
        'view_b_pick': view_b_pick,
        'view_b_finalists': view_b_finalists,
        'view_b_angle_deg': view_b_angle_deg,
        'why': str(why or '')[:300],
    }


def load_resumable_rows(out_p: Path, run_id: str, planned_ids: List[int]) -> Tuple[List[Dict[str, Any]], set]:
    mf_p = Path(str(out_p) + '.manifest.json')
    if mf_p.exists():
        mf = json.loads(mf_p.read_text(encoding='utf-8'))
        if mf.get('run_id') and mf.get('run_id') != run_id:
            raise ValueError(f"Resume run_id mismatch: existing={mf.get('run_id')} vs current={run_id}")
    if not out_p.exists():
        return [], set()

    planned_set = set(planned_ids)
    raw_lines = out_p.read_text(encoding='utf-8').splitlines()
    valid_rows: List[Dict[str, Any]] = []
    seen_ids: set = set()
    trimmed = False
    for li, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            if li == len(raw_lines) - 1:
                trimmed = True
                break
            raise ValueError(f"Corrupt non-trailing JSONL line {li + 1} in {out_p}")
        rid = int(rec['idx'])
        if rec.get('run_id') and rec.get('run_id') != run_id:
            raise ValueError(f"Row idx={rid} run_id mismatch: {rec.get('run_id')} vs {run_id}")
        if rid not in planned_set:
            raise ValueError(f"Unexpected idx={rid} in {out_p} not in planned_ids")
        if rid in seen_ids:
            raise ValueError(f"Duplicate idx={rid} in {out_p}")
        seen_ids.add(rid)
        valid_rows.append(rec)
    if trimmed:
        with open(out_p, 'w', encoding='utf-8', newline='\n') as f:
            for r in valid_rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return valid_rows, seen_ids


def summarize_d3_results(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {'label': label, 'n': 0}
    ious = np.array([float(r.get('pred_iou', 0.0)) for r in rows], dtype=np.float64)
    sv_ious = np.array([float(r.get('pred_iou_single_view', r.get('pred_iou', 0.0))) for r in rows], dtype=np.float64)
    acc50 = float(np.mean(ious >= 0.50) * 100.0)
    sv_acc50 = float(np.mean(sv_ious >= 0.50) * 100.0)
    acc25 = float(np.mean(ious >= 0.25) * 100.0)
    miou = float(np.mean(ious))
    u_rows = [r for r in rows if r.get('type') == 'unique']
    m_rows = [r for r in rows if r.get('type') == 'multiple']
    uniq = float(np.mean([float(r.get('pred_iou', 0.0)) >= 0.50 for r in u_rows]) * 100.0) if u_rows else 0.0
    mult = float(np.mean([float(r.get('pred_iou', 0.0)) >= 0.50 for r in m_rows]) * 100.0) if m_rows else 0.0
    dv_trig = sum(1 for r in rows if r.get('dual_view_triggered'))
    dv_dis = sum(1 for r in rows if r.get('dual_view_disagreed'))
    dv_gain = sum(1 for r in rows if float(r.get('pred_iou_single_view', 0.0)) < 0.50 <= float(r.get('pred_iou', 0.0)))
    dv_loss = sum(1 for r in rows if float(r.get('pred_iou_single_view', 0.0)) >= 0.50 > float(r.get('pred_iou', 0.0)))
    n_err = sum(1 for r in rows if r.get('status') == 'error')
    sel_ora50 = sum(1 for r in rows if float(r.get('selected_oracle_iou', 0.0)) >= 0.50)
    hits50 = int(np.sum(ious >= 0.50))

    summary = {
        'label': label,
        'n': n,
        'errors': n_err,
        'hits50': hits50,
        'selected_oracle50': sel_ora50,
        'conversion_on_selected_pct': round(hits50 / max(sel_ora50, 1) * 100.0, 2),
        'single_view_acc50': round(sv_acc50, 2),
        'acc50': round(acc50, 2),
        'acc25': round(acc25, 2),
        'miou': round(miou, 4),
        'unique': round(uniq, 2),
        'multiple': round(mult, 2),
        'dual_view_triggered': dv_trig,
        'dual_view_disagreed': dv_dis,
        'dual_view_gain': dv_gain,
        'dual_view_loss': dv_loss,
        'deltas': {},
    }
    for rname, ref in REF_BASELINES.items():
        summary['deltas'][rname] = {
            'dAcc50': round(acc50 - ref['acc50'], 2),
            'dAcc25': round(acc25 - ref['acc25'], 2),
            'dmIoU': round(miou - ref['miou'], 4),
            'dUnique': round(uniq - ref['unique'], 2),
            'dMultiple': round(mult - ref['multiple'], 2),
        }
    return summary


def run_d3_eval(args: argparse.Namespace, client: Any = None) -> Dict[str, Any]:
    pool_dir = Path(args.pool_dir)
    anno = json.loads(Path(args.anno).read_text(encoding='utf-8'))
    anno_by_idx = {int(i): item for i, item in enumerate(anno)}

    q_files = sorted((pool_dir / 'queries').glob('pool_q*.json'))
    q_ids = [int(p.stem.replace('pool_q', '')) for p in q_files]
    if args.only_idx:
        wanted = {int(x.strip()) for x in args.only_idx.split(',') if x.strip()}
        q_ids = [i for i in q_ids if i in wanted]
    if args.limit and args.limit > 0:
        q_ids = q_ids[:int(args.limit)]

    env_cfg = configure_d3_env(args)
    cfg = {
        'schema': 'd3_v63_backend_on_pool_v1',
        'pool_dir': str(pool_dir.name),
        'model': str(args.model),
        'top_k': int(args.top_k),
        'nms_iou': float(args.nms_iou),
        'direct_finalist_max_n': int(args.direct_finalist_max_n),
        'shortlist_max_k': int(args.shortlist_max_k),
        'shortlist_pad_min': int(args.shortlist_pad_min),
        'dual_view_verify': bool(args.dual_view_verify),
        'dual_view_min_clusters': int(args.dual_view_min_clusters),
        'dual_view_always': bool(args.dual_view_always),
        'env': env_cfg,
    }
    run_id = compute_d3_run_id(cfg)
    out_p = Path(args.out) if args.out else None

    out_rows: List[Dict[str, Any]] = []
    done_ids: set = set()
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if args.resume:
            out_rows, done_ids = load_resumable_rows(out_p, run_id, q_ids)
        else:
            out_p.write_bytes(b'')
        mf_p = Path(str(out_p) + '.manifest.json')
        mf_p.write_bytes(
            (json.dumps({'run_id': run_id, 'cfg': cfg, 'planned_ids': q_ids}, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
        )

    if client is None:
        from agent.client import Client
        client = Client(model_id=args.model)

    def _append_row(rec: Dict[str, Any]) -> None:
        out_rows.append(rec)
        if out_p is not None:
            with open(out_p, 'a', encoding='utf-8', newline='\n') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                f.flush()

    dep_cache: Dict[str, Optional[np.ndarray]] = {}
    img_cache: Dict[str, Any] = {}
    last_scene = None
    t_start = time.perf_counter()

    for q_idx in q_ids:
        if q_idx in done_ids:
            continue
        t_q = time.perf_counter()
        st = load_sparf_pool_v2_query(str(pool_dir), q_idx, verify_sha256=(not args.skip_sha256))
        if st['scene_id'] != last_scene:
            dep_cache.clear()
            img_cache.clear()
            last_scene = st['scene_id']

        item = anno_by_idx.get(q_idx, {})
        gt = item.get('gt_bbox')
        q_type = str(item.get('type', 'multiple'))
        loci = st.get('loci') or []
        pool_ora = max((box_iou_3d(_get_dual_bboxes(c)[0], gt) for c in loci), default=0.0) if gt else 0.0

        try:
            res = adjudicate_v63_on_pool_query(
                idx=q_idx, st=st, out_img_dir=str(args.img_dir), client=client,
                top_k=int(args.top_k), nms_iou=float(args.nms_iou),
                direct_finalist_max_n=int(args.direct_finalist_max_n),
                shortlist_max_k=int(args.shortlist_max_k),
                shortlist_pad_min=int(args.shortlist_pad_min),
                use_two_pass=True, use_gallery=True,
                dual_view_verify=bool(args.dual_view_verify),
                dual_view_min_clusters=int(args.dual_view_min_clusters),
                dual_view_always=bool(args.dual_view_always),
                dep_cache=dep_cache, img_cache=img_cache,
            )
        except Exception as exc:
            _append_row({
                'idx': q_idx,
                'scene_id': st['scene_id'],
                'type': q_type,
                'status': 'error',
                'error': str(exc)[:240],
                'pred_iou': 0.0,
                'pred_iou_single_view': 0.0,
                'pool_oracle_iou': round(pool_ora, 4),
                'selected_oracle_iou': 0.0,
                'run_id': run_id,
            })
            print(f"[d3] {len(out_rows):3d}/{len(q_ids)} idx={q_idx:3d} ERROR: {str(exc)[:120]}", flush=True)
            continue

        pred_iou = box_iou_3d(res.get('pred_bbox'), gt) if (gt and res.get('pred_bbox')) else 0.0
        sv_iou = box_iou_3d(res.get('single_view_bbox'), gt) if (gt and res.get('single_view_bbox')) else pred_iou
        sel_ids = set(res.get('selected_orig_ids') or [])
        sel_ora = max(
            (box_iou_3d(_get_dual_bboxes(c)[0], gt) for i_l, c in enumerate(loci)
             if int(c.get('cand_id', c.get('orig_id', c.get('id', i_l + 1)))) in sel_ids),
            default=0.0,
        ) if gt else 0.0

        rec = {
            'idx': q_idx,
            'scene_id': st['scene_id'],
            'type': q_type,
            'pool_oracle_iou': round(pool_ora, 4),
            'selected_oracle_iou': round(sel_ora, 4),
            'pred_iou_single_view': round(sv_iou, 4),
            'pred_iou': round(pred_iou, 4),
            'elapsed_s': round(time.perf_counter() - t_q, 2),
            'run_id': run_id,
            **res,
        }
        _append_row(rec)
        if not args.quiet:
            dv_s = f"dv={'D' if res['dual_view_disagreed'] else ('T' if res['dual_view_triggered'] else '-')}"
            print(
                f"[d3] {len(out_rows):3d}/{len(q_ids)} idx={q_idx:3d} [{q_type[:4]}] "
                f"N={res['n_clusters']:2d} p1={res['pass1_pick']} sv={res['single_view_pick']}({sv_iou:.2f}) "
                f"pick={res['pick']}({pred_iou:.3f}) {dv_s} {time.perf_counter() - t_q:.1f}s",
                flush=True,
            )

    elapsed = round(time.perf_counter() - t_start, 2)
    if out_p is not None:
        mf_p = Path(str(out_p) + '.manifest.json')
        mf_p.write_bytes(
            (json.dumps({'run_id': run_id, 'cfg': cfg, 'planned_ids': q_ids, 'n_rows': len(out_rows), 'elapsed_s': elapsed}, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
        )

    out_rows_sorted = sorted(out_rows, key=lambda r: int(r['idx']))
    return summarize_d3_results(out_rows_sorted, f"D3-v63-on-SPARF(K={args.top_k},{run_id[:6]})")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='D3 Zero-GPU E2E-v6.3 Holistic Backend on sparf_pool_v2.')
    ap.add_argument('--pool_dir', required=True)
    ap.add_argument('--anno', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--img_dir', default='d3_imgs')
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    ap.add_argument('--top_k', type=int, default=12)
    ap.add_argument('--nms_iou', type=float, default=0.65)
    ap.add_argument('--direct_finalist_max_n', type=int, default=4)
    ap.add_argument('--shortlist_max_k', type=int, default=3)
    ap.add_argument('--shortlist_pad_min', type=int, default=2)
    ap.add_argument('--dual_view_verify', action='store_true', default=True)
    ap.add_argument('--no_dual_view_verify', dest='dual_view_verify', action='store_false')
    ap.add_argument('--dual_view_min_clusters', type=int, default=5)
    ap.add_argument('--dual_view_always', action='store_true')
    ap.add_argument('--thinking', type=int, default=1)
    ap.add_argument('--thinking_budget', type=int, default=0)
    ap.add_argument('--max_tokens', type=int, default=4096)
    ap.add_argument('--img_max_side', type=int, default=1024)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--usage_log', default='')
    ap.add_argument('--only_idx', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--skip_sha256', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    summary = run_d3_eval(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
