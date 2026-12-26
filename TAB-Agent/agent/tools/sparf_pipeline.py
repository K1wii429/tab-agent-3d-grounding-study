# -*- coding: utf-8 -*-
"""SPARF-3D End-to-End Orchestrator (Pillar I -> Pillar II -> Pillar III -> Pillar IV).

Strict engineering invariants:
  - 100% physically GT-free: accepts NO gt_bbox / object_id / type parameters.
  - Zero circular imports from tab_cloud (uses dependency injection for stage_call_fn / parse_fn).
  - Maps all profiler spans strictly onto the 6 existing _StageProfiler keys:
    ('parse_api', 'sam3', 'vc_cluster', 'fusion_bev', 'reason_api', 'core_refine').
  - Threshold-aware query-order-invariant SAM 3 cache (B4).
  - Preserves intentional empty explicit_anchors=[] in parsed_override (B3).
  - Separate, unmixed Pass-1 & Pass-2 decision records with runner-up provenance (B5).
  - Shared adjudication helper used verbatim by both live inference and CPU sparf_pool_v2 replay (B2).
"""
import hashlib
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from agent.tools.sparf_frustum import (
    build_lexical_hierarchy,
    merge_frame_prompt_instances,
    segment_multi_prompt_shared_vision,
    select_anchor_frustum_zoom_frames,
    select_submodular_frustum_frames,
)
from agent.tools.sparf_superpoints import (
    _iou_3d,
    build_hybrid_mask_part_whole_forest,
    build_observed_surface_index,
    fuse_rgbd_cloud_with_view_rays,
    refine_winner_with_zoom_observations,
)
from agent.tools.sparf_factor_graph import (
    build_reference_frame,
    extract_spatial_cues,
    format_canonical_metric_table,
    score_candidates_factor_graph,
)
from agent.tools.sparf_canonical_view import (
    build_canonical_prompt,
    build_pairwise_verification_prompt,
    parse_canonical_response,
    render_canonical_bev,
    render_finalist_strip,
    render_online_rgb_finalist_strip,
    render_online_wide_rgb_context,
    render_pairwise_verification_strip,
)
from agent.tools.sparf_pool_v2 import write_sparf_pool_v2_query

CACHE_BASE_THRESH = 0.20


def _noop_stage(name: str, func: Callable, *args, **kwargs):
    return func(*args, **kwargs)


def _scan_prompts_cached(
    proc: Any,
    model: Any,
    frame_indices: Sequence[int],
    all_triples: Sequence[Tuple[str, str, np.ndarray]],
    prompts: Sequence[str],
    prompt_weights: Dict[str, float],
    sc_data: Dict[str, Any],
    soft_thresh: float = 0.22,
    stage_call_fn: Callable = _noop_stage,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run SAM 3 across frame_indices with threshold-aware query-order-invariant cache (B4).

    Caches raw detections at min(soft_thresh, CACHE_BASE_THRESH) and filters score >= soft_thresh
    deterministically on every read so anchor (0.35) vs target (0.22) ordering never changes outputs.
    """
    prompt_cache = sc_data.setdefault('sparf_prompt_cache', {})
    dep_cache = sc_data.setdefault('dep_cache', {})
    img_cache = sc_data.setdefault('img_cache', {})
    req_thresh = float(soft_thresh)
    run_thresh = min(req_thresh, float(CACHE_BASE_THRESH))

    shared_used_any = False
    cache_hits = 0
    fallbacks = 0
    frame_obs: List[Dict[str, Any]] = []

    for f_idx in frame_indices:
        fi = int(f_idx)
        rgb_p, dep_p, T_d2w = all_triples[fi]
        missing_prompts = []
        for p in prompts:
            entry = prompt_cache.get((fi, p))
            if isinstance(entry, list):
                # Backward compatibility for legacy pre-seeded unit-test prompt caches
                cache_hits += 1
            elif entry is None or float(entry.get('raw_thresh', 1.0)) > req_thresh + 1e-6:
                missing_prompts.append(p)
            else:
                cache_hits += 1

        if missing_prompts:
            img = img_cache.get(rgb_p)
            if img is None:
                img = Image.open(rgb_p).convert('RGB')
                if len(img_cache) < 96:
                    img_cache[rgb_p] = img
            sub_weights = {p: 1.0 for p in missing_prompts}
            res = stage_call_fn(
                'sam3',
                segment_multi_prompt_shared_vision,
                proc, model, img, missing_prompts, sub_weights, run_thresh, fi,
            )
            sh_ok = bool(res.get('shared_vision_used'))
            if sh_ok:
                shared_used_any = True
            else:
                fallbacks += 1
            ibp = res.get('instances_by_prompt') or {}
            for p in missing_prompts:
                prompt_cache[(fi, p)] = {
                    'raw_thresh': float(run_thresh),
                    'instances': ibp.get(p, []),
                    'shared_vision_used': sh_ok,
                }

        # Deterministic request-threshold filter + prompt-weight recalibration on every read
        per_p: Dict[str, List[Dict[str, Any]]] = {}
        for p in prompts:
            w = float(prompt_weights.get(p, 1.0))
            entry = prompt_cache.get((fi, p))
            if isinstance(entry, list):
                raw_list = entry
            else:
                raw_list = (entry or {}).get('instances') or []
            inst_list = []
            for it in raw_list:
                raw_sc = float(it.get('score', 0.0))
                if raw_sc < req_thresh - 1e-9:
                    continue
                c_it = dict(it)
                c_it['weight'] = w
                c_it['eff_score'] = raw_sc * w
                inst_list.append(c_it)
            per_p[p] = inst_list

        merged_inst = merge_frame_prompt_instances(per_p, prompts, dedup_iou=0.70)

        dep_m = dep_cache.get(rgb_p)
        if dep_m is None and dep_p and os.path.exists(dep_p):
            d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
            if d_raw is not None:
                dep_m = d_raw.astype(np.float32) / 1000.0
                if len(dep_cache) < 256:
                    dep_cache[rgb_p] = dep_m

        frame_obs.append({
            'frame_idx': fi,
            'rgb_path': rgb_p,
            'T_d2w': T_d2w,
            'depth_m': dep_m,
            'instances': merged_inst,
        })

    return frame_obs, {
        'shared_vision_used': shared_used_any,
        'shared_vision_cache_hits': cache_hits,
        'shared_vision_fallbacks': fallbacks,
    }


def _call_vlm_with_thinking_fallback(
    client: Any,
    content: List[Dict[str, Any]],
    valid_ids: Sequence[int],
    stage_call_fn: Callable = _noop_stage,
) -> Dict[str, Any]:
    parsed_res = {
        'pick': None, 'runner_up': None, 'confidence': 'medium',
        'valid': False, 'attr_verdict': 'uncertain', 'rel_verdict': 'uncertain',
        'reason': '', 'parse_mode': 'none',
    }
    for _att in range(2):
        if _att == 1 and os.environ.get('TAB_THINKING') == '1':
            old_t = os.environ.get('TAB_THINKING')
            try:
                os.environ['TAB_THINKING'] = '0'
                raw_out = stage_call_fn('reason_api', client.response, [{'role': 'user', 'content': content}])
            finally:
                if old_t is None:
                    os.environ.pop('TAB_THINKING', None)
                else:
                    os.environ['TAB_THINKING'] = old_t
        else:
            raw_out = stage_call_fn('reason_api', client.response, [{'role': 'user', 'content': content}])
        parsed_res = parse_canonical_response(raw_out, valid_ids)
        if parsed_res['valid']:
            break
    return parsed_res


def render_sparf_pass1_bundle(
    idx: int,
    desc: str,
    target_cls: str,
    pts_scene: np.ndarray,
    cols_scene: np.ndarray,
    loci: Sequence[Dict[str, Any]],
    fg: Dict[str, Any],
    cues: Dict[str, Any],
    ref_frame: Dict[str, Any],
    anchors_meta: Sequence[Dict[str, Any]],
    anchors_pts: Sequence[np.ndarray],
    active_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    out_img_dir: str,
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Image.Image]] = None,
    tag: str = '',
    stage_call_fn: Callable = _noop_stage,
) -> Dict[str, Any]:
    """Render Pass-1 visual bundle + prompt (shared identically by live inference & CPU replay)."""
    os.makedirs(out_img_dir, exist_ok=True)
    cur_fids = fg['finalist_ids']
    fins = [fg['per_candidate'][cid] for cid in cur_fids]
    fpts = [loci[cid - 1]['pts_aligned'] for cid in cur_fids]
    suf = f'_{tag}' if tag else ''
    bev_p = os.path.join(out_img_dir, f'sparf_q{int(idx):03d}{suf}_canon_bev.jpg')
    wide_p = os.path.join(out_img_dir, f'sparf_q{int(idx):03d}{suf}_wide_rgb.jpg')
    strip3d_p = os.path.join(out_img_dir, f'sparf_q{int(idx):03d}{suf}_strip3d.jpg')
    rgb_strip_p = os.path.join(out_img_dir, f'sparf_q{int(idx):03d}{suf}_rgb_strip.jpg')

    stage_call_fn(
        'fusion_bev',
        render_canonical_bev,
        pts_scene, cols_scene, fins, anchors_meta, ref_frame, bev_p, 720,
        fg['active_anchor_orig_indices'],
    )
    prim_ai = ref_frame.get('primary_anchor_idx')
    prim_apts = anchors_pts[prim_ai] if (prim_ai is not None and 0 <= prim_ai < len(anchors_pts)) else None
    prim_albl = anchors_meta[prim_ai]['label'] if (prim_ai is not None and 0 <= prim_ai < len(anchors_meta)) else ''

    wide_out = stage_call_fn(
        'fusion_bev',
        render_online_wide_rgb_context,
        fins, fpts, active_triples, info, axis, wide_p, 768, dep_cache, img_cache, prim_apts, prim_albl,
    )
    if wide_out is None:
        stage_call_fn(
            'fusion_bev',
            render_finalist_strip,
            pts_scene, cols_scene, fins, fpts, anchors_meta, ref_frame, strip3d_p,
        )
        img2_path = strip3d_p
    else:
        img2_path = wide_out

    rgb_rendered_ids: List[int] = []
    rgb_out = stage_call_fn(
        'fusion_bev',
        render_online_rgb_finalist_strip,
        fins, fpts, active_triples, info, axis, rgb_strip_p, 360, 280, dep_cache, img_cache, prim_apts,
        rendered_ids=rgb_rendered_ids,
    )

    table_txt = format_canonical_metric_table(fg, cues, ref_frame)
    prompt = build_canonical_prompt(
        desc, target_cls, table_txt, cur_fids,
        has_cropped_gallery=(rgb_out is not None),
        has_wide_rgb=(wide_out is not None),
    )
    content: List[Dict[str, Any]] = [
        {'type': 'image', 'image': bev_p},
        {'type': 'image', 'image': img2_path},
    ]
    if rgb_out is not None:
        content.append({'type': 'image', 'image': rgb_out})
    content.append({'type': 'text', 'text': prompt})

    return {
        'content': content,
        'bev_path': bev_p,
        'img2_path': img2_path,
        'rgb_strip_path': rgb_out,
        'wide_rgb_used': (wide_out is not None),
        'rgb_rendered_ids': rgb_rendered_ids,
        'prompt': prompt,
        'table_txt': table_txt,
        'finalist_ids': list(cur_fids),
    }


def run_sparf_pass2_verification(
    idx: int,
    desc: str,
    target_cls: str,
    pts_scene: np.ndarray,
    cols_scene: np.ndarray,
    loci: Sequence[Dict[str, Any]],
    fg: Dict[str, Any],
    ref_frame: Dict[str, Any],
    anchors_meta: Sequence[Dict[str, Any]],
    anchors_pts: Sequence[np.ndarray],
    active_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    out_img_dir: str,
    client: Any,
    p1_pick: int,
    p1_parsed: Dict[str, Any],
    pass2_mode: str = 'binary_v1',
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Image.Image]] = None,
    stage_call_fn: Callable = _noop_stage,
) -> Tuple[Optional[Dict[str, Any]], Optional[int], str]:
    """Run conditional Pass-2 binary verification with strict provenance & blank-panel guard (B5)."""
    fids = fg['finalist_ids']
    if pass2_mode == 'off' or len(fids) < 2:
        return None, None, 'none'

    raw_ru = p1_parsed.get('runner_up')
    if raw_ru is not None and int(raw_ru) in fids and int(raw_ru) != int(p1_pick):
        ru = int(raw_ru)
        ru_source = 'vlm'
    else:
        ru = next((int(c) for c in fids if int(c) != int(p1_pick)), None)
        ru_source = 'fg_fallback' if ru is not None else 'none'

    need_p2 = (
        ru is not None
        and (
            p1_parsed.get('confidence', 'medium') != 'high'
            or float(fg.get('margin_top1_top2', 0.0)) < 0.45
            or int(p1_pick) != int(fids[0])
        )
    )
    if not need_p2:
        return None, ru, ru_source

    fin_a = fg['per_candidate'][int(p1_pick)]
    fin_b = fg['per_candidate'][int(ru)]
    pts_a = loci[int(p1_pick) - 1]['pts_aligned']
    pts_b = loci[int(ru) - 1]['pts_aligned']
    prim_ai = ref_frame.get('primary_anchor_idx')
    prim_apts = anchors_pts[prim_ai] if (prim_ai is not None and 0 <= prim_ai < len(anchors_pts)) else None

    os.makedirs(out_img_dir, exist_ok=True)
    pair_bev_p = os.path.join(out_img_dir, f'sparf_q{int(idx):03d}_pair_bev.jpg')
    stage_call_fn(
        'fusion_bev',
        render_canonical_bev,
        pts_scene, cols_scene, [fin_a, fin_b], anchors_meta, ref_frame, pair_bev_p, 720,
        fg['active_anchor_orig_indices'],
    )
    pair_p = os.path.join(out_img_dir, f'sparf_q{int(idx):03d}_pair_rgb.jpg')
    pair_rendered: List[int] = []
    pair_out = stage_call_fn(
        'fusion_bev',
        render_pairwise_verification_strip,
        fin_a, pts_a, fin_b, pts_b, active_triples, info, axis, pair_p, 540, 400,
        dep_cache, img_cache, prim_apts, pair_rendered,
    )
    if pair_out is None:
        return None, ru, ru_source

    pair_ids = [int(p1_pick), int(ru)]
    p2_prompt = build_pairwise_verification_prompt(desc, target_cls, fin_a, fin_b, ref_frame)
    p2_content = [
        {'type': 'image', 'image': pair_bev_p},
        {'type': 'image', 'image': pair_out},
        {'type': 'text', 'text': p2_prompt},
    ]
    p2_parsed = _call_vlm_with_thinking_fallback(client, p2_content, pair_ids, stage_call_fn=stage_call_fn)
    p2_pick = int(p2_parsed['pick']) if p2_parsed['valid'] else None
    p2_rec = {
        'pair_ids': pair_ids,
        'runner_up': int(ru),
        'runner_up_source': ru_source,
        'rendered_ids': pair_rendered,
        'pick': p2_pick,
        'valid': bool(p2_parsed['valid']),
        'flipped': bool(p2_pick is not None and p2_pick != int(p1_pick)),
        'attr_verdict': p2_parsed['attr_verdict'],
        'rel_verdict': p2_parsed['rel_verdict'],
        'parse_mode': p2_parsed['parse_mode'],
        'reason': p2_parsed['reason'],
        'pred_bbox': [float(x) for x in loci[p2_pick - 1]['bbox']] if p2_pick is not None else None,
        'pair_bev_path': pair_bev_p,
        'pair_rgb_path': pair_out,
    }
    return p2_rec, ru, ru_source


def adjudicate_sparf_from_state(
    idx: int,
    desc: str,
    target_cls: str,
    pts_scene: np.ndarray,
    cols_scene: np.ndarray,
    loci: Sequence[Dict[str, Any]],
    fg: Dict[str, Any],
    cues: Dict[str, Any],
    ref_frame: Dict[str, Any],
    anchors_meta: Sequence[Dict[str, Any]],
    anchors_pts: Sequence[np.ndarray],
    active_triples: Sequence[Tuple[str, str, np.ndarray]],
    info: Dict[str, Any],
    axis: np.ndarray,
    out_img_dir: str,
    client: Any,
    pass2_mode: str = 'binary_v1',
    dep_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    img_cache: Optional[Dict[str, Image.Image]] = None,
    tag: str = '',
    stage_call_fn: Callable = _noop_stage,
) -> Dict[str, Any]:
    """Run complete Pass-1 + conditional Pass-2 adjudication (shared by live online & CPU replay!)."""
    fids = fg['finalist_ids']
    p1_bundle = render_sparf_pass1_bundle(
        idx, desc, target_cls, pts_scene, cols_scene, loci, fg, cues, ref_frame,
        anchors_meta, anchors_pts, active_triples, info, axis, out_img_dir,
        dep_cache=dep_cache, img_cache=img_cache, tag=tag, stage_call_fn=stage_call_fn,
    )
    p1_parsed = _call_vlm_with_thinking_fallback(client, p1_bundle['content'], fids, stage_call_fn=stage_call_fn)

    status = 'ok'
    if len(fids) == 1:
        p1_pick = int(fids[0])
    elif p1_parsed['valid']:
        p1_pick = int(p1_parsed['pick'])
    else:
        p1_pick = int(fids[0])
        status = 'fallback_fg_top1'

    p2_rec: Optional[Dict[str, Any]] = None
    ru_id: Optional[int] = None
    ru_source = 'none'
    if status == 'ok':
        p2_rec, ru_id, ru_source = run_sparf_pass2_verification(
            idx, desc, target_cls, pts_scene, cols_scene, loci, fg, ref_frame,
            anchors_meta, anchors_pts, active_triples, info, axis, out_img_dir,
            client, p1_pick, p1_parsed, pass2_mode=pass2_mode,
            dep_cache=dep_cache, img_cache=img_cache, stage_call_fn=stage_call_fn,
        )

    p1_rec = {
        'pick': p1_pick,
        'runner_up': ru_id,
        'runner_up_source': ru_source,
        'confidence': p1_parsed.get('confidence', 'medium'),
        'valid': bool(p1_parsed['valid']),
        'attr_verdict': p1_parsed['attr_verdict'],
        'rel_verdict': p1_parsed['rel_verdict'],
        'parse_mode': p1_parsed['parse_mode'],
        'reason': p1_parsed['reason'],
        'pred_bbox': [float(x) for x in loci[p1_pick - 1]['bbox']],
        'rendered_ids': p1_bundle['rgb_rendered_ids'],
    }

    if p2_rec is not None and p2_rec['valid'] and p2_rec['pick'] is not None:
        chosen_id = int(p2_rec['pick'])
        final_attr = p2_rec['attr_verdict']
        final_rel = p2_rec['rel_verdict']
        final_pmode = p2_rec['parse_mode']
        final_why = f"[p2:{p1_pick}v{p2_rec['runner_up']}->{chosen_id}] " + str(p2_rec['reason'] or '')[:200]
    else:
        chosen_id = p1_pick
        final_attr = p1_rec['attr_verdict']
        final_rel = p1_rec['rel_verdict']
        final_pmode = p1_rec['parse_mode']
        final_why = p1_rec['reason']

    return {
        'status': status,
        'chosen_id': chosen_id,
        'wide_rgb_used': p1_bundle['wide_rgb_used'],
        'p1_record': p1_rec,
        'p2_record': p2_rec,
        'pass1_pick': p1_pick,
        'pass2_pick': p2_rec['pick'] if (p2_rec is not None and p2_rec['valid']) else None,
        'two_pass_used': p2_rec is not None,
        'attr_verdict': final_attr,
        'rel_verdict': final_rel,
        'parse_mode': final_pmode,
        'why': final_why,
    }


def run_single_query_sparf3d(
    idx: int,
    scene: str,
    desc: str,
    proc: Any,
    model: Any,
    client: Any,
    sc_data: Dict[str, Any],
    out_img_dir: str,
    parse_fn: Callable,
    parsed_override: Optional[Dict[str, Any]] = None,
    stage_call_fn: Callable = _noop_stage,
    k_frames: int = 24,
    anchor_frames: int = 12,
    soft_thresh: float = 0.22,
    seed_thresh: float = 0.42,
    support_thresh: float = 0.20,
    tau_fine: float = 0.55,
    top_m: int = 5,
    nms_iou: float = 0.45,
    ext_min_gain: float = 0.035,
    pass2_mode: str = 'binary_v1',
    oracle_only: bool = False,
    dump_pool_dir: str = '',
    dump_pool_only: bool = False,
    enable_pillar4: bool = True,
    k_zoom: int = 8,
    enable_winner_zoom: bool = False,
    run_id: str = '',
    sparf_code_sha256: str = '',
) -> Dict[str, Any]:
    """Execute one GT-free SPARF-3D query (Pillar I -> II -> III -> IV).

    Returns predicted bbox, all candidate bboxes (for outer-loop post-hoc oracle/IoU logging),
    separate p1_record/p2_record, and rich telemetry; NEVER receives or accesses gt_bbox!
    """
    t0 = time.time()
    info = sc_data['info']
    axis = sc_data['axis']
    all_triples = sc_data['all_triples']
    dep_cache = sc_data.setdefault('dep_cache', {})
    img_cache = sc_data.setdefault('img_cache', {})

    # 1. Per-scene submodular V* frame selection + lightweight observed surface voxel index (<0.2s CPU!)
    v_cache_key = ('sparf_v_star', int(k_frames))
    if v_cache_key not in sc_data:
        v_indices, frustum_meta = stage_call_fn(
            'fusion_bev',
            select_submodular_frustum_frames,
            all_triples, info, axis, int(k_frames), 0.25, 96, 16, 12, dep_cache,
        )
        v_triples = [all_triples[i] for i in v_indices]
        pts_v, cols_v, _ = stage_call_fn(
            'fusion_bev',
            fuse_rgbd_cloud_with_view_rays,
            v_triples, info, axis, 120000, 4, dep_cache,
        )
        surf_index = stage_call_fn(
            'vc_cluster',
            build_observed_surface_index,
            pts_v, cols_v,
        )
        sc_data[v_cache_key] = {
            'v_indices': v_indices,
            'v_triples': v_triples,
            'frustum_meta': frustum_meta,
            'pts_scene': pts_v,
            'cols_scene': cols_v,
            'surf_index': surf_index,
        }

    v_pack = sc_data[v_cache_key]
    v_indices = list(v_pack['v_indices'])
    v_triples = list(v_pack['v_triples'])
    pts_scene = v_pack['pts_scene']
    cols_scene = v_pack['cols_scene']
    surf_index = v_pack['surf_index']
    fp_cache = sc_data.setdefault('fp_cache', {})

    # 2. Query parse + calibrated non-destructive lexical hierarchy (B3: preserve intentional explicit_anchors=[])
    alt_cls = ''
    if parsed_override is not None:
        target_cls = str(parsed_override.get('target_cls') or 'object').strip().lower()
        alt_cls = str(parsed_override.get('alt_target_class') or '').strip().lower()
        anchor_classes = [str(x).strip().lower() for x in (parsed_override.get('anchors') or []) if str(x).strip()]
        if 'explicit_anchors' in parsed_override and parsed_override['explicit_anchors'] is not None:
            explicit_anchors = [str(x).strip().lower() for x in parsed_override['explicit_anchors'] if str(x).strip()]
        else:
            explicit_anchors = list(anchor_classes)
    else:
        parsed_tuple = stage_call_fn('parse_api', parse_fn, client, desc)
        target_cls, anchor_classes, explicit_anchors = parsed_tuple[:3]
        if len(parsed_tuple) >= 4:
            alt_cls = str(parsed_tuple[3] or '')

    sanitized_parse = {
        'target_cls': target_cls,
        'alt_target_class': alt_cls,
        'anchors': list(anchor_classes),
        'explicit_anchors': list(explicit_anchors),
        'description_sha256': hashlib.sha256(str(desc).encode('utf-8')).hexdigest(),
    }

    lex = build_lexical_hierarchy(target_cls, desc, alt_cls=alt_cls)
    cues = extract_spatial_cues(desc, lex['c_spec'], explicit_anchors=explicit_anchors)

    # 3. Pillar I+II (v3 Hybrid): Threshold-aware cached shared-vision SAM 3 -> Hybrid Mask-First + Part-Whole
    frame_obs, scan_meta = _scan_prompts_cached(
        proc, model, v_indices, all_triples,
        lex['primary_prompts'], lex['prompt_weights'], sc_data,
        soft_thresh=soft_thresh, stage_call_fn=stage_call_fn,
    )
    shared_vis = bool(scan_meta['shared_vision_used'])
    sv_cache_hits = int(scan_meta['shared_vision_cache_hits'])
    sv_fallbacks = int(scan_meta['shared_vision_fallbacks'])

    loci = stage_call_fn(
        'vc_cluster',
        build_hybrid_mask_part_whole_forest,
        surf_index, frame_obs, info, axis,
        lex['c_spec'], float(seed_thresh), support_thresh, tau_fine, True, fp_cache, float(ext_min_gain),
    )

    # Non-destructive synonym union ONLY if primary prompts produced 0 loci (preserve syn_obs for downstream zoom!)
    used_synonym_fallback = False
    if not loci and lex['synonyms']:
        syn_prompts = lex['synonyms'][:2]
        syn_weights = {p: 0.75 for p in syn_prompts}
        syn_obs, syn_meta = _scan_prompts_cached(
            proc, model, v_indices, all_triples,
            syn_prompts, syn_weights, sc_data,
            soft_thresh=soft_thresh, stage_call_fn=stage_call_fn,
        )
        shared_vis = shared_vis or bool(syn_meta['shared_vision_used'])
        sv_cache_hits += int(syn_meta['shared_vision_cache_hits'])
        sv_fallbacks += int(syn_meta['shared_vision_fallbacks'])
        loci_syn = stage_call_fn(
            'vc_cluster',
            build_hybrid_mask_part_whole_forest,
            surf_index, syn_obs, info, axis,
            syn_prompts[0], max(0.28, float(seed_thresh) - 0.12), support_thresh, tau_fine, True, fp_cache, float(ext_min_gain),
        )
        if loci_syn:
            loci = loci_syn
            frame_obs = syn_obs
            used_synonym_fallback = True

    # 4. Anchor lifting on strided subset of V* (fast pixel-exact VC without surface growth)
    n_anc = min(max(1, int(anchor_frames)), len(v_indices))
    anc_pos = np.round(np.linspace(0, len(v_indices) - 1, n_anc)).astype(int) if v_indices else []
    anc_frame_indices = [v_indices[int(p)] for p in anc_pos]

    scan_anchor_cls = list(explicit_anchors)
    if cues.get('arch_cues', {}).get('door') and 'door' not in scan_anchor_cls:
        scan_anchor_cls.append('door')

    anchors_meta: List[Dict[str, Any]] = []
    anchors_pts: List[np.ndarray] = []
    for acls in scan_anchor_cls[:3]:
        if not acls or acls == lex['c_spec']:
            continue
        a_obs, a_meta = _scan_prompts_cached(
            proc, model, anc_frame_indices, all_triples,
            [acls], {acls: 1.0}, sc_data,
            soft_thresh=0.35, stage_call_fn=stage_call_fn,
        )
        sv_cache_hits += int(a_meta['shared_vision_cache_hits'])
        sv_fallbacks += int(a_meta['shared_vision_fallbacks'])
        a_loci = stage_call_fn(
            'vc_cluster',
            build_hybrid_mask_part_whole_forest,
            surf_index, a_obs, info, axis,
            acls, 0.38, 0.25, 0.55, False, fp_cache, float(ext_min_gain),
        )
        for al in a_loci[:6]:
            anchors_meta.append({'label': acls, 'bbox': al['bbox']})
            anchors_pts.append(al['pts_aligned'])

    # 4.5. Pillar IV-A: Pre-VLM Sparse-Pool Anchor-Guided 8-Frame Frustum Zoom (100% GT-free)
    used_frame_indices = list(v_indices)
    zoom_frame_indices: List[int] = []
    active_frame_obs = list(frame_obs)
    active_triples = list(v_triples)
    zoom_triggered = False
    zoom_reason = ''

    def _pick_zoom_frames(center_3d: Optional[Sequence[float]], radius_m: float, exclude_ids: Sequence[int]) -> List[int]:
        z_ids: List[int] = []
        if center_3d is not None:
            z_ids = select_anchor_frustum_zoom_frames(
                all_triples, center_3d, radius_m, info, axis,
                exclude_indices=exclude_ids, k_zoom=int(k_zoom),
            )
        if not z_ids:
            excl_set = set(int(i) for i in exclude_ids)
            rem = [i for i in range(len(all_triples)) if i not in excl_set]
            if rem:
                pick_n = min(int(k_zoom), len(rem))
                pos = np.round(np.linspace(0, len(rem) - 1, pick_n)).astype(int)
                z_ids = [rem[int(p)] for p in pos]
        return z_ids

    max_loci_nf = max((int(c.get('n_frames', 1)) for c in loci), default=0)
    if enable_pillar4 and int(k_zoom) > 0 and (len(loci) == 0 or (len(loci) <= 4 and max_loci_nf <= 3)):
        zoom_center = None
        zoom_radius = 1.60
        if anchors_meta:
            zoom_center = anchors_meta[0]['bbox'][:3]
        elif loci:
            zoom_center = loci[0]['bbox'][:3]
            zoom_radius = 1.35
        z_ids = _pick_zoom_frames(zoom_center, zoom_radius, used_frame_indices)
        if z_ids:
            z_prompts = list(lex['primary_prompts'])
            z_weights = dict(lex['prompt_weights'])
            if len(loci) == 0 and lex['synonyms']:
                for sp in lex['synonyms'][:2]:
                    if sp not in z_prompts:
                        z_prompts.append(sp)
                        z_weights[sp] = 0.75
            z_obs, z_meta = _scan_prompts_cached(
                proc, model, z_ids, all_triples,
                z_prompts, z_weights, sc_data,
                soft_thresh=soft_thresh, stage_call_fn=stage_call_fn,
            )
            shared_vis = shared_vis or bool(z_meta['shared_vision_used'])
            sv_cache_hits += int(z_meta['shared_vision_cache_hits'])
            sv_fallbacks += int(z_meta['shared_vision_fallbacks'])
            zoom_frame_indices = list(z_ids)
            used_frame_indices = sorted(set(used_frame_indices) | set(z_ids))
            active_frame_obs = active_frame_obs + z_obs
            active_triples = [all_triples[i] for i in used_frame_indices]
            loci_z = stage_call_fn(
                'vc_cluster',
                build_hybrid_mask_part_whole_forest,
                surf_index, active_frame_obs, info, axis,
                lex['c_spec'], float(seed_thresh), support_thresh, tau_fine, True, fp_cache, float(ext_min_gain),
            )
            if loci_z:
                loci = loci_z
                zoom_triggered = True
                zoom_reason = 'empty_pool' if max_loci_nf == 0 else 'sparse_pool'

    T_best = active_triples[0][2] if active_triples else None

    cand_bboxes = [c['bbox'] for c in loci]
    atomic_bboxes = [c['extents']['atomic'] for c in loci if isinstance(c.get('extents'), dict) and c['extents'].get('atomic')]
    complete_bboxes = [c['extents']['complete'] for c in loci if isinstance(c.get('extents'), dict) and c['extents'].get('complete')]
    n_selected_complete = sum(1 for c in loci if isinstance(c.get('extents'), dict) and c['extents'].get('selected') == 'complete')

    if not loci:
        if dump_pool_dir:
            write_sparf_pool_v2_query(
                dump_pool_dir, idx=idx, scene=scene, desc=desc, sanitized_parse=sanitized_parse,
                lex=lex, cues=cues, base_frame_indices=v_indices, zoom_frame_indices=zoom_frame_indices,
                active_frame_indices=used_frame_indices, all_triples=all_triples, loci=[],
                anchors_meta=anchors_meta, anchors_pts=anchors_pts, pts_scene=pts_scene,
                cols_scene=cols_scene, info=info, axis=axis, ref_frame=None, fg=None,
                zoom_triggered=zoom_triggered, zoom_reason=zoom_reason,
                synonym_fallback_used=used_synonym_fallback,
                rescue_policy='frozen_pre_vlm' if dump_pool_only else 'live_falsification',
                rescue_branch=None, dep_cache=dep_cache, run_id=run_id, sparf_code_sha256=sparf_code_sha256,
            )
        return {
            'idx': int(idx), 'scene_id': str(scene), 'target_cls': lex['c_spec'],
            'alt_target_class': alt_cls,
            'status': 'no_clusters', 'arch': 'sparf3d', 'n_raw_clusters': 0, 'n_clusters': 0,
            'anchors': list(anchor_classes), 'explicit_anchors': list(explicit_anchors),
            'ranked_ids': [], 'finalists': [], 'pick': None, 'pred_bbox': None, 'candidate_bboxes': [],
            'p1_record': None, 'p2_record': None, 'pass1_pick': None, 'pass2_pick': None, 'two_pass_used': False,
            'frame_mode': cues['frame_mode'], 'shared_vision_used': shared_vis,
            'shared_vision_cache_hits': sv_cache_hits, 'shared_vision_fallbacks': sv_fallbacks,
            'synonym_fallback_used': used_synonym_fallback,
            'zoom_triggered': zoom_triggered, 'zoom_reason': zoom_reason,
            'falsification_triggered': False, 'winner_zoom_applied': False,
            'n_total_frames_scanned': len(used_frame_indices),
            'frustum_meta': v_pack['frustum_meta'], 'n_superpoints': int(surf_index.get('n_voxels', 0)),
            'elapsed_s': round(time.time() - t0, 2),
        }

    # 5. Pillar III-A: Zero-VLM Reference-Frame Disentangled 3D Spatial Factor Graph (ALL raw loci -> Top-M)
    cpts_list = [c['pts_aligned'] for c in loci]
    ref_frame = build_reference_frame(
        pts_scene, anchors_meta, anchors_pts, cues,
        clusters_pts=cpts_list, explicit_anchors=explicit_anchors, T_best=T_best, axis=axis,
    )
    fg = score_candidates_factor_graph(
        loci, cpts_list, anchors_meta, anchors_pts, pts_scene, cues, ref_frame,
        explicit_anchors=explicit_anchors, top_m=int(top_m), nms_iou=float(nms_iou),
    )
    fids = fg['finalist_ids']

    if oracle_only or dump_pool_only:
        if dump_pool_dir:
            write_sparf_pool_v2_query(
                dump_pool_dir, idx=idx, scene=scene, desc=desc, sanitized_parse=sanitized_parse,
                lex=lex, cues=cues, base_frame_indices=v_indices, zoom_frame_indices=zoom_frame_indices,
                active_frame_indices=used_frame_indices, all_triples=all_triples, loci=loci,
                anchors_meta=anchors_meta, anchors_pts=anchors_pts, pts_scene=pts_scene,
                cols_scene=cols_scene, info=info, axis=axis, ref_frame=ref_frame, fg=fg,
                zoom_triggered=zoom_triggered, zoom_reason=zoom_reason,
                synonym_fallback_used=used_synonym_fallback,
                rescue_policy='frozen_pre_vlm', rescue_branch=None, dep_cache=dep_cache,
                run_id=run_id, sparf_code_sha256=sparf_code_sha256,
            )
        pick_id = fids[0]
        win_ext = loci[pick_id - 1].get('extents') if isinstance(loci[pick_id - 1].get('extents'), dict) else {}
        return {
            'idx': int(idx), 'scene_id': str(scene), 'target_cls': lex['c_spec'],
            'alt_target_class': alt_cls,
            'status': 'ok', 'arch': 'sparf3d', 'n_raw_clusters': len(loci), 'n_clusters': len(loci),
            'anchors': list(anchor_classes), 'explicit_anchors': list(explicit_anchors),
            'ranked_ids': list(fg['ranked_ids']), 'finalists': fids, 'pick': pick_id,
            'pred_bbox': loci[pick_id - 1]['bbox'], 'winner_extents': win_ext,
            'candidate_bboxes': cand_bboxes, 'atomic_bboxes': atomic_bboxes, 'complete_bboxes': complete_bboxes,
            'n_selected_complete': int(n_selected_complete), 'frame_mode': ref_frame['mode'],
            'margin_top1_top2': fg['margin_top1_top2'], 'shared_vision_used': shared_vis,
            'shared_vision_cache_hits': sv_cache_hits, 'shared_vision_fallbacks': sv_fallbacks,
            'synonym_fallback_used': used_synonym_fallback,
            'zoom_triggered': zoom_triggered, 'zoom_reason': zoom_reason,
            'falsification_triggered': False, 'winner_zoom_applied': False,
            'p1_record': None, 'p2_record': None, 'pass1_pick': pick_id, 'pass2_pick': None, 'two_pass_used': False,
            'n_total_frames_scanned': len(used_frame_indices),
            'frustum_meta': v_pack['frustum_meta'], 'n_superpoints': int(surf_index.get('n_voxels', 0)),
            'elapsed_s': round(time.time() - t0, 2),
        }

    # Snapshot pre-VLM pool state so live dump can preserve both initial pool and any post-VLM rescue branch (B2)
    init_loci = list(loci)
    init_used_frames = list(used_frame_indices)
    init_ref_frame = ref_frame
    init_fg = fg

    # 6. Pillar III-B/C: Pass-1 Adjudication via shared helper
    p1_bundle = render_sparf_pass1_bundle(
        idx, desc, lex['c_spec'], pts_scene, cols_scene, loci, fg, cues, ref_frame,
        anchors_meta, anchors_pts, active_triples, info, axis, out_img_dir,
        dep_cache=dep_cache, img_cache=img_cache, tag='', stage_call_fn=stage_call_fn,
    )
    p1_parsed = _call_vlm_with_thinking_fallback(client, p1_bundle['content'], fids, stage_call_fn=stage_call_fn)
    wide_rgb_used = bool(p1_bundle['wide_rgb_used'])

    # 7. Pillar IV-C: Post-VLM Falsification-Gated Closed-Loop Rescue (strictly <= 1 round!)
    falsification_triggered = False
    rescue_branch_payload: Optional[Dict[str, Any]] = None
    is_falsified = (
        p1_parsed.get('attr_verdict') == 'mismatch'
        or p1_parsed.get('rel_verdict') == 'mismatch'
        or (len(fids) == 1 and ('uncertain' in (p1_parsed.get('attr_verdict'), p1_parsed.get('rel_verdict'))))
    )
    if enable_pillar4 and (not zoom_triggered) and is_falsified and int(k_zoom) > 0:
        f_center = anchors_meta[0]['bbox'][:3] if anchors_meta else loci[fids[0] - 1]['bbox'][:3]
        z_ids_f = _pick_zoom_frames(f_center, 1.80, used_frame_indices)
        f_prompts = list(lex['primary_prompts'])
        f_weights = dict(lex['prompt_weights'])
        for sp in lex['synonyms'][:2]:
            if sp not in f_prompts:
                f_prompts.append(sp)
                f_weights[sp] = 0.78
        if z_ids_f or len(f_prompts) > len(lex['primary_prompts']):
            if z_ids_f:
                z_obs_f, z_meta_f = _scan_prompts_cached(
                    proc, model, z_ids_f, all_triples,
                    f_prompts, f_weights, sc_data,
                    soft_thresh=soft_thresh, stage_call_fn=stage_call_fn,
                )
                shared_vis = shared_vis or bool(z_meta_f['shared_vision_used'])
                sv_cache_hits += int(z_meta_f['shared_vision_cache_hits'])
                sv_fallbacks += int(z_meta_f['shared_vision_fallbacks'])
                used_frame_indices = sorted(set(used_frame_indices) | set(z_ids_f))
                active_frame_obs = active_frame_obs + z_obs_f
                active_triples = [all_triples[i] for i in used_frame_indices]
            elif len(f_prompts) > len(lex['primary_prompts']):
                syn_obs_f, syn_meta_f = _scan_prompts_cached(
                    proc, model, used_frame_indices, all_triples,
                    f_prompts, f_weights, sc_data,
                    soft_thresh=soft_thresh, stage_call_fn=stage_call_fn,
                )
                sv_cache_hits += int(syn_meta_f['shared_vision_cache_hits'])
                sv_fallbacks += int(syn_meta_f['shared_vision_fallbacks'])
                active_frame_obs = syn_obs_f

            loci_f = stage_call_fn(
                'vc_cluster',
                build_hybrid_mask_part_whole_forest,
                surf_index, active_frame_obs, info, axis,
                lex['c_spec'], max(0.32, float(seed_thresh) - 0.06), support_thresh, tau_fine, True, fp_cache, float(ext_min_gain),
            )
            if loci_f:
                falsification_triggered = True
                zoom_triggered = True
                zoom_reason = 'post_vlm_falsification'
                loci = loci_f
                cand_bboxes = [c['bbox'] for c in loci]
                atomic_bboxes = [c['extents']['atomic'] for c in loci if isinstance(c.get('extents'), dict) and c['extents'].get('atomic')]
                complete_bboxes = [c['extents']['complete'] for c in loci if isinstance(c.get('extents'), dict) and c['extents'].get('complete')]
                n_selected_complete = sum(1 for c in loci if isinstance(c.get('extents'), dict) and c['extents'].get('selected') == 'complete')
                cpts_list = [c['pts_aligned'] for c in loci]
                ref_frame = build_reference_frame(
                    pts_scene, anchors_meta, anchors_pts, cues,
                    clusters_pts=cpts_list, explicit_anchors=explicit_anchors, T_best=T_best, axis=axis,
                )
                fg = score_candidates_factor_graph(
                    loci, cpts_list, anchors_meta, anchors_pts, pts_scene, cues, ref_frame,
                    explicit_anchors=explicit_anchors, top_m=int(top_m), nms_iou=float(nms_iou),
                )
                fids = fg['finalist_ids']
                rescue_branch_payload = {
                    'active_frame_indices': list(used_frame_indices),
                    'loci': list(loci),
                    'ref_frame': ref_frame,
                    'fg': fg,
                    'trigger_reason': 'post_vlm_falsification',
                }
                p1_bundle = render_sparf_pass1_bundle(
                    idx, desc, lex['c_spec'], pts_scene, cols_scene, loci, fg, cues, ref_frame,
                    anchors_meta, anchors_pts, active_triples, info, axis, out_img_dir,
                    dep_cache=dep_cache, img_cache=img_cache, tag='r2', stage_call_fn=stage_call_fn,
                )
                p1_parsed = _call_vlm_with_thinking_fallback(client, p1_bundle['content'], fids, stage_call_fn=stage_call_fn)
                wide_rgb_used = bool(p1_bundle['wide_rgb_used'])

    if dump_pool_dir:
        write_sparf_pool_v2_query(
            dump_pool_dir, idx=idx, scene=scene, desc=desc, sanitized_parse=sanitized_parse,
            lex=lex, cues=cues, base_frame_indices=v_indices, zoom_frame_indices=zoom_frame_indices,
            active_frame_indices=init_used_frames, all_triples=all_triples, loci=init_loci,
            anchors_meta=anchors_meta, anchors_pts=anchors_pts, pts_scene=pts_scene,
            cols_scene=cols_scene, info=info, axis=axis, ref_frame=init_ref_frame, fg=init_fg,
            zoom_triggered=zoom_triggered, zoom_reason=zoom_reason,
            synonym_fallback_used=used_synonym_fallback,
            rescue_policy='live_falsification', rescue_branch=rescue_branch_payload,
            dep_cache=dep_cache, run_id=run_id, sparf_code_sha256=sparf_code_sha256,
        )

    status = 'ok'
    if len(fids) == 1:
        p1_pick = int(fids[0])
    elif p1_parsed['valid']:
        p1_pick = int(p1_parsed['pick'])
    else:
        p1_pick = int(fids[0])
        status = 'fallback_fg_top1'

    # 7.5. Pillar III-C2: Conditional Pass-2 Binary Verification via shared helper (B5)
    p2_rec: Optional[Dict[str, Any]] = None
    ru_id: Optional[int] = None
    ru_source = 'none'
    if status == 'ok':
        p2_rec, ru_id, ru_source = run_sparf_pass2_verification(
            idx, desc, lex['c_spec'], pts_scene, cols_scene, loci, fg, ref_frame,
            anchors_meta, anchors_pts, active_triples, info, axis, out_img_dir,
            client, p1_pick, p1_parsed, pass2_mode=pass2_mode,
            dep_cache=dep_cache, img_cache=img_cache, stage_call_fn=stage_call_fn,
        )

    p1_rec = {
        'pick': p1_pick,
        'runner_up': ru_id,
        'runner_up_source': ru_source,
        'confidence': p1_parsed.get('confidence', 'medium'),
        'valid': bool(p1_parsed['valid']),
        'attr_verdict': p1_parsed['attr_verdict'],
        'rel_verdict': p1_parsed['rel_verdict'],
        'parse_mode': p1_parsed['parse_mode'],
        'reason': p1_parsed['reason'],
        'pred_bbox': [float(x) for x in loci[p1_pick - 1]['bbox']],
        'rendered_ids': p1_bundle['rgb_rendered_ids'],
    }

    if p2_rec is not None and p2_rec['valid'] and p2_rec['pick'] is not None:
        chosen_id = int(p2_rec['pick'])
        final_attr = p2_rec['attr_verdict']
        final_rel = p2_rec['rel_verdict']
        final_pmode = p2_rec['parse_mode']
        final_why = f"[p2:{p1_pick}v{p2_rec['runner_up']}->{chosen_id}] " + str(p2_rec['reason'] or '')[:200]
    else:
        chosen_id = p1_pick
        final_attr = p1_rec['attr_verdict']
        final_rel = p1_rec['rel_verdict']
        final_pmode = p1_rec['parse_mode']
        final_why = p1_rec['reason']

    win_locus = loci[chosen_id - 1]
    pred_bbox_pre_zoom = [float(x) for x in win_locus['bbox']]
    final_pred_bbox = list(pred_bbox_pre_zoom)
    winner_zoom_meta: Dict[str, Any] = {'n_zoom_frames': 0, 'accepted_masks': 0, 'applied': False, 'vol_ratio': 1.0}

    # 8. Pillar IV-D (Disabled by default; opt-in only for controlled ablations)
    ext_dict = win_locus.get('extents') if isinstance(win_locus.get('extents'), dict) else {}
    ext_iou = (
        _iou_3d(ext_dict['atomic'], ext_dict['complete'])
        if (ext_dict.get('atomic') and ext_dict.get('complete')) else 1.0
    )
    if enable_pillar4 and enable_winner_zoom and int(k_zoom) > 0 and (int(win_locus.get('n_frames', 1)) <= 5 or ext_iou < 0.88):
        wb = np.asarray(win_locus['bbox'], dtype=np.float64)
        w_rad = max(0.55, 0.70 * float(np.max(wb[3:])))
        wz_ids = select_anchor_frustum_zoom_frames(
            all_triples, wb[:3], w_rad, info, axis,
            exclude_indices=used_frame_indices, k_zoom=int(k_zoom),
        )
        if wz_ids:
            wz_obs, wz_meta = _scan_prompts_cached(
                proc, model, wz_ids, all_triples,
                lex['primary_prompts'], lex['prompt_weights'], sc_data,
                soft_thresh=0.32, stage_call_fn=stage_call_fn,
            )
            shared_vis = shared_vis or bool(wz_meta['shared_vision_used'])
            sv_cache_hits += int(wz_meta['shared_vision_cache_hits'])
            sv_fallbacks += int(wz_meta['shared_vision_fallbacks'])
            used_frame_indices = sorted(set(used_frame_indices) | set(wz_ids))
            rivals = [loci[j] for j in range(len(loci)) if j != (chosen_id - 1)]
            final_pred_bbox, _, winner_zoom_meta = stage_call_fn(
                'core_refine',
                refine_winner_with_zoom_observations,
                win_locus, rivals, wz_obs, info, axis, 0.35, fp_cache,
            )

    return {
        'idx': int(idx),
        'scene_id': str(scene),
        'target_cls': lex['c_spec'],
        'alt_target_class': alt_cls,
        'status': status,
        'arch': 'sparf3d',
        'anchors': list(anchor_classes),
        'explicit_anchors': list(explicit_anchors),
        'n_raw_clusters': len(loci),
        'n_clusters': len(loci),
        'ranked_ids': list(fg['ranked_ids']),
        'nms_suppressed_ids': list(fg.get('nms_suppressed_ids') or []),
        'finalists': fids,
        'pick': chosen_id,
        'pass1_pick': p1_pick,
        'pass2_pick': p2_rec['pick'] if (p2_rec is not None and p2_rec['valid']) else None,
        'two_pass_used': p2_rec is not None,
        'p1_record': p1_rec,
        'p2_record': p2_rec,
        'pred_bbox': final_pred_bbox,
        'pred_bbox_pre_zoom': pred_bbox_pre_zoom,
        'winner_extents': ext_dict,
        'candidate_bboxes': cand_bboxes,
        'atomic_bboxes': atomic_bboxes,
        'complete_bboxes': complete_bboxes,
        'n_selected_complete': int(n_selected_complete),
        'extent_selected': ext_dict.get('selected', 'atomic'),
        'frame_mode': ref_frame['mode'],
        'wide_rgb_used': bool(wide_rgb_used),
        'attr_verdict': final_attr,
        'rel_verdict': final_rel,
        'parse_mode': final_pmode,
        'why': final_why,
        'margin_top1_top2': fg['margin_top1_top2'],
        'shared_vision_used': shared_vis,
        'shared_vision_cache_hits': sv_cache_hits,
        'shared_vision_fallbacks': sv_fallbacks,
        'synonym_fallback_used': used_synonym_fallback,
        'zoom_triggered': bool(zoom_triggered),
        'zoom_reason': zoom_reason,
        'falsification_triggered': bool(falsification_triggered),
        'winner_zoom_applied': bool(winner_zoom_meta.get('applied', False)),
        'winner_zoom_meta': winner_zoom_meta,
        'refine_applied': bool(winner_zoom_meta.get('applied', False)),
        'n_total_frames_scanned': len(used_frame_indices),
        'frustum_meta': v_pack['frustum_meta'],
        'n_superpoints': int(surf_index.get('n_voxels', 0)),
        'elapsed_s': round(time.time() - t0, 2),
    }
