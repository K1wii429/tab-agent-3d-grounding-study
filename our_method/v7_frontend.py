# -*- coding: utf-8 -*-
"""E2E-v7 Unified Single-Pipeline Pure-CPU Frontend Modules (V7-1, V7-2, V7-3).

Implements the exact post-D0..D3 + CODEX_REVIEW_e2e_v7_unified.md verified design:
  - V7-1 (`filter_soft_tier_novel_clusters`): Unified >=soft_thresh novel cluster filter
    against primary >=thresh clusters using strict 3D IoU < 0.35 (preserving nested
    smaller objects and cross-frame 0.48+0.32 straddlers), gated by multi-frame/score
    acceptance and capped monotonically.
  - V7-2 (`select_v7_m2_expansion_frames`): Multi-anchor round-robin anchor-frustum
    zoom frame selection (reusing `select_anchor_frustum_zoom_frames`) with strictly
    disjoint indices and `select_complementary_expansion_frames` fallback.
  - V7-3 (`rank_clusters_v7_factor_graph`, `select_monotonic_v7`): Query-aware
    Spatial Factor-Graph Top-14 dense-room selector (`len(base) > max_clusters`),
    preserving full `anchor_clusters_by_cls` (including `ROOM_ENTRY` door), zero-
    regression `_rob_key` fallback on pure-appearance queries, bounded MMR slots,
    and guaranteed `landmark_score` population without mutating input dicts.
"""
from __future__ import annotations

import hashlib
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from our_method.sparf_factor_graph import (
    build_reference_frame,
    extract_spatial_cues,
    score_candidates_factor_graph,
)
from our_method.sparf_frustum import select_anchor_frustum_zoom_frames
from our_method.view_consensus import (
    _aabb_eff_dist,
    _bbox_iou_3d,
    _rob_key,
    rank_clusters_monotonic_augment,
    select_complementary_expansion_frames,
)


def compute_v7_code_sha256(cloud_dir: str, tab_dir: str = '', method_dir: Optional[str] = None) -> str:
    """Deterministic LF-normalized SHA-256 over all E2E-v7 core source files."""
    if not method_dir:
        method_dir = os.path.dirname(os.path.abspath(__file__))
    files = [
        ('e2e_harness_eval.py', os.path.join(cloud_dir, 'e2e_harness_eval.py')),
        ('v7_frontend.py', os.path.join(method_dir, 'v7_frontend.py')),
        ('view_consensus.py', os.path.join(method_dir, 'view_consensus.py')),
        ('sparf_frustum.py', os.path.join(method_dir, 'sparf_frustum.py')),
        ('sparf_factor_graph.py', os.path.join(method_dir, 'sparf_factor_graph.py')),
    ]
    h = hashlib.sha256()
    for label, path in files:
        h.update(label.encode('utf-8'))
        if os.path.isfile(path):
            with open(path, 'rb') as f:
                h.update(f.read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


def filter_soft_tier_novel_clusters(
    primary_clusters: Sequence[Dict[str, Any]],
    unified_soft_clusters: Sequence[Dict[str, Any]],
    iou_thresh: float = 0.35,
    min_frames: int = 2,
    mv_min_score: float = 0.28,
    sv_min_score: float = 0.38,
    max_add: int = 3,
) -> List[Dict[str, Any]]:
    """Extract strictly novel soft-tier clusters (IoU < iou_thresh vs all primary clusters).

    Does NOT reject nested clusters whose center lies inside a larger primary box, so
    smaller objects inside over-merged primary boxes and 2-frame upgrades over partial
    primary boxes remain rescuable. Never mutates input dicts.
    """
    if not unified_soft_clusters or int(max_add) <= 0:
        return []
    prim_boxes = [c['bbox'] for c in (primary_clusters or []) if c.get('bbox') is not None]
    accepted: List[Dict[str, Any]] = []
    for cand in unified_soft_clusters:
        bb = cand.get('bbox')
        if bb is None or len(bb) != 6:
            continue
        nf = int(cand.get('n_frames', 1))
        sc = float(cand.get('mean_score', 0.0))
        mv_ok = (nf >= int(min_frames)) and (sc >= float(mv_min_score))
        sv_ok = (sc >= float(sv_min_score))
        if not (mv_ok or sv_ok):
            continue
        if any(_bbox_iou_3d(bb, pb) >= float(iou_thresh) for pb in prim_boxes):
            continue
        c_copy = dict(cand)
        c_copy['is_soft_tier'] = True
        c_copy['source_tier'] = 'soft_tier'
        accepted.append(c_copy)

    # Prefer multi-frame high-score clusters, deduplicating among soft candidates too
    accepted.sort(key=_rob_key, reverse=True)
    deduped: List[Dict[str, Any]] = []
    for cand in accepted:
        if any(_bbox_iou_3d(cand['bbox'], k['bbox']) >= float(iou_thresh) for k in deduped):
            continue
        deduped.append(cand)
        if len(deduped) >= int(max_add):
            break
    return deduped


def select_v7_m2_expansion_frames(
    all_triples: Sequence[Tuple[str, str, np.ndarray]],
    fine_idx: Sequence[int],
    anchor_clusters_by_cls: Optional[Dict[str, Sequence[Dict[str, Any]]]],
    explicit_anchors: Sequence[str],
    info: Dict[str, Any],
    axis: np.ndarray,
    k_zoom: int = 8,
    zoom_radius: float = 2.5,
    k_total_extra: int = 12,
) -> Tuple[List[int], Dict[str, Any]]:
    """Select M2 expansion frames: round-robin anchor-frustum zoom + pose-diversity fallback.

    Returns (extra_indices, meta) where extra_indices are strictly disjoint from fine_idx.
    """
    k_tot = max(0, int(k_total_extra))
    if k_tot <= 0 or not all_triples:
        return [], {'n_zoom': 0, 'n_pose': 0, 'n_anchor_centers': 0}

    used_idx = set(int(i) for i in fine_idx)
    anc_map = anchor_clusters_by_cls or {}

    # Extract up to 3 explicit anchor 3D centers ordered by explicit_anchors priority
    centers: List[np.ndarray] = []
    exp_list = [str(a) for a in (explicit_anchors or []) if anc_map.get(a)]
    if len(exp_list) == 1:
        ordered_c = sorted(anc_map[exp_list[0]], key=_rob_key, reverse=True)
        for ac in ordered_c[:2]:
            if ac.get('bbox') is not None and len(ac['bbox']) == 6:
                centers.append(np.asarray(ac['bbox'][:3], dtype=np.float64))
    else:
        for acls in exp_list[:3]:
            ordered_c = sorted(anc_map[acls], key=_rob_key, reverse=True)
            if ordered_c and ordered_c[0].get('bbox') is not None and len(ordered_c[0]['bbox']) == 6:
                centers.append(np.asarray(ordered_c[0]['bbox'][:3], dtype=np.float64))

    # Sanitize info colorToDepthExtrinsics so (4,4) ndarray works with sparf_frustum.py
    info_safe = dict(info or {})
    c2d = info_safe.get('colorToDepthExtrinsics')
    if c2d is not None:
        arr_c2d = np.asarray(c2d, dtype=np.float64).reshape(-1)
        if arr_c2d.size == 16:
            info_safe['colorToDepthExtrinsics'] = arr_c2d.tolist()

    zoom_picked: List[int] = []
    zoom_budget = min(max(0, int(k_zoom)), k_tot)
    if centers and zoom_budget > 0:
        n_c = len(centers)
        base_q, rem_q = divmod(zoom_budget, n_c)
        for ci, ctr in enumerate(centers):
            q_i = base_q + (1 if ci < rem_q else 0)
            if q_i <= 0:
                continue
            z_ids = select_anchor_frustum_zoom_frames(
                all_triples,
                search_center=ctr,
                search_radius=float(zoom_radius),
                info=info_safe,
                axis=axis,
                exclude_indices=sorted(used_idx),
                k_zoom=q_i,
            )
            for zid in z_ids:
                zi = int(zid)
                if zi not in used_idx:
                    used_idx.add(zi)
                    zoom_picked.append(zi)

    pose_picked: List[int] = []
    rem_extra = k_tot - len(zoom_picked)
    if rem_extra > 0 and len(all_triples) > len(used_idx):
        p_ids = select_complementary_expansion_frames(
            all_triples, sorted(used_idx), axis, k_extra=rem_extra,
        )
        for pid in p_ids:
            pi = int(pid)
            if pi not in used_idx:
                used_idx.add(pi)
                pose_picked.append(pi)

    combined = sorted(zoom_picked + pose_picked)
    return combined, {
        'n_zoom': len(zoom_picked),
        'n_pose': len(pose_picked),
        'n_anchor_centers': len(centers),
    }


def _compute_landmark_scores(
    clusters: Sequence[Dict[str, Any]],
    anchor_clusters_by_cls: Optional[Dict[str, Sequence[Dict[str, Any]]]],
    explicit_anchors: Sequence[str],
    dist_sigma: float = 1.5,
) -> List[float]:
    """Compute exact v6.3-compatible landmark proximity scores for shortlist padding (line 2297)."""
    anc_map = anchor_clusters_by_cls or {}
    groups = [anc_map[a] for a in (explicit_anchors or []) if anc_map.get(a)]
    if not groups:
        return [0.0 for _ in clusters]
    sig = max(float(dist_sigma), 1e-3)
    out: List[float] = []
    for c in clusters:
        bb = c.get('bbox')
        if bb is None:
            out.append(0.0)
            continue
        proxs = [
            math.exp(-min(_aabb_eff_dist(bb, a['bbox']) for a in alist) / sig)
            for alist in groups
        ]
        out.append(float(np.mean(proxs)))
    return out


def rank_clusters_v7_factor_graph(
    base_clusters: Sequence[Dict[str, Any]],
    anchor_clusters_by_cls: Optional[Dict[str, Sequence[Dict[str, Any]]]],
    explicit_anchors: Sequence[str],
    description: str,
    target_cls: str,
    pts_scene: Optional[np.ndarray],
    axis: Optional[np.ndarray] = None,
    max_clusters: int = 14,
    base_keep: int = 6,
    landmark_weight: float = 0.75,
    dist_sigma: float = 1.5,
    landmark_slots: int = 2,
    mmr_slots: int = 2,
    mmr_lambda: float = 0.10,
    nms_iou: float = 0.45,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Query-aware Spatial Factor-Graph Top-14 selector for dense rooms (len(base) > max_clusters).

    Guarantees:
      1. If len(base_clusters) <= max_clusters: preserves ALL clusters with landmark_score attached.
      2. If dense (> max_clusters) and pure appearance (no active anchors/spatial/arch/ordinal cues):
         falls back strictly to `_rob_key` Top-max_clusters (zero regression vs v6.3).
      3. If dense with spatial signal: locks top `base_keep` by `_rob_key`, fills middle slots by
         Factor-Graph score (NMS-preferred), and final `mmr_slots` by bounded spatial-diversity MMR.
      4. Never mutates input dicts; always attaches `landmark_score`, `robust_score`, `fg_score`.
    """
    n = len(base_clusters)
    cap = int(max_clusters) if (max_clusters is not None and int(max_clusters) > 0) else n
    if n == 0:
        return [], {'fg_used': False, 'reason': 'empty', 'has_spatial_signal': False}

    lm_scores = _compute_landmark_scores(base_clusters, anchor_clusters_by_cls, explicit_anchors, dist_sigma=dist_sigma)
    max_nf = max(1, max(int(c.get('n_frames', 1)) for c in base_clusters))

    def _rob_score_val(c: Dict[str, Any]) -> float:
        nf = int(c.get('n_frames', 1))
        conf = float(np.clip(c.get('mean_score', 0.5), 0.0, 1.0))
        r_f = math.log1p(nf) / math.log1p(max_nf)
        return (1.0 if nf >= 2 else 0.45) * (0.60 * r_f + 0.40 * conf)

    if n <= cap:
        exp_map = {a: anchor_clusters_by_cls[a] for a in (explicit_anchors or []) if (anchor_clusters_by_cls or {}).get(a)}
        ranked = rank_clusters_monotonic_augment(
            list(base_clusters),
            anchor_clusters_by_cls=exp_map if exp_map else None,
            base_keep=min(cap, len(base_clusters)),
            max_clusters=cap,
            landmark_weight=landmark_weight,
            dist_sigma=dist_sigma,
        )
        return ranked, {'fg_used': False, 'reason': 'within_cap', 'has_spatial_signal': False}

    # Build full anchor schema (all anchor_clusters_by_cls, preserving 'door' for ROOM_ENTRY!)
    anchors_meta: List[Dict[str, Any]] = []
    anchors_pts: List[np.ndarray] = []
    for acls, alist in (anchor_clusters_by_cls or {}).items():
        for ac in (alist or []):
            if ac.get('bbox') is None or len(ac['bbox']) != 6:
                continue
            anchors_meta.append({'label': str(acls), 'bbox': [float(x) for x in ac['bbox']]})
            apts = ac.get('pts_aligned')
            anchors_pts.append(
                np.asarray(apts, dtype=np.float32) if (apts is not None and len(apts) > 0)
                else np.zeros((0, 3), dtype=np.float32)
            )

    clusters_pts = [
        np.asarray(c['pts_aligned'], dtype=np.float32) if (c.get('pts_aligned') is not None and len(c['pts_aligned']) > 0)
        else np.zeros((0, 3), dtype=np.float32)
        for c in base_clusters
    ]
    pts_sc = np.asarray(pts_scene, dtype=np.float32) if (pts_scene is not None and len(pts_scene) > 0) else np.zeros((0, 3), dtype=np.float32)

    cues = extract_spatial_cues(description, target_cls=target_cls, explicit_anchors=list(explicit_anchors or []))
    ref_frame = build_reference_frame(
        pts_sc, anchors_meta, anchors_pts, cues,
        clusters_pts=clusters_pts, explicit_anchors=list(explicit_anchors or []),
        T_best=None, axis=axis,
    )
    fg_res = score_candidates_factor_graph(
        list(base_clusters), clusters_pts, anchors_meta, anchors_pts, pts_sc,
        cues, ref_frame, explicit_anchors=list(explicit_anchors or []),
        top_m=cap, nms_iou=float(nms_iou),
    )

    has_spatial_signal = (
        int(fg_res.get('active_anchor_count', 0)) > 0
        or any(bool(v) for v in (cues.get('arch_cues') or {}).values())
        or bool(cues.get('dir_predicates'))
        or ((cues.get('ordinal') or {}).get('rank') is not None)
    )

    per_cand = fg_res.get('per_candidate') or {}
    fg_scores = [float((per_cand.get(i + 1) or {}).get('score', 0.0)) for i in range(n)]
    fg_order_1based = list(fg_res.get('ranked_ids') or [])
    fg_rank_map = {int(cid) - 1: rk + 1 for rk, cid in enumerate(fg_order_1based)}

    # Pure-appearance guard: zero reshuffling vs v6.3 _rob_key when no spatial cues exist
    if not has_spatial_signal:
        by_rob = sorted(range(n), key=lambda i: _rob_key(base_clusters[i]), reverse=True)[:cap]
        out: List[Dict[str, Any]] = []
        for i in by_rob:
            c_copy = dict(base_clusters[i])
            c_copy['landmark_score'] = float(lm_scores[i])
            c_copy['robust_score'] = float(_rob_score_val(base_clusters[i]))
            c_copy['fg_score'] = float(fg_scores[i])
            c_copy['fg_rank'] = int(fg_rank_map.get(i, n))
            out.append(c_copy)
        return out, {
            'fg_used': False,
            'reason': 'appearance_only_fallback',
            'has_spatial_signal': False,
            'ref_mode': ref_frame.get('mode', ''),
        }

    # Spatially grounded dense room:
    # 1) Lock top `base_keep` by _rob_key (multi-view safety floor)
    n_lock = min(max(0, int(base_keep)), cap)
    by_rob = sorted(range(n), key=lambda i: _rob_key(base_clusters[i]), reverse=True)
    picked_idx: List[int] = list(by_rob[:n_lock])
    picked_set = set(picked_idx)

    # 1b) V7.1 safeguard: lock up to `landmark_slots` highest pure-landmark-proximity clusters
    #     (protects v6.3 explicit-anchor hits like idx=93 in 50-chair rooms!)
    n_lm_lock = 0
    if int(landmark_slots) > 0 and max(lm_scores, default=0.0) > 0.0 and len(picked_idx) < cap:
        lm_cands = [i for i in range(n) if i not in picked_set]
        lm_cands.sort(key=lambda i: (lm_scores[i], fg_scores[i], _rob_key(base_clusters[i])), reverse=True)
        for i in lm_cands:
            if n_lm_lock >= int(landmark_slots) or len(picked_idx) >= cap:
                break
            if float(nms_iou) > 0.0 and any(_bbox_iou_3d(base_clusters[i]['bbox'], base_clusters[p]['bbox']) >= float(nms_iou) for p in picked_idx):
                continue
            picked_idx.append(i)
            picked_set.add(i)
            n_lm_lock += 1

    # 2) Fill middle slots by FG score (preferring NMS-distinct boxes first)
    n_mmr = min(max(0, int(mmr_slots)), max(0, cap - len(picked_idx)))
    fg_target_len = cap - n_mmr
    rem_all = [i for i in range(n) if i not in picked_set]
    rem_all.sort(key=lambda i: (fg_scores[i], _rob_key(base_clusters[i])), reverse=True)

    nms_deferred: List[int] = []
    for i in rem_all:
        if len(picked_idx) >= fg_target_len:
            break
        bb_i = base_clusters[i]['bbox']
        if float(nms_iou) > 0.0 and any(_bbox_iou_3d(bb_i, base_clusters[p]['bbox']) >= float(nms_iou) for p in picked_idx):
            nms_deferred.append(i)
            continue
        picked_idx.append(i)
        picked_set.add(i)

    # 3) Fill final `n_mmr` slots via bounded spatial-diversity MMR (preferring n_frames >= 2)
    rem_mmr = [i for i in rem_all if i not in picked_set and i not in nms_deferred]
    while len(picked_idx) < cap and rem_mmr:
        mv_pool = [i for i in rem_mmr if int(base_clusters[i].get('n_frames', 1)) >= 2]
        cand_pool = mv_pool if mv_pool else rem_mmr
        picked_xy = np.array([base_clusters[p]['bbox'][:2] for p in picked_idx], dtype=np.float64)
        best_i = cand_pool[0]
        best_val = -1e18
        for i in cand_pool:
            cxy = np.asarray(base_clusters[i]['bbox'][:2], dtype=np.float64)
            min_d = float(np.min(np.linalg.norm(picked_xy - cxy[None, :], axis=1)))
            div_bonus = float(mmr_lambda) * min(1.0, min_d / 3.0)
            val = fg_scores[i] + div_bonus
            if val > best_val:
                best_val = val
                best_i = i
        picked_idx.append(best_i)
        picked_set.add(best_i)
        rem_mmr.remove(best_i)

    # Backfill from NMS-deferred if still short of cap
    for i in nms_deferred:
        if len(picked_idx) >= cap:
            break
        if i not in picked_set:
            picked_idx.append(i)
            picked_set.add(i)

    out_clusters: List[Dict[str, Any]] = []
    for i in picked_idx[:cap]:
        c_copy = dict(base_clusters[i])
        c_copy['landmark_score'] = float(lm_scores[i])
        c_copy['robust_score'] = float(_rob_score_val(base_clusters[i]))
        c_copy['fg_score'] = float(fg_scores[i])
        c_copy['fg_rank'] = int(fg_rank_map.get(i, n))
        out_clusters.append(c_copy)

    return out_clusters, {
        'fg_used': True,
        'reason': 'dense_fg_top14',
        'has_spatial_signal': True,
        'ref_mode': ref_frame.get('mode', ''),
        'active_anchor_count': int(fg_res.get('active_anchor_count', 0)),
        'n_locked_rob': n_lock,
        'n_locked_lm': n_lm_lock,
        'n_mmr_slots': n_mmr,
    }


def select_monotonic_v7(
    base_clusters: Sequence[Dict[str, Any]],
    soft_novel_clusters: Sequence[Dict[str, Any]],
    m2_novel_clusters: Sequence[Dict[str, Any]],
    anchor_clusters_by_cls: Optional[Dict[str, Sequence[Dict[str, Any]]]],
    explicit_anchors: Sequence[str],
    description: str,
    target_cls: str,
    pts_scene: Optional[np.ndarray],
    axis: Optional[np.ndarray] = None,
    use_fg_ranker: bool = True,
    use_landmark_rank: bool = True,
    base_keep: int = 10,
    fg_base_keep: int = 6,
    max_clusters: int = 14,
    landmark_weight: float = 0.75,
    dist_sigma: float = 1.5,
    soft_max_add: int = 3,
    m2_max_add: int = 3,
    m2_min_score: float = 0.50,
    mmr_slots: int = 2,
    mmr_lambda: float = 0.10,
    fg_nms_iou: float = 0.45,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Monotonic zero-eviction E2E-v7 selector:
      1. Rank base_clusters into <= max_clusters (via V7-3 FG ranker when dense, else v6.3 ranker).
      2. Fill strictly remaining slots (< max_clusters) with soft_novel_clusters (up to soft_max_add).
      3. Fill strictly remaining slots (< max_clusters) with deduplicated m2_novel_clusters (up to m2_max_add).
    """
    cap = int(max_clusters) if (max_clusters is not None and int(max_clusters) > 0) else 0
    exp_map = {
        a: anchor_clusters_by_cls[a]
        for a in (explicit_anchors or [])
        if (anchor_clusters_by_cls or {}).get(a)
    } if use_landmark_rank else None

    if use_fg_ranker:
        ranked, fg_meta = rank_clusters_v7_factor_graph(
            base_clusters,
            anchor_clusters_by_cls=anchor_clusters_by_cls,
            explicit_anchors=explicit_anchors,
            description=description,
            target_cls=target_cls,
            pts_scene=pts_scene,
            axis=axis,
            max_clusters=max_clusters,
            base_keep=fg_base_keep,
            landmark_weight=landmark_weight,
            dist_sigma=dist_sigma,
            mmr_slots=mmr_slots,
            mmr_lambda=mmr_lambda,
            nms_iou=fg_nms_iou,
        )
    elif use_landmark_rank:
        ranked = rank_clusters_monotonic_augment(
            list(base_clusters),
            anchor_clusters_by_cls=exp_map,
            base_keep=base_keep,
            max_clusters=max_clusters,
            landmark_weight=landmark_weight,
            dist_sigma=dist_sigma,
        )
        fg_meta = {'fg_used': False, 'reason': 'disabled'}
    else:
        ranked = [dict(c) for c in (list(base_clusters[:cap]) if cap > 0 else list(base_clusters))]
        fg_meta = {'fg_used': False, 'reason': 'no_landmark_rank'}

    n_base_kept = len(ranked)

    # Append soft_novel_clusters strictly into remaining empty slots (never evicting base_clusters!)
    n_soft_kept = 0
    if soft_novel_clusters and int(soft_max_add) > 0:
        rem_slots = (cap - len(ranked)) if cap > 0 else len(soft_novel_clusters)
        eff_soft = min(max(0, rem_slots), int(soft_max_add))
        if eff_soft > 0:
            soft_pool = [
                dict(c) for c in soft_novel_clusters
                if not any(_bbox_iou_3d(c['bbox'], bc['bbox']) >= 0.35 for bc in ranked)
            ]
            if soft_pool:
                lm_s = _compute_landmark_scores(soft_pool, anchor_clusters_by_cls, explicit_anchors, dist_sigma=dist_sigma)
                for c_s, ls in zip(soft_pool, lm_s):
                    c_s['landmark_score'] = float(ls)
                    c_s['is_soft_tier'] = True
                    c_s.setdefault('source_tier', 'soft_tier')
                soft_pool.sort(key=lambda c: (int(c.get('n_frames', 1)) >= 2, c['landmark_score'], _rob_key(c)), reverse=True)
                added = soft_pool[:eff_soft]
                ranked.extend(added)
                n_soft_kept = len(added)

    # Append deduplicated m2_novel_clusters strictly into remaining empty slots (deduped vs base + soft!)
    n_m2_kept = 0
    if m2_novel_clusters:
        m2_pool = [
            dict(c) for c in m2_novel_clusters
            if (float(m2_min_score) <= 0.0 or int(c.get('n_frames', 1)) >= 2 or float(c.get('mean_score', 0.0)) >= float(m2_min_score))
            and not any(_bbox_iou_3d(c['bbox'], ec['bbox']) >= 0.35 for ec in ranked)
        ]
        rem_slots = (cap - len(ranked)) if cap > 0 else len(m2_pool)
        eff_m2 = min(max(0, rem_slots), int(m2_max_add)) if int(m2_max_add) > 0 else max(0, rem_slots)
        if eff_m2 > 0 and m2_pool:
            m2_mv = [c for c in m2_pool if int(c.get('n_frames', 1)) >= 2]
            m2_sv = [c for c in m2_pool if int(c.get('n_frames', 1)) < 2]

            def _rank_tier(tier: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                if not tier:
                    return []
                if use_landmark_rank:
                    return rank_clusters_monotonic_augment(
                        tier,
                        anchor_clusters_by_cls=exp_map,
                        base_keep=0,
                        max_clusters=len(tier),
                        landmark_weight=landmark_weight,
                        dist_sigma=dist_sigma,
                    )
                return sorted(tier, key=_rob_key, reverse=True)

            m2_ord = _rank_tier(m2_mv) + _rank_tier(m2_sv)
            for c_m in m2_ord:
                c_m.setdefault('source_tier', 'm2_zoom')
            added_m2 = m2_ord[:eff_m2]
            ranked.extend(added_m2)
            n_m2_kept = len(added_m2)

    return ranked, {
        'n_base_kept': n_base_kept,
        'n_soft_kept': n_soft_kept,
        'n_m2_kept': n_m2_kept,
        **fg_meta,
    }
