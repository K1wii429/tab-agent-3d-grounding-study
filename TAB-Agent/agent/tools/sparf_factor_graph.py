# -*- coding: utf-8 -*-
"""SPARF-3D Pillar III-A: Reference-Frame Disentangled 3D Spatial Factor Graph.

Pure CPU (<5 ms/query, 0 VLM calls, strictly GT-free) analytical 3D grounding engine:
  1. Extracts structured linguistic spatial cues (reference-frame mode, directional
     predicates with safe anchor-bound reversal handling, negation guard, ordinal rank
     & axis, metric polarity, and architectural cues).
  2. Constructs unified right-handed 2D orthonormal reference bases across 3 cognitive
     frames (ANCHOR_FACING, ANCHOR_INTRINSIC, ROOM_ENTRY) with explicit per-mode signed
     predicate vectors (u_left, u_right, u_front, u_behind) eliminating sign inversion.
  3. Isolates active anchors strictly to explicit/mentioned anchors (preventing generic
     fallback anchors from polluting scores), handles multi-instance same-class anchors
     via per-candidate nearest-instance local frames & density-weighted global BEV frame,
     and supports same-class pair `between` (e.g. "between 2 tables").
  4. Scores ALL raw candidate clusters analytically and returns Top-M (default 5)
     original 1-based cluster IDs + exact precomputed 3D metric table.
"""
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist

INTRINSIC_FRONT_NOUNS = (
    'tv', 'television', 'monitor', 'screen', 'computer', 'desk', 'chair', 'armchair',
    'couch', 'sofa', 'bed', 'fridge', 'refrigerator', 'toilet', 'stove', 'oven',
    'microwave', 'sink', 'whiteboard', 'blackboard', 'bookshelf', 'bookcase', 'dresser',
    'cabinet', 'piano', 'printer', 'washing machine', 'washer', 'dryer',
)

ROOM_ENTRY_RE = re.compile(
    r'\b(?:enter|entering|entered|walk(?:ing)?\s+in(?:to)?|when\s+you\s+(?:walk|enter)|'
    r'from\s+the\s+door(?:way)?|entrance|corner\s+of\s+the\s+room|center\s+of\s+the\s+room|'
    r'middle\s+of\s+the\s+room|far\s+end\s+of\s+the\s+room|side\s+of\s+the\s+room|'
    r'north(?:ern|east|west)?|south(?:ern|east|west)?|east(?:ern)?|west(?:ern)?)\b',
    re.I,
)

INTRINSIC_PHRASE_RE = re.compile(
    r'\b(?:in\s+front\s+of|foot\s+of|head\s+of|facing\s+the)\s+(?:the\s+|a\s+|an\s+)?'
    r'([a-z][a-z\s\-]{1,24})\b',
    re.I,
)

NEGATION_NEAR_RE = re.compile(r'\b(?:not|except|other\s+than|besides)\b', re.I)

ORDINAL_WORDS = {
    'first': 1, '1st': 1,
    'second': 2, '2nd': 2,
    'third': 3, '3rd': 3,
    'fourth': 4, '4th': 4,
    'fifth': 5, '5th': 5,
    'middle': 'middle', 'center': 'middle',
}

# Body/part nouns that must NEVER trigger anchor-relation reversal ("bag on the left cushion")
PART_NOUNS = {'cushion', 'armrest', 'arm', 'leg', 'side', 'edge', 'corner', 'top', 'bottom', 'back', 'front', 'handle', 'drawer', 'shelf'}


def _norm_label(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', str(s or '').lower()).strip()


def _label_matches_text(label: str, text_norm: str) -> bool:
    ln = _norm_label(label)
    if not ln:
        return False
    if re.search(r'\b' + re.escape(ln) + r's?\b', text_norm):
        return True
    toks = [t for t in ln.split() if len(t) >= 3]
    if len(toks) >= 2 and re.search(r'\b' + re.escape(toks[-1]) + r's?\b', text_norm):
        return True
    return False


def _is_negated(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 26):match_start]
    return bool(NEGATION_NEAR_RE.search(prefix))


def _safe_unit_2d(v: np.ndarray, fallback: Tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(2)
    if not np.isfinite(arr).all():
        return np.asarray(fallback, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-6:
        return np.asarray(fallback, dtype=np.float64)
    return arr / n


def _subsample_pts(pts: np.ndarray, max_n: int) -> np.ndarray:
    arr = np.asarray(pts)
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    # Stride BEFORE float64 copy & isfinite check so 80k-pt scene clouds take <0.3 ms!
    if len(arr) > max_n * 2:
        step = max(1, len(arr) // (max_n * 2))
        arr = arr[::step]
    arr = np.asarray(arr[:, :3], dtype=np.float64)
    finite = np.isfinite(arr).all(axis=1)
    arr = arr[finite]
    if len(arr) <= max_n:
        return arr
    step = max(1, len(arr) // max_n)
    return arr[::step][:max_n]


def _box_center_size(bbox: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    b = np.asarray(bbox, dtype=np.float64).reshape(6)
    return b[:3].copy(), np.maximum(b[3:], 1e-3)


def extract_spatial_cues(
    description: str,
    target_cls: str = '',
    explicit_anchors: Optional[Sequence[str]] = None,
    llm_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic linguistic spatial cue parser with safe reversal & negation guards."""
    raw = str(description or '').strip()
    low = ' ' + raw.lower() + ' '
    text_norm = _norm_label(raw)
    exp_list = [_norm_label(a) for a in (explicit_anchors or []) if _norm_label(a)]

    # 1. Architectural cues
    arch_cues = {
        'corner': bool(re.search(r'\bcorner\b', low)),
        'center': bool(re.search(r'\b(?:center|middle)\s+of\s+the\s+(?:room|floor|space)\b', low)),
        'wall': bool(re.search(r'\b(?:against|near|by|along|next\s+to|on)\s+the\s+(?:[a-z]+\s+)?wall\b', low)),
        'door': bool(re.search(r'\b(?:door|doorway|entrance|enter|entering|walk(?:ing)?\s+in)\b', low)),
    }

    # 2. Distance polarity (with negation guard)
    m_far = re.search(r'\b(?:farthest|furthest|far\s+end|far\s+side|opposite\s+side|away\s+from)\b', low)
    m_closest = re.search(r'\b(?:closest|nearest)\b', low)
    m_between = re.search(r'\bbetween\b', low)
    m_near = re.search(r'\b(?:next\s+to|beside|by\s+the|under\s+the|on\s+top\s+of|on\s+the|near\s+the|adjacent\s+to|in\s+front\s+of|behind)\b', low)

    wants_far = bool(m_far and not _is_negated(low, m_far.start()))
    wants_closest = bool(m_closest and not _is_negated(low, m_closest.start()))
    wants_between = bool(m_between and not _is_negated(low, m_between.start()))
    wants_near = bool(m_near and not _is_negated(low, m_near.start()))

    if wants_between:
        dist_mode = 'between'
    elif wants_far and not wants_closest and not wants_near:
        dist_mode = 'farthest'
    elif wants_closest:
        dist_mode = 'closest'
    elif wants_near:
        dist_mode = 'near'
    else:
        dist_mode = 'neutral'

    # 3. Directional predicates + safe reversal detection
    dir_predicates = set()
    reversed_hit = False
    # Safe reversal: only when an anchor noun is explicitly on/to target's own left/right
    # e.g., "with a table on its right", "table is to the right of it" (NOT "bag on the left cushion")
    for m_rev in re.finditer(
        r'\bwith\s+(?:a|an|the)\s+([a-z][a-z\s]{1,22}?)\s+(?:on|to)\s+its\s+(left|right)\b',
        low,
    ):
        cand_noun = _norm_label(m_rev.group(1))
        side = m_rev.group(2).lower()
        toks = set(cand_noun.split())
        if toks & PART_NOUNS:
            continue
        is_anchor_noun = any(_label_matches_text(a, cand_noun) or _label_matches_text(cand_noun, a) for a in exp_list)
        if is_anchor_noun and not _is_negated(low, m_rev.start()):
            dir_predicates.add('left' if side == 'right' else 'right')
            reversed_hit = True

    if not reversed_hit:
        # Check "a <anchor> on the left and <anchor2> on the right" -> treat as between!
        m_both = re.search(r'\bon\s+the\s+left\b.*\bon\s+the\s+right\b|\bon\s+the\s+right\b.*\bon\s+the\s+left\b', low)
        if m_both and len(exp_list) >= 2:
            wants_between = True
            dist_mode = 'between'
        else:
            for pred, pat in [
                ('left', r'\b(?:to\s+the\s+left(?:\s+of)?|on\s+the\s+left(?:\s+side)?(?:\s+of)?|left\s+of|leftmost|left-most|far\s+left)\b'),
                ('right', r'\b(?:to\s+the\s+right(?:\s+of)?|on\s+the\s+right(?:\s+side)?(?:\s+of)?|right\s+of|rightmost|right-most|far\s+right)\b'),
                ('front', r'\b(?:in\s+front\s+of|front\s+of|front-most|frontmost)\b'),
                ('behind', r'\b(?:behind|in\s+back\s+of|at\s+the\s+back\s+of)\b'),
            ]:
                for m_d in re.finditer(pat, low):
                    # Guard against "on the left cushion/armrest/side of the room" false anchor attachment
                    after = low[m_d.end():m_d.end() + 20]
                    if pred in ('left', 'right') and re.match(r'\s*(?:cushion|armrest|arm|leg|edge|handle|drawer)\b', after):
                        continue
                    if not _is_negated(low, m_d.start()):
                        dir_predicates.add(pred)
                        break

    # 4. Ordinal rank & axis extraction
    ord_rank: Any = None
    ord_axis: Optional[str] = None
    if re.search(r'\b(?:second\s+to\s+last|2nd\s+to\s+last|second\s+from\s+the\s+end)\b', low):
        ord_rank = -2
        ord_axis = 'left_to_right' if 'left' in low else ('right_to_left' if 'right' in low else 'dist_to_anchor')
    elif re.search(r'\b(?:leftmost|left-most|furthest\s+to\s+the\s+left|farthest\s+to\s+the\s+left|far\s+left)\b', low):
        ord_rank = 1
        ord_axis = 'left_to_right'
    elif re.search(r'\b(?:rightmost|right-most|furthest\s+to\s+the\s+right|farthest\s+to\s+the\s+right|far\s+right)\b', low):
        ord_rank = 1
        ord_axis = 'right_to_left'
    else:
        m_ord = re.search(
            r'\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|middle)\b(?:\s+(?:one|chair|table|desk|couch|sofa|cabinet|monitor|door|trash\s+can|sink|bed|window))?'
            r'(?:\s+(?:from\s+the\s+(left|right|door|front|back|end)|to\s+the\s+(left|right)|closest|nearest|farthest|furthest|in\s+the\s+row|in\s+line))?',
            low,
        )
        if m_ord and not _is_negated(low, m_ord.start()):
            ord_rank = ORDINAL_WORDS.get(m_ord.group(1).lower())
            dir_tok = (m_ord.group(2) or m_ord.group(3) or '').lower()
            span_txt = low[m_ord.start():min(len(low), m_ord.end() + 25)]
            if dir_tok == 'left':
                ord_axis = 'left_to_right'
            elif dir_tok == 'right':
                ord_axis = 'right_to_left'
            elif dir_tok == 'front':
                ord_axis = 'front_to_back'
            elif dir_tok == 'back':
                ord_axis = 'back_to_front'
            elif 'closest' in span_txt or 'nearest' in span_txt or dir_tok == 'door':
                ord_axis = 'dist_to_anchor'
            elif 'farthest' in span_txt or 'furthest' in span_txt:
                ord_axis = 'dist_to_anchor_desc'
            elif ord_rank == 'middle':
                ord_axis = 'left_to_right'
            else:
                ord_axis = 'left_to_right' if ('left' in low or 'row' in low) else 'dist_to_anchor'
        elif wants_closest:
            ord_rank = 1
            ord_axis = 'dist_to_anchor'
        elif wants_far and dist_mode == 'farthest':
            ord_rank = 1
            ord_axis = 'dist_to_anchor_desc'

    # 5. Reference-frame mode classification
    # ANCHOR_INTRINSIC triggers ONLY when an intrinsic-front furniture anchor is the object
    # of "in front of / foot of / head of / facing the <anchor>" (NOT "chair facing left"!).
    intrinsic_hit = False
    for m_in in INTRINSIC_PHRASE_RE.finditer(low):
        phrase_obj = _norm_label(m_in.group(1))
        if any(fn in phrase_obj for fn in INTRINSIC_FRONT_NOUNS):
            intrinsic_hit = True
            break

    has_room_entry = bool(ROOM_ENTRY_RE.search(low))
    if has_room_entry and not intrinsic_hit:
        frame_mode = 'ROOM_ENTRY'
    elif intrinsic_hit and exp_list:
        frame_mode = 'ANCHOR_INTRINSIC'
    elif (dir_predicates or ord_axis in ('left_to_right', 'right_to_left', 'front_to_back', 'back_to_front')) and exp_list:
        frame_mode = 'ANCHOR_FACING'
    elif exp_list or wants_between or wants_closest or wants_far:
        frame_mode = 'PROXIMITY_ONLY'
    else:
        frame_mode = 'PROXIMITY_ONLY'

    cues = {
        'frame_mode': frame_mode,
        'dir_predicates': sorted(dir_predicates),
        'dist_mode': dist_mode,
        'ordinal': {'rank': ord_rank, 'axis': ord_axis},
        'arch_cues': arch_cues,
        'wants_between': wants_between,
        'explicit_anchors_norm': exp_list,
        'target_cls_norm': _norm_label(target_cls),
        'text_norm': text_norm,
    }
    if isinstance(llm_override, dict):
        for k in ('frame_mode', 'dir_predicates', 'dist_mode', 'ordinal', 'arch_cues'):
            if k in llm_override and llm_override[k] is not None:
                cues[k] = llm_override[k]
    return cues


def filter_active_anchors(
    anchors_meta: Sequence[Dict[str, Any]],
    anchors_pts: Sequence[np.ndarray],
    cues: Dict[str, Any],
    explicit_anchors: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray], List[int]]:
    """Keep ONLY anchors matching explicit_anchors or mentioned in description (blocks fallback pollution)."""
    exp_list = [_norm_label(a) for a in (explicit_anchors or []) if _norm_label(a)]
    text_norm = str(cues.get('text_norm') or '')

    active_meta, active_pts, active_orig_idx = [], [], []
    for i, am in enumerate(anchors_meta or []):
        lbl = _norm_label(am.get('label', ''))
        if not lbl:
            continue
        pts = _subsample_pts(anchors_pts[i], 256) if (anchors_pts is not None and i < len(anchors_pts)) else np.zeros((0, 3))
        if len(pts) == 0:
            bbox = am.get('bbox')
            if bbox is not None and len(bbox) == 6:
                pts = np.asarray(bbox[:3], dtype=np.float64).reshape(1, 3)
            else:
                continue
        matched_explicit = any(_label_matches_text(ea, lbl) or _label_matches_text(lbl, ea) for ea in exp_list)
        matched_text = _label_matches_text(lbl, text_norm)
        # Allow door anchor when ROOM_ENTRY door cue is present
        matched_door = bool(cues.get('arch_cues', {}).get('door')) and ('door' in lbl)
        if matched_explicit or matched_text or matched_door:
            active_meta.append(am)
            active_pts.append(pts)
            active_orig_idx.append(i)
    return active_meta, active_pts, active_orig_idx


def _room_xy_bounds(pts_scene: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    sub = _subsample_pts(pts_scene, 2048)
    if len(sub) < 10:
        return np.array([-2.0, -2.0]), np.array([2.0, 2.0]), np.array([0.0, 0.0]), 0.0
    lo = np.percentile(sub[:, :2], 2.0, axis=0)
    hi = np.percentile(sub[:, :2], 98.0, axis=0)
    floor_z = float(np.percentile(sub[:, 2], 3.0))
    # Walkable interior centroid: median of points inside 10%-90% XY box
    q10 = np.percentile(sub[:, :2], 10.0, axis=0)
    q90 = np.percentile(sub[:, :2], 90.0, axis=0)
    in_core = (
        (sub[:, 0] >= q10[0]) & (sub[:, 0] <= q90[0]) &
        (sub[:, 1] >= q10[1]) & (sub[:, 1] <= q90[1])
    )
    c_free = np.median(sub[in_core, :2], axis=0) if np.sum(in_core) >= 10 else np.median(sub[:, :2], axis=0)
    return lo, hi, c_free, floor_z


def _select_primary_anchor_idx(
    active_meta: Sequence[Dict[str, Any]],
    active_pts: Sequence[np.ndarray],
    clusters_pts: Sequence[np.ndarray],
    cues: Dict[str, Any],
    preferred_class: Optional[str] = None,
) -> Optional[int]:
    """Select global BEV primary anchor index using candidate-density weighting (Q1 review fix)."""
    if not active_meta:
        return None
    # Restrict to preferred_class (e.g. door for ROOM_ENTRY, or first explicit anchor class)
    cand_indices = list(range(len(active_meta)))
    if preferred_class:
        pc = _norm_label(preferred_class)
        sub = [i for i in cand_indices if _label_matches_text(pc, _norm_label(active_meta[i].get('label', '')))]
        if sub:
            cand_indices = sub
    elif cues.get('explicit_anchors_norm'):
        first_cls = cues['explicit_anchors_norm'][0]
        sub = [i for i in cand_indices if _label_matches_text(first_cls, _norm_label(active_meta[i].get('label', '')))]
        if sub:
            cand_indices = sub

    if len(cand_indices) == 1:
        return cand_indices[0]

    # Rank same-class anchor instances by proximity-weighted candidate density, tie-break by volume
    best_idx = cand_indices[0]
    best_key = (-1.0, -1.0)
    c_subs = [_subsample_pts(cp, 64) for cp in (clusters_pts or []) if len(cp) > 0]
    for ai in cand_indices:
        ap = _subsample_pts(active_pts[ai], 64)
        density = 0.0
        if len(ap) > 0 and c_subs:
            for cp in c_subs:
                d_min = float(cdist(cp, ap, metric='euclidean').min())
                density += math.exp(-d_min / 1.5)
        bbox = active_meta[ai].get('bbox')
        vol = float(np.prod(np.maximum(np.asarray(bbox[3:], dtype=np.float64), 1e-3))) if (bbox and len(bbox) == 6) else 0.0
        key = (round(density, 6), vol)
        if key > best_key:
            best_key = key
            best_idx = ai
    return best_idx


def _camera_pos_fwd_2d(T_best: Optional[np.ndarray], axis: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if T_best is None or axis is None:
        return None, None
    T = np.asarray(T_best, dtype=np.float64)
    A = np.asarray(axis, dtype=np.float64)
    if T.shape != (4, 4) or A.shape != (4, 4) or not (np.isfinite(T).all() and np.isfinite(A).all()):
        return None, None
    M = A @ T
    cam_pos = M[:2, 3]
    fwd = M[:2, 2]
    if float(np.linalg.norm(fwd)) < 1e-5:
        return cam_pos, None
    return cam_pos, _safe_unit_2d(fwd)


def build_reference_frame(
    pts_scene: np.ndarray,
    anchors_meta: Sequence[Dict[str, Any]],
    anchors_pts: Sequence[np.ndarray],
    cues: Dict[str, Any],
    clusters_pts: Optional[Sequence[np.ndarray]] = None,
    explicit_anchors: Optional[Sequence[str]] = None,
    T_best: Optional[np.ndarray] = None,
    axis: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Construct unified right-handed horizontal reference frame with explicit signed predicate vectors.

    Sign contract (eliminating ANCHOR_FACING vs ANCHOR_INTRINSIC inversion):
      - For ANCHOR_FACING & ANCHOR_INTRINSIC:
          fwd_2d points FROM viewer/open interior TOWARD the anchor (viewer gaze looking at anchor).
          right_2d = [fwd_2d[1], -fwd_2d[0]] (viewer's right when facing fwd_2d in Z-up world).
          Therefore:
            u_right  = +right_2d  ("to the right of anchor")
            u_left   = -right_2d  ("to the left of anchor")
            u_front  = -fwd_2d    ("in front of anchor", closer to viewer / open room!)
            u_behind = +fwd_2d    ("behind anchor", farther from viewer / toward wall!)
      - For ROOM_ENTRY (when door anchor exists):
          fwd_2d points FROM door INTO the room interior (viewer walking into room).
          right_2d = [fwd_2d[1], -fwd_2d[0]] (viewer's right upon entering).
          Therefore:
            u_right  = +right_2d  ("on the right when entering")
            u_left   = -right_2d  ("on the left when entering")
            u_front  = +fwd_2d    ("in front of you / straight ahead / far end upon entering")
            u_behind = -fwd_2d    ("behind you / near the entrance")
    """
    # Also store floor_z from the single already-subsampled scene cloud so score_candidates avoids re-scanning pts_scene!
    lo_xy, hi_xy, c_free, floor_z = _room_xy_bounds(pts_scene)
    active_meta, active_pts, active_orig = filter_active_anchors(anchors_meta, anchors_pts, cues, explicit_anchors)
    req_mode = str(cues.get('frame_mode') or 'PROXIMITY_ONLY')
    cam_pos, cam_fwd = _camera_pos_fwd_2d(T_best, axis)

    mode = req_mode
    prim_local_idx: Optional[int] = None
    prim_orig_idx: Optional[int] = None
    prim_label = ''
    origin_xy = c_free.copy()
    fwd_2d = np.array([0.0, 1.0], dtype=np.float64)
    directional_valid = True

    if mode == 'ROOM_ENTRY':
        door_idx = _select_primary_anchor_idx(active_meta, active_pts, clusters_pts, cues, preferred_class='door')
        has_door = door_idx is not None and ('door' in _norm_label(active_meta[door_idx].get('label', '')))
        if has_door:
            prim_local_idx = door_idx
            prim_orig_idx = active_orig[door_idx]
            prim_label = str(active_meta[door_idx].get('label', 'door'))
            c_door = np.median(active_pts[door_idx][:, :2], axis=0)
            origin_xy = c_door
            v_in = c_free - c_door
            fwd_2d = _safe_unit_2d(v_in, fallback=tuple(cam_fwd) if cam_fwd is not None else (0.0, 1.0))
        else:
            # Door anchor missing (24/48 Dev cases): degrade gracefully rather than arbitrary Manhattan/T_best
            if active_meta:
                mode = 'ANCHOR_FACING'
            else:
                mode = 'PROXIMITY_ONLY'
                directional_valid = False
                if cam_fwd is not None:
                    fwd_2d = cam_fwd

    if mode in ('ANCHOR_FACING', 'ANCHOR_INTRINSIC'):
        prim_local_idx = _select_primary_anchor_idx(active_meta, active_pts, clusters_pts, cues)
        if prim_local_idx is None:
            mode = 'PROXIMITY_ONLY'
            directional_valid = False
            if cam_fwd is not None:
                fwd_2d = cam_fwd
        else:
            prim_orig_idx = active_orig[prim_local_idx]
            prim_label = str(active_meta[prim_local_idx].get('label', 'anchor'))
            c_anc = np.median(active_pts[prim_local_idx][:, :2], axis=0)
            origin_xy = c_anc

            if mode == 'ANCHOR_INTRINSIC':
                # Distance to the 4 room walls: closest wall defines anchor back -> anchor_front points inward
                wall_dists = [
                    (abs(c_anc[0] - lo_xy[0]), np.array([1.0, 0.0])),
                    (abs(hi_xy[0] - c_anc[0]), np.array([-1.0, 0.0])),
                    (abs(c_anc[1] - lo_xy[1]), np.array([0.0, 1.0])),
                    (abs(hi_xy[1] - c_anc[1]), np.array([0.0, -1.0])),
                ]
                min_wd, anchor_front = min(wall_dists, key=lambda x: x[0])
                if min_wd <= 0.65:
                    # Unified sign contract: fwd_2d = viewer gaze FACING the anchor = -anchor_front!
                    fwd_2d = _safe_unit_2d(-anchor_front)
                else:
                    # Freestanding anchor: smoothly degrade to ANCHOR_FACING
                    mode = 'ANCHOR_FACING'

            if mode == 'ANCHOR_FACING':
                v_ra = c_anc - c_free
                if float(np.linalg.norm(v_ra)) >= 0.25:
                    fwd_2d = _safe_unit_2d(v_ra)
                elif cam_pos is not None and float(np.linalg.norm(c_anc - cam_pos)) >= 0.25:
                    fwd_2d = _safe_unit_2d(c_anc - cam_pos)
                elif cam_fwd is not None:
                    fwd_2d = cam_fwd
                else:
                    fwd_2d = np.array([0.0, 1.0], dtype=np.float64)

    if mode == 'PROXIMITY_ONLY':
        prim_local_idx = _select_primary_anchor_idx(active_meta, active_pts, clusters_pts, cues)
        if prim_local_idx is not None:
            prim_orig_idx = active_orig[prim_local_idx]
            prim_label = str(active_meta[prim_local_idx].get('label', 'anchor'))
            c_anc = np.median(active_pts[prim_local_idx][:, :2], axis=0)
            origin_xy = c_anc
            v_ra = c_anc - c_free
            if float(np.linalg.norm(v_ra)) >= 0.25:
                fwd_2d = _safe_unit_2d(v_ra)
            elif cam_fwd is not None:
                fwd_2d = cam_fwd
        elif cam_fwd is not None:
            fwd_2d = cam_fwd

    fwd_2d = _safe_unit_2d(fwd_2d)
    right_2d = np.array([fwd_2d[1], -fwd_2d[0]], dtype=np.float64)

    if mode == 'ROOM_ENTRY':
        u_front = fwd_2d.copy()
        u_behind = -fwd_2d.copy()
        legend = f'UP = ENTERING FROM {prim_label.upper() or "DOOR"} INTO ROOM | LEFT / RIGHT MATCH VIEWER ENTERING'
    elif mode == 'ANCHOR_INTRINSIC':
        u_front = -fwd_2d.copy()
        u_behind = fwd_2d.copy()
        legend = f'UP = FACING {prim_label.upper()} (INTRINSIC FRONT POINTS DOWN) | LEFT / RIGHT MATCH VIEWER'
    elif mode == 'ANCHOR_FACING':
        u_front = -fwd_2d.copy()
        u_behind = fwd_2d.copy()
        legend = f'UP = FACING {prim_label.upper()} FROM ROOM INTERIOR | LEFT / RIGHT MATCH HUMAN VIEW'
    else:
        u_front = -fwd_2d.copy()
        u_behind = fwd_2d.copy()
        lbl_txt = f'TOWARD {prim_label.upper()}' if prim_label else 'CANONICAL ROOM AXIS'
        legend = f'UP = {lbl_txt} | PROXIMITY & ATTRIBUTE GROUNDING VIEW'

    return {
        'mode': mode,
        'requested_mode': req_mode,
        'directional_valid': directional_valid,
        'origin_xy': [float(origin_xy[0]), float(origin_xy[1])],
        'c_free_xy': [float(c_free[0]), float(c_free[1])],
        'room_lo_xy': [float(lo_xy[0]), float(lo_xy[1])],
        'room_hi_xy': [float(hi_xy[0]), float(hi_xy[1])],
        'floor_z': float(floor_z),
        'fwd_2d': [float(fwd_2d[0]), float(fwd_2d[1])],
        'right_2d': [float(right_2d[0]), float(right_2d[1])],
        'predicate_vectors': {
            'left': [float(-right_2d[0]), float(-right_2d[1])],
            'right': [float(right_2d[0]), float(right_2d[1])],
            'front': [float(u_front[0]), float(u_front[1])],
            'behind': [float(u_behind[0]), float(u_behind[1])],
        },
        'primary_anchor_idx': prim_orig_idx,
        'primary_anchor_local_idx': prim_local_idx,
        'primary_anchor_label': prim_label,
        'legend': legend,
    }


def _segment_between_score(pt_xy: np.ndarray, a_xy: np.ndarray, b_xy: np.ndarray) -> float:
    ab = b_xy - a_xy
    ab_len = float(np.linalg.norm(ab))
    if ab_len < 0.35:
        return 0.0
    t = float(np.dot(pt_xy - a_xy, ab) / (ab_len * ab_len))
    if not (0.10 <= t <= 0.90):
        return 0.0
    proj = a_xy + t * ab
    perp = float(np.linalg.norm(pt_xy - proj))
    # Centeredness along segment + small perpendicular offset
    center_w = 1.0 - abs(t - 0.5) / 0.45
    return max(0.0, center_w) * math.exp(-perp / 0.55)


def score_candidates_factor_graph(
    clusters_meta: Sequence[Dict[str, Any]],
    clusters_pts: Sequence[np.ndarray],
    anchors_meta: Sequence[Dict[str, Any]],
    anchors_pts: Sequence[np.ndarray],
    pts_scene: np.ndarray,
    cues: Dict[str, Any],
    ref_frame: Dict[str, Any],
    explicit_anchors: Optional[Sequence[str]] = None,
    top_m: int = 5,
    nms_iou: float = 0.45,
) -> Dict[str, Any]:
    """Evaluate ALL raw clusters via analytical 3D spatial factor graph (<5 ms CPU, 0 VLM calls)."""
    n_cand = len(clusters_meta or [])
    if n_cand == 0:
        return {
            'n_candidates': 0,
            'ranked_ids': [], 'nms_suppressed_ids': [], 'active_anchor_orig_indices': [],
            'finalist_ids': [],
            'margin_top1_top2': 0.0,
            'per_candidate': {},
            'active_anchor_count': 0,
        }

    lo_xy = np.asarray(ref_frame['room_lo_xy'], dtype=np.float64)
    hi_xy = np.asarray(ref_frame['room_hi_xy'], dtype=np.float64)
    c_free = np.asarray(ref_frame['c_free_xy'], dtype=np.float64)
    origin_xy = np.asarray(ref_frame['origin_xy'], dtype=np.float64)
    fwd_2d = np.asarray(ref_frame['fwd_2d'], dtype=np.float64)
    right_2d = np.asarray(ref_frame['right_2d'], dtype=np.float64)
    pred_vecs = {k: np.asarray(v, dtype=np.float64) for k, v in ref_frame['predicate_vectors'].items()}

    if 'floor_z' in ref_frame:
        floor_z = float(ref_frame['floor_z'])
    else:
        pts_sc_sub = _subsample_pts(pts_scene, 2048)
        floor_z = float(np.percentile(pts_sc_sub[:, 2], 3.0)) if len(pts_sc_sub) >= 20 else 0.0
    corners = np.array([
        [lo_xy[0], lo_xy[1]],
        [lo_xy[0], hi_xy[1]],
        [hi_xy[0], lo_xy[1]],
        [hi_xy[0], hi_xy[1]],
    ], dtype=np.float64)

    # Active anchors ONLY (isolating 56/250 fallback-only pools!)
    active_meta, active_pts, active_orig = filter_active_anchors(anchors_meta, anchors_pts, cues, explicit_anchors)
    active_subs = [_subsample_pts(ap, 64) for ap in active_pts]
    active_centers_xy = [np.median(ap[:, :2], axis=0) for ap in active_pts]

    # Group active anchors by normalized class label
    by_anchor_cls: Dict[str, List[int]] = {}
    for ai, am in enumerate(active_meta):
        lbl = _norm_label(am.get('label', 'anchor'))
        by_anchor_cls.setdefault(lbl, []).append(ai)
    anchor_classes = list(by_anchor_cls.keys())

    prim_cls = _norm_label(ref_frame.get('primary_anchor_label') or (anchor_classes[0] if anchor_classes else ''))
    prim_class_indices = by_anchor_cls.get(prim_cls, list(range(len(active_meta))))

    # Precompute candidate centers, points, local floor elevation, and surface distances
    cand_centers = []
    cand_sizes = []
    cand_subs = []
    for k, cm in enumerate(clusters_meta):
        ctr, sz = _box_center_size(cm['bbox'])
        cand_centers.append(ctr)
        cand_sizes.append(sz)
        cp = _subsample_pts(clusters_pts[k], 64) if (clusters_pts is not None and k < len(clusters_pts)) else np.zeros((0, 3))
        if len(cp) == 0:
            cp = ctr.reshape(1, 3)
        cand_subs.append(cp)

    peer_centroid_xy = np.mean(np.array([c[:2] for c in cand_centers]), axis=0)

    # Compute distance matrix: per candidate -> per active anchor instance & per anchor class (min over same-class!)
    dist_inst = np.full((n_cand, len(active_subs)), np.inf, dtype=np.float64)
    for k in range(n_cand):
        for ai, ap in enumerate(active_subs):
            if len(ap) > 0:
                dist_inst[k, ai] = float(cdist(cand_subs[k], ap, metric='euclidean').min())

    dist_by_cls: List[Dict[str, float]] = []
    nearest_prim_inst: List[Optional[int]] = []
    for k in range(n_cand):
        dmap: Dict[str, float] = {}
        for cls_name, idxs in by_anchor_cls.items():
            dmap[cls_name] = float(min(dist_inst[k, ai] for ai in idxs))
        dist_by_cls.append(dmap)
        if prim_class_indices:
            best_ai = min(prim_class_indices, key=lambda ai: dist_inst[k, ai])
            nearest_prim_inst.append(best_ai)
        else:
            nearest_prim_inst.append(None)

    # Precompute canonical coordinates & ordinal ranks across all N candidates
    lat_coords = np.array([float(np.dot(cand_centers[k][:2] - origin_xy, right_2d)) for k in range(n_cand)])
    dep_coords = np.array([float(np.dot(cand_centers[k][:2] - origin_xy, fwd_2d)) for k in range(n_cand)])
    prim_dists = np.array([
        float(dist_inst[k, nearest_prim_inst[k]]) if nearest_prim_inst[k] is not None else float(np.linalg.norm(cand_centers[k][:2] - c_free))
        for k in range(n_cand)
    ])

    lr_ranks = np.empty(n_cand, dtype=int)
    lr_ranks[np.argsort(lat_coords, kind='stable')] = np.arange(1, n_cand + 1)
    ord_info = cues.get('ordinal') or {}
    ord_rank_target = ord_info.get('rank')
    ord_axis = ord_info.get('axis')
    rank_values = None
    if ord_rank_target is not None and n_cand >= 2:
        if ord_axis == 'left_to_right':
            axis_vals = lat_coords
        elif ord_axis == 'right_to_left':
            axis_vals = -lat_coords
        elif ord_axis in ('front_to_back', 'back_to_front'):
            # Rank one has maximum displacement along the named predicate.
            direction = 'front' if ord_axis == 'front_to_back' else 'behind'
            axis_vals = -dep_coords * np.dot(fwd_2d, pred_vecs[direction])
        elif ord_axis == 'dist_to_anchor_desc':
            axis_vals = -prim_dists
        else:
            axis_vals = prim_dists
        order_idx = np.argsort(axis_vals)
        rank_values = np.empty(n_cand, dtype=np.float64)
        for rk_0, ci in enumerate(order_idx):
            rank_values[ci] = float(rk_0 + 1)

    dist_mode = cues.get('dist_mode', 'neutral')
    dir_preds = set(cues.get('dir_predicates') or [])
    arch_cues = cues.get('arch_cues') or {}
    wants_between = bool(cues.get('wants_between'))

    per_candidate: Dict[int, Dict[str, Any]] = {}
    total_scores = np.zeros(n_cand, dtype=np.float64)

    for k, cm in enumerate(clusters_meta):
        cid = k + 1  # Original 1-based cluster ID preserved everywhere!
        nf = int(cm.get('n_frames', 1))
        sc = float(cm.get('mean_score', cm.get('score', 0.5)))

        # Factor 1: Saturated detection confidence
        f_det = 0.42 * math.log1p(min(max(nf, 0), 5)) + 0.65 * max(0.0, min(sc, 1.0))

        # Factor 2: Anchor surface proximity / repulsion (min within same class, mean across distinct classes)
        f_prox = 0.0
        if dist_by_cls[k]:
            cls_dists = list(dist_by_cls[k].values())
            if dist_mode == 'farthest':
                d0 = prim_dists[k]
                f_prox = 0.95 * (1.0 - math.exp(-d0 / 2.0))
            else:
                f_prox = 1.45 * float(np.mean([math.exp(-d / 1.25) for d in cls_dists]))

        # Factor 3: Collinearity `between` (cross-class OR same-class pair like "between 2 tables" OR anchor-wall)
        f_between = 0.0
        if wants_between and len(active_centers_xy) >= 1:
            best_bt = 0.0
            c_xy = cand_centers[k][:2]
            if len(anchor_classes) >= 2:
                # Pairs across distinct anchor classes
                for ci1 in range(len(anchor_classes)):
                    for ci2 in range(ci1 + 1, len(anchor_classes)):
                        for ai1 in by_anchor_cls[anchor_classes[ci1]]:
                            for ai2 in by_anchor_cls[anchor_classes[ci2]]:
                                best_bt = max(best_bt, _segment_between_score(c_xy, active_centers_xy[ai1], active_centers_xy[ai2]))
            elif len(active_centers_xy) >= 2:
                # Same-class multi-instance pair ("between 2 tables", pool_q000!)
                for ai1 in range(len(active_centers_xy)):
                    for ai2 in range(ai1 + 1, len(active_centers_xy)):
                        best_bt = max(best_bt, _segment_between_score(c_xy, active_centers_xy[ai1], active_centers_xy[ai2]))
            elif arch_cues.get('wall') and len(active_centers_xy) == 1:
                # "between <anchor> and the wall" (idx=12): project anchor onto nearest room wall
                a_xy = active_centers_xy[0]
                wall_pts = [
                    np.array([lo_xy[0], a_xy[1]]), np.array([hi_xy[0], a_xy[1]]),
                    np.array([a_xy[0], lo_xy[1]]), np.array([a_xy[0], hi_xy[1]]),
                ]
                w_near = min(wall_pts, key=lambda wp: float(np.linalg.norm(wp - a_xy)))
                best_bt = max(best_bt, _segment_between_score(c_xy, a_xy, w_near))
            f_between = 0.85 * best_bt

        # Factor 4: Reference-frame directional half-space (local nearest anchor instance when multi-instance)
        f_dir = 0.0
        if ref_frame.get('directional_valid') and dir_preds:
            ai_loc = nearest_prim_inst[k]
            if ai_loc is not None and ref_frame['mode'] == 'ANCHOR_FACING' and len(prim_class_indices) > 1:
                # Per-candidate local anchor-facing frame around nearest instance a*(k)
                a_loc_xy = active_centers_xy[ai_loc]
                v_loc = a_loc_xy - c_free
                f_loc = _safe_unit_2d(v_loc, fallback=tuple(fwd_2d)) if float(np.linalg.norm(v_loc)) >= 0.25 else fwd_2d
                r_loc = np.array([f_loc[1], -f_loc[0]], dtype=np.float64)
                local_vecs = {'left': -r_loc, 'right': r_loc, 'front': -f_loc, 'behind': f_loc}
                disp = cand_centers[k][:2] - a_loc_xy
            else:
                local_vecs = pred_vecs
                disp = cand_centers[k][:2] - origin_xy

            # Only score unambiguous non-contradictory axes
            if ('left' in dir_preds) ^ ('right' in dir_preds):
                p = 'left' if 'left' in dir_preds else 'right'
                f_dir += 0.35 * math.tanh(float(np.dot(disp, local_vecs[p])) / 0.60)
            if ('front' in dir_preds) ^ ('behind' in dir_preds):
                p = 'front' if 'front' in dir_preds else 'behind'
                f_dir += 0.30 * math.tanh(float(np.dot(disp, local_vecs[p])) / 0.60)

        # Factor 5: Exact 3D ordinal rank factor
        f_ord = 0.0
        cand_rank = None
        if rank_values is not None:
            cand_rank = int(rank_values[k])
            if ord_rank_target == 'middle':
                tgt_rk = 0.5 * (n_cand + 1.0)
            elif isinstance(ord_rank_target, int) and ord_rank_target < 0:
                tgt_rk = float(max(1, n_cand + 1 + ord_rank_target))
            else:
                tgt_rk = float(ord_rank_target)
            f_ord = 0.50 * math.exp(-abs(float(cand_rank) - tgt_rk) / 0.90)

        # Factor 6: Architectural corner / room-center / wall factors
        f_arch = 0.0
        if arch_cues.get('corner'):
            d_cor = float(np.min(np.linalg.norm(corners - cand_centers[k][:2], axis=1)))
            f_arch += 0.55 * math.exp(-d_cor / 1.20)
        if arch_cues.get('center') or (ord_rank_target == 'middle' and not wants_between):
            d_mid = min(
                float(np.linalg.norm(cand_centers[k][:2] - peer_centroid_xy)),
                float(np.linalg.norm(cand_centers[k][:2] - c_free)),
            )
            f_arch += 0.45 * math.exp(-d_mid / 1.20)
        if arch_cues.get('wall'):
            d_wall = min(
                abs(cand_centers[k][0] - lo_xy[0]), abs(hi_xy[0] - cand_centers[k][0]),
                abs(cand_centers[k][1] - lo_xy[1]), abs(hi_xy[1] - cand_centers[k][1]),
            )
            f_arch += 0.25 * math.exp(-d_wall / 0.65)

        tot = f_det + f_prox + f_between + f_dir + f_ord + f_arch
        total_scores[k] = tot

        z_min = float(cand_centers[k][2] - 0.5 * cand_sizes[k][2])
        per_candidate[cid] = {
            'orig_id': cid,
            'score': round(float(tot), 4),
            'factors': {
                'det': round(float(f_det), 4),
                'prox': round(float(f_prox), 4),
                'between': round(float(f_between), 4),
                'dir': round(float(f_dir), 4),
                'ord': round(float(f_ord), 4),
                'arch': round(float(f_arch), 4),
            },
            'n_frames': nf,
            'mean_score': round(sc, 3),
            'bbox': [float(v) for v in cm['bbox']],
            'size_whd': [round(float(v), 2) for v in cand_sizes[k]],
            'height_above_floor': round(max(0.0, z_min - floor_z), 2),
            'canon_right_m': round(float(lat_coords[k]), 2),
            'canon_fwd_m': round(float(dep_coords[k]), 2),
            'anchor_dists_m': {cls_k: round(float(dv), 2) for cls_k, dv in dist_by_cls[k].items()},
            'primary_anchor_dist_m': round(float(prim_dists[k]), 2) if active_meta else None,
            'ordinal_rank': cand_rank, 'global_lr_rank': int(lr_ranks[k]),
        }

    ranked_0 = np.argsort(-total_scores, kind='mergesort').tolist()
    ranked_ids = [i + 1 for i in ranked_0]
    m_keep = max(1, min(int(top_m), n_cand))

    def _box_iou_3d(b1: Sequence[float], b2: Sequence[float]) -> float:
        g = np.asarray(b1, dtype=np.float64)
        p = np.asarray(b2, dtype=np.float64)
        inter = np.maximum(
            0.0,
            np.minimum(g[:3] + 0.5 * g[3:], p[:3] + 0.5 * p[3:])
            - np.maximum(g[:3] - 0.5 * g[3:], p[:3] - 0.5 * p[3:]),
        )
        vi = float(inter.prod())
        if vi <= 0.0:
            return 0.0
        den = float(g[3:].prod() + p[3:].prod() - vi)
        return vi / den if den > 0.0 else 0.0

    # Pillar III-A Diversity NMS: avoid clogging Top-M finalist slots with duplicate overlapping boxes (IoU>=0.45)
    finalist_ids: List[int] = []
    skipped_ids: List[int] = []
    for cid in ranked_ids:
        cb = per_candidate[cid]['bbox']
        if any(_box_iou_3d(cb, per_candidate[prev]['bbox']) >= nms_iou for prev in finalist_ids):
            skipped_ids.append(cid)
            continue
        finalist_ids.append(cid)
        if len(finalist_ids) >= m_keep:
            break
    if len(finalist_ids) < m_keep:
        for cid in skipped_ids:
            finalist_ids.append(cid)
            if len(finalist_ids) >= m_keep:
                break

    if len(finalist_ids) >= 2:
        margin = float(per_candidate[finalist_ids[0]]['score'] - per_candidate[finalist_ids[1]]['score'])
    else:
        margin = float(total_scores[ranked_0[0]])

    return {
        'n_candidates': n_cand,
        'ranked_ids': ranked_ids,
        'nms_suppressed_ids': skipped_ids,
        'finalist_ids': finalist_ids,
        'margin_top1_top2': round(margin, 4),
        'per_candidate': per_candidate,
        'active_anchor_count': len(active_meta),
        'active_anchor_orig_indices': active_orig,
    }


def format_canonical_metric_table(
    fg_result: Dict[str, Any],
    cues: Dict[str, Any],
    ref_frame: Dict[str, Any],
) -> str:
    """Format compact, reference-frame-aligned 3D metric table ONLY for Top-M finalists (original IDs)."""
    fids = fg_result.get('finalist_ids') or []
    if not fids:
        return '(No candidates available)'

    per = fg_result['per_candidate']
    # Compute exact left-to-right rank among finalists in the canonical reference frame
    lr_sorted = sorted(fids, key=lambda cid: per[cid]['canon_right_m'])
    lr_rank = {cid: rk + 1 for rk, cid in enumerate(lr_sorted)}
    rl_rank = {cid: len(fids) - rk for rk, cid in enumerate(lr_sorted)}

    lines = [
        f"Reference Frame: {ref_frame['mode']} | {ref_frame['legend']}",
        f"Finalist IDs (original cluster IDs, ranked by 3D spatial factor graph): {fids}",
        'ID | Views | L->R / R->L (in canonical BEV) | Offset(Right,Fwd m) | Size(WxDxH m) | FloorZ(m) | Anchor Surface Dist(m) | FactorScore',
    ]
    for cid in fids:
        m = per[cid]
        ad = m['anchor_dists_m']
        anc_str = ', '.join(f'{k}:{v:.2f}' for k, v in ad.items()) if ad else 'none'
        ord_str = f" [ord#{m['ordinal_rank']}]" if m.get('ordinal_rank') is not None else ''
        sz = m['size_whd']
        lines.append(
            f"#{cid}{ord_str} | {int(m.get('n_frames', 1))}v | L#{lr_rank[cid]}/R#{rl_rank[cid]} | "
            f"({m['canon_right_m']:+.2f}, {m['canon_fwd_m']:+.2f}) | "
            f"{sz[0]:.2f}x{sz[1]:.2f}x{sz[2]:.2f} | {m['height_above_floor']:.2f} | "
            f"{anc_str} | {m['score']:.2f}"
        )
    return '\n'.join(lines)
