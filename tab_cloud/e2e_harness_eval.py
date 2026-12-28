# -*- coding: utf-8 -*-
"""完全免训练、零 GT 泄露的端到端 3D Visual + Spatial Harness 评测管线（主会完整方法）

完整流程（不读任何 ScanNet 真值网格 .ply、真值实例 .segs/.aggregation 或真值类别名）：
  1. Query Parse（1 次纯文本 VLM）：从自然语言描述提取 target_class 与最多 2 个关键参照地标 anchor_classes。
  2. 多帧 SAM3 扫描（K=24 帧，fp16）：
     - 对 target_class 在 24 帧上切出全部 2D 候选掩码并反投影 3D；
     - 对 anchor_classes 在 8 帧上切出参照地标 3D 点云（用于无 GT 的 BEV 地标与空间关系表）。
  3. 前端视角共识 3D 实例聚类（view_consensus.py）：
     - 通过共视帧视角共识率把跨视角不同表面的 2D 掩码合并为统一的 3D 实例候选 1..N（最多保留 8 个）。
  4. 无 GT 最佳观测帧选择 + 纯 RGB-D 场景点云融合：
     - 从 24 帧中挑选能同时清晰看见最多聚类实例的第一人称 RGB 帧；
     - 直接从 24 帧原始 RGB-D 深度图融合场景彩色点云（同场景缓存复用），渲染相机朝上 Heading-Up BEV。
  5. 后端 B6 思考决策：
     - 输入：第一人称整帧 + Heading-Up BEV + 双向排名 3D 空间与开放地标表；
     - 输出：选中实例的 3D AABB 包围盒，并与 GT 计算 3D IoU（同时记录前端聚类神谕上界 oracle_iou）。
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import cv2
import numpy as np
from PIL import Image, ImageDraw

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
_CLOUD_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_CLOUD_DIR, '..'))
sys.path.insert(0, TAB)
sys.path.insert(0, _CLOUD_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from our_method.view_consensus import (  # noqa: E402
    _clean_instance_points,
    build_frame_label_map,
    cluster_masks_view_consensus,
    compute_robust_aabb,
    extract_core_seed_points,
    fuse_and_refine_target_points,
    fuse_rgbd_scene_cloud,
    ground_bbox_to_local_floor,
    project_aligned_to_frame,
    rank_clusters_monotonic_augment,
    rank_clusters_with_landmarks,
    reconstruct_core_locked_point_cloud,
    select_coarse_to_fine_indices,
    select_complementary_expansion_frames,
    select_diverse_target_views,
)
from gt_b4_harness import (  # noqa: E402
    COLORS,
    load_font,
    compute_heading_basis,
    render_heading_bev,
    build_spatial_table,
    build_pairwise_finalist_table,
    ask_b4,
    ask_b4_shortlist,
    ask_b4_finalists,
    ask_single_cluster_verify,
    ask_rescue_frames,
    ask_rescue_mask_pick,
)


_active_profiler = ContextVar('e2e_stage_profiler', default=None)


class _StageProfiler:
    """One query, including retries. Only the innermost stage owns each interval."""

    def __init__(self):
        import torch

        self.cuda = torch.cuda if torch.cuda.is_available() else None
        if self.cuda is not None:
            self.cuda.reset_peak_memory_stats()
        self.seconds = dict.fromkeys(('parse_api', 'sam3', 'vc_cluster', 'fusion_bev',
                                      'reason_api', 'core_refine'), 0.0)
        self.current = None
        self.start = self.last = self._now()

    def _now(self):
        if self.cuda is not None:
            # Profiling only: waiting for GPU work adds a small synchronization cost.
            self.cuda.synchronize()
        return time.perf_counter()

    def _switch(self, name):
        now = self._now()
        if self.current is not None:
            self.seconds[self.current] += now - self.last
        self.last = now
        self.current = name

    @contextmanager
    def stage(self, name):
        parent = self.current
        self._switch(name)
        try:
            yield
        finally:
            self._switch(parent)

    def finish(self, rec):
        total = round(self._now() - self.start, 4)
        timings = {f't_{name}_s': round(value, 4) for name, value in self.seconds.items()}
        timings['unattributed_s'] = round(max(0.0, total - sum(timings.values())), 4)
        timings['query_total_s'] = total
        rec['stage_timings'] = timings
        rec['peak_vram_mb'] = (self.cuda.max_memory_allocated() / (1024 ** 2)
                               if self.cuda is not None else None)


def _stage_call(name, func, *args, **kwargs):
    profiler = _active_profiler.get()
    if profiler is None:
        return func(*args, **kwargs)
    with profiler.stage(name):
        return func(*args, **kwargs)


def _profile_query(func):
    @wraps(func)
    def run(*args, profile_stages=False, _profiler=None, **kwargs):
        if _profiler is None and not profile_stages:
            return func(*args, **kwargs)
        # The CLI owns the profiler across attempts, including runtime_error rows.
        profiler = _profiler if _profiler is not None else _StageProfiler()
        token = _active_profiler.set(profiler)
        try:
            rec = func(*args, **kwargs)
            if _profiler is None:
                profiler.finish(rec)
            return rec
        finally:
            _active_profiler.reset(token)
    return run


def is_valid_bbox(b):
    """校验 3D AABB 是否为 6 个有限实数、严格正尺寸且体积有限。"""
    if b is None:
        return False
    try:
        arr = np.asarray(b, dtype=np.float64).reshape(-1)
    except Exception:
        return False
    if arr.size != 6 or not bool(np.isfinite(arr).all()):
        return False
    if not bool(np.all(arr[3:] > 0.0)):
        return False
    vol = float(np.prod(arr[3:]))
    return math.isfinite(vol) and vol > 0.0


def iou_3d(g, p):
    if not (is_valid_bbox(g) and is_valid_bbox(p)):
        return 0.0
    g = np.asarray(g, dtype=np.float64).reshape(6)
    p = np.asarray(p, dtype=np.float64).reshape(6)
    gmin, gmax = g[:3] - g[3:] / 2.0, g[:3] + g[3:] / 2.0
    pmin, pmax = p[:3] - p[3:] / 2.0, p[:3] + p[3:] / 2.0
    inter = np.maximum(0.0, np.minimum(gmax, pmax) - np.maximum(gmin, pmin))
    vi = float(inter.prod())
    if not math.isfinite(vi) or vi <= 0.0:
        return 0.0
    vg, vp = float(g[3:].prod()), float(p[3:].prod())
    den = vg + vp - vi
    if not math.isfinite(den) or den <= 0.0:
        return 0.0
    val = vi / den
    return val if math.isfinite(val) else 0.0


_BAD_ANCHORS = {
    'room', 'floor', 'wall', 'walls', 'corner', 'side', 'area', 'ground',
    'ceiling', 'middle', 'center', 'left', 'right', 'front', 'back', 'top',
    'bottom', 'end', 'row', 'line', 'other', 'object', 'space',
}


_COMPOUND_NORMALIZE = {
    'book shelf': 'bookshelf',
    'book case': 'bookshelf',
    'bookcase': 'bookshelf',
    'white board': 'whiteboard',
    'night stand': 'nightstand',
    'arm chair': 'armchair',
    'trash bin': 'trash can',
    'garbage can': 'trash can',
    'garbage bin': 'trash can',
    'waste bin': 'trash can',
}

_MODIFIER_WORDS = {
    'black', 'white', 'brown', 'gray', 'grey', 'green', 'blue', 'red', 'tan',
    'dark', 'light', 'wooden', 'wood', 'metal', 'metallic', 'plastic', 'glass',
    'rectangular', 'round', 'square', 'small', 'large', 'medium', 'big', 'tiny',
    'tall', 'short', 'rolling', 'plain', 'stainless', 'steel', 'iron', 'padded',
}

_BROAD_FALLBACK_MAP = {
    'bookshelf': 'shelf',
    'whiteboard': 'board',
    'end table': 'table',
    'coffee table': 'table',
    'side table': 'table',
    'nightstand': 'table',
    'armchair': 'chair',
    'office chair': 'chair',
    'sofa chair': 'chair',
    'folding chair': 'chair',
    'desk chair': 'chair',
    'fridge freezer': 'fridge',
    'mini fridge': 'fridge',
    'sink basin': 'sink',
    'kitchen refrigerator': 'refrigerator',
    'toilet flush panel': 'flush panel',
    'flush panel': 'panel',
}


_PLURAL_SINGULAR_MAP = {
    'windows': 'window',
    'chairs': 'chair',
    'tables': 'table',
    'doors': 'door',
    'pillows': 'pillow',
    'cabinets': 'cabinet',
    'shelves': 'shelf',
    'monitors': 'monitor',
    'pictures': 'picture',
    'desks': 'desk',
    'curtains': 'curtain',
    'towels': 'towel',
    'couches': 'couch',
    'sofas': 'sofa',
    'bookshelves': 'bookshelf',
    'bins': 'bin',
    'trash cans': 'trash can',
    'closet doors': 'closet door',
}


_GENERIC_BAD_TARGETS = {'object', 'item', 'thing', 'stuff', 'one', 'piece'}


_STRICT_SUBTYPE_UNION_MAP = {
    'end table': 'table',
    'nightstand': 'table',
    'coffee table': 'table',
    'side table': 'table',
    'bookshelf': 'shelf',
}


_STRIP_MODIFIER_HEADS = {
    'chair', 'chairs', 'table', 'tables', 'desk', 'desks', 'pillow', 'pillows',
    'door', 'doors', 'window', 'windows', 'bed', 'beds', 'couch', 'sofa',
    'stool', 'bench', 'trash can', 'bin', 'recycling bin',
}


def _normalize_target_cls(raw_cls, strip_modifiers=True):
    s = re.sub(r'\s+', ' ', str(raw_cls or '').strip().lower()).strip('.,;:!?')
    if not s:
        return 'object'
    s = _PLURAL_SINGULAR_MAP.get(s, s)
    if s in _COMPOUND_NORMALIZE:
        return _PLURAL_SINGULAR_MAP.get(_COMPOUND_NORMALIZE[s], _COMPOUND_NORMALIZE[s])
    words = s.split()
    if strip_modifiers and len(words) >= 2:
        filtered = [w for w in words if w not in _MODIFIER_WORDS]
        if filtered:
            s2 = _COMPOUND_NORMALIZE.get(' '.join(filtered), ' '.join(filtered))
            s2 = _PLURAL_SINGULAR_MAP.get(s2, s2)
            if s2 in _STRIP_MODIFIER_HEADS or filtered[-1] in _STRIP_MODIFIER_HEADS:
                s = s2
    s = _COMPOUND_NORMALIZE.get(s, s)
    return _PLURAL_SINGULAR_MAP.get(s, s)


def _extract_slash_partner(description, target_cls):
    desc_low = (description or '').lower()
    tc_low = str(target_cls or '').strip().lower()
    tc_head = tc_low.split()[-1] if tc_low else ''
    for w1, w2 in re.findall(r'\b([a-z]{3,})\s*/\s*([a-z]{3,})\b', desc_low):
        n1, n2 = _normalize_target_cls(w1), _normalize_target_cls(w2)
        if tc_low in (n1, w1) or tc_head in (n1, w1):
            if n2 and n2 != tc_low and n2 not in _BAD_ANCHORS:
                return n2
        if tc_low in (n2, w2) or tc_head in (n2, w2):
            if n1 and n1 != tc_low and n1 not in _BAD_ANCHORS:
                return n1
    return ''


def _derive_fallback_target_cls(target_cls, description, alt_cls=''):
    tc = _normalize_target_cls(target_cls)
    if alt_cls:
        an = _normalize_target_cls(alt_cls)
        if an and an != tc and an not in _BAD_ANCHORS and an != 'object':
            return an
    sp = _extract_slash_partner(description, tc)
    if sp and sp != tc:
        return sp
    if tc in _BROAD_FALLBACK_MAP:
        return _BROAD_FALLBACK_MAP[tc]
    words = tc.split()
    if len(words) >= 2 and words[-1] not in _BAD_ANCHORS:
        return words[-1]
    return ''


def _extract_explicit_anchors(description, anchors_list, target_cls):
    desc_low = (description or '').lower()
    desc_col = desc_low.replace(' ', '')
    tc_low = str(target_cls or '').strip().lower()
    explicit = []
    seen = set()
    for a in (anchors_list or []):
        al = _normalize_target_cls(a, strip_modifiers=False)
        if not al or al in _BAD_ANCHORS or al == tc_low or al == 'object':
            continue
        if al in seen:
            continue
        tokens = [t for t in re.split(r'[^a-z0-9]+', al) if t]
        al_col = al.replace(' ', '')
        if al in desc_low or al_col in desc_col or (tokens and tokens[-1] in desc_low):
            seen.add(al)
            explicit.append(al)
    return explicit[:3]


def parse_query_targets(client, description, return_explicit=False):
    """用 1 次纯文本调用（带少样本语法主语锚定）从描述中提取干净目标类别名、备选同义类与最多 3 个可分割参照地标（零 GT 依赖）。"""
    parse_query_targets._last_alt = (description, '')
    sys_p = (
        "Extract the main target object noun phrase, an optional broader/synonym noun, and ALL distinct segmentable spatial anchor nouns (up to 3) from a 3D grounding query. "
        "Anchor strictly on the grammatical head noun being described (usually in the opening clause/sentence); NEVER replace the target with a neighboring reference object mentioned in a relative clause or second sentence! "
        "Keep meaningful compound subtypes intact ('office chair', 'coffee table', 'file cabinet', 'trash can', 'recycling bin', 'armchair', 'bookshelf', 'whiteboard'); only strip pure color/material/size adjectives. "
        "In anchors, include ALL distinct reference objects mentioned (including secondary landmarks like 'desk', 'drawer', 'door', 'window', 'whiteboard'). "
        "Examples:\n"
        "- \"the door is right of the purple chair. the door is a brown rectangle.\" -> {\"target_class\": \"door\", \"alt_target_class\": \"\", \"anchors\": [\"chair\"]}\n"
        "- \"this picture is hanged on the wall besides another picture. two monitors are present on the table under these pictures.\" -> {\"target_class\": \"picture\", \"alt_target_class\": \"\", \"anchors\": [\"monitor\", \"table\"]}\n"
        "- \"the monitor is opposite the desk with two monitors, and is next to the white shelf/cabinet. there is a black chair at the same desk.\" -> {\"target_class\": \"monitor\", \"alt_target_class\": \"\", \"anchors\": [\"desk\", \"cabinet\", \"chair\"]}\n"
        "- \"the office chair tucked under the desk. it is facing towards the opened door.\" -> {\"target_class\": \"office chair\", \"alt_target_class\": \"chair\", \"anchors\": [\"desk\", \"door\"]}\n"
        "NEVER output generic structural words like 'room', 'wall', 'floor', 'corner', 'side', 'middle' or duplicates in anchors. "
        "NEVER output generic placeholders like 'item', 'thing', or 'object'; always extract the actual furniture/object noun. "
        "Return ONLY JSON: {\"target_class\": \"<short noun>\", \"alt_target_class\": \"<optional noun or empty>\", \"anchors\": [\"<noun1>\", \"<noun2>\", \"<noun3>\"]}"
    )
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': [{'type': 'text', 'text': f'Query: "{description}"'}]},
    ]
    old_think = os.environ.get('TAB_THINKING')
    old_max = os.environ.get('TAB_API_MAX_TOKENS')
    for _attempt in range(2):
        try:
            os.environ['TAB_THINKING'] = '0'
            os.environ['TAB_API_MAX_TOKENS'] = '256'
            out = client.response(msgs)
        finally:
            if old_think is None:
                os.environ.pop('TAB_THINKING', None)
            else:
                os.environ['TAB_THINKING'] = old_think
            if old_max is None:
                os.environ.pop('TAB_API_MAX_TOKENS', None)
            else:
                os.environ['TAB_API_MAX_TOKENS'] = old_max

        saw_generic = False
        for m in reversed(list(re.finditer(r'\{[^{}]*\}', out or '', re.S))):
            try:
                d = json.loads(m.group(0))
                tc = _normalize_target_cls(d.get('target_class', ''), strip_modifiers=True)
                alt_raw = str(d.get('alt_target_class', '') or '').strip().lower()
                alt_tc = _normalize_target_cls(alt_raw, strip_modifiers=True) if alt_raw else ''
                if alt_tc in _GENERIC_BAD_TARGETS or alt_tc in ('', tc) or alt_tc in _BAD_ANCHORS:
                    alt_tc = ''
                raw_anc = [_normalize_target_cls(x, strip_modifiers=False) for x in (d.get('anchors') or []) if str(x).strip()]
                clean_anc = []
                seen_anc = set()
                for x in raw_anc:
                    if x and x not in _BAD_ANCHORS and x != tc and x not in _GENERIC_BAD_TARGETS and x not in seen_anc:
                        seen_anc.add(x)
                        clean_anc.append(x)
                        if len(clean_anc) >= 3:
                            break
                explicit_anc = _extract_explicit_anchors(description, clean_anc, tc)
                anc = list(clean_anc) if clean_anc else [x for x in ('table', 'door') if x != tc][:2]
                if tc and tc not in _GENERIC_BAD_TARGETS:
                    parse_query_targets._last_alt = (description, alt_tc)
                    return (tc, anc, explicit_anc) if return_explicit else (tc, anc)
                if tc in _GENERIC_BAD_TARGETS:
                    saw_generic = True
            except Exception:
                continue

        if _attempt == 0:
            msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': out or ''}]})
            retry_note = (
                "Do NOT return generic words like 'item', 'thing', or 'object'. "
                "Extract the exact concrete furniture/object noun being described (e.g. 'end table', 'chair', 'shelf'). "
                "Return ONLY JSON: {\"target_class\": \"<short noun>\", \"alt_target_class\": \"<optional noun or empty>\", \"anchors\": [\"<noun1>\", \"<noun2>\", \"<noun3>\"]}"
                if saw_generic else
                "Return ONLY valid JSON: {\"target_class\": \"<short noun>\", \"alt_target_class\": \"<optional noun or empty>\", \"anchors\": [\"<noun1>\", \"<noun2>\", \"<noun3>\"]}"
            )
            msgs.append({'role': 'user', 'content': [{'type': 'text', 'text': retry_note}]})
    # 简单兜底
    return ('object', ['table', 'door'], []) if return_explicit else ('object', ['table', 'door'])


_COARSE_BATCH_OK = True


def _resize_for_coarse(img, coarse_res):
    if coarse_res and coarse_res > 0:
        w, h = img.size
        s = float(coarse_res) / max(w, h)
        if s < 1.0:
            return img.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.BILINEAR)
    return img


def _score_coarse_result(res, img_size):
    if not isinstance(res, dict):
        return 0.0
    ms = res.get('masks')
    sc = res.get('scores')
    if ms is None or len(ms) == 0:
        return 0.0
    w, h = img_size
    area_tot = 0.0
    valid_scores = []
    for sid in range(len(ms)):
        m = ms[sid]
        if hasattr(m, 'detach'):
            m_sum = float((m > 0.5).sum().item())
        else:
            m_sum = float((np.asarray(m) > 0.5).sum())
        if m_sum < 16:
            continue
        area_tot += m_sum
        s_val = float(sc[sid]) if sc is not None and len(sc) > sid else 0.5
        valid_scores.append(s_val)
    if not valid_scores:
        return 0.0
    max_s = max(valid_scores)
    hit_cnt = len(valid_scores)
    area_frac = min(0.5, area_tot / max(1.0, float(w * h)))
    return float(max_s * (1.0 + 0.25 * min(hit_cnt, 5)) * (0.5 + min(area_frac * 5.0, 1.0)))


def coarse_scan_class_frames(
    proc, model, all_triples, cls_name,
    coarse_frames=80, coarse_res=384, coarse_thresh=0.35, coarse_batch=4,
    k_fine=28, sc_data=None,
):
    """低分辨率粗扫全场景帧并锁定目标高命中视角窗口，再筛选 k_fine 个精抽帧索引。"""
    global _COARSE_BATCH_OK
    from agent.tools.sub_tools import segment_mask, segment_mask_batch

    total_frames = len(all_triples)
    if total_frames == 0:
        return [], {'windows': [], 'cov_ratio': 0.0, 'n_hits': 0}

    cache_key = (
        cls_name,
        total_frames,
        int(coarse_frames),
        int(coarse_res),
        round(float(coarse_thresh), 3),
    )
    coarse_cache = sc_data.setdefault('coarse_cache', {}) if sc_data is not None else {}

    if cache_key in coarse_cache:
        coarse_indices, coarse_scores = coarse_cache[cache_key]
    else:
        n_coarse = min(max(1, int(coarse_frames)), total_frames)
        coarse_indices = sorted(set(np.round(np.linspace(0, total_frames - 1, n_coarse)).astype(int).tolist()))
        coarse_scores = [0.0] * len(coarse_indices)

        pos = 0
        while pos < len(coarse_indices):
            use_batch = _COARSE_BATCH_OK and int(coarse_batch) > 1 and (len(coarse_indices) - pos) > 1
            if use_batch:
                end = min(len(coarse_indices), pos + int(coarse_batch))
                chunk_imgs = []
                try:
                    for j in range(pos, end):
                        rgb_p = all_triples[coarse_indices[j]][0]
                        with Image.open(rgb_p) as raw_im:
                            chunk_imgs.append(_resize_for_coarse(raw_im.convert('RGB'), coarse_res))
                    _, batch_res = _stage_call('sam3', segment_mask_batch,
                        proc, model, chunk_imgs, [cls_name] * len(chunk_imgs), coarse_thresh,
                    )
                    if not isinstance(batch_res, (list, tuple)) or len(batch_res) != len(chunk_imgs):
                        raise RuntimeError("segment_mask_batch length mismatch")
                    for j_off, (res_j, im_j) in enumerate(zip(batch_res, chunk_imgs)):
                        coarse_scores[pos + j_off] = _score_coarse_result(res_j, im_j.size)
                    pos = end
                    continue
                except Exception:
                    _COARSE_BATCH_OK = False

            rgb_p = all_triples[coarse_indices[pos]][0]
            with Image.open(rgb_p) as raw_im:
                im_c = _resize_for_coarse(raw_im.convert('RGB'), coarse_res)
            _, res_s = _stage_call('sam3', segment_mask, proc, model, im_c, cls_name, coarse_thresh)
            coarse_scores[pos] = _score_coarse_result(res_s, im_c.size)
            pos += 1

        coarse_cache[cache_key] = (coarse_indices, coarse_scores)

    return select_coarse_to_fine_indices(
        total_frames, coarse_indices, coarse_scores, k_fine=k_fine,
    )


def render_candidate_gallery(clusters, frames_meta, axis_inv, info, img_cache, out_path):
    """为每个候选实例 1..N 挑出自身可见像素最多的最佳帧，裁出无颜色掩码遮挡的原色高清特写拼图。"""
    n = len(clusters)
    if n == 0:
        return None
    cols = 4 if n >= 4 else n
    rows = (n + cols - 1) // cols
    cell_w, cell_h = 200, 180
    canvas = Image.new('RGB', (cols * cell_w, rows * cell_h + 26), (18, 18, 18))
    d_top = ImageDraw.Draw(canvas)
    f_hdr = load_font(14)
    f_tag = load_font(20)
    d_top.text(
        (8, 5),
        "Candidate True-Color Close-Up Gallery (Unmasked RGB crops from each candidate's clearest view)",
        fill=(235, 235, 235),
        font=f_hdr,
    )

    for idx_c, c in enumerate(clusters):
        pts = c['pts_aligned']
        best_crop = None
        best_cnt = -1
        best_box = None
        best_rgb_p = None
        for fm in frames_meta:
            u, v, _ = project_aligned_to_frame(pts, fm['T_d2w'], axis_inv, info, depth_m=fm['depth_m'])
            if len(u) > best_cnt:
                best_cnt = len(u)
                best_rgb_p = fm['rgb_path']
                if len(u) >= 5:
                    best_box = (int(u.min()), int(v.min()), int(u.max()), int(v.max()))

        r_i, c_i = divmod(idx_c, cols)
        ox, oy = c_i * cell_w, r_i * cell_h + 26
        border_col = COLORS[idx_c % len(COLORS)]

        if best_rgb_p is not None and best_box is not None:
            im = img_cache.get(best_rgb_p)
            if im is None:
                im = Image.open(best_rgb_p).convert('RGB')
            W, H = im.size
            x0, y0, x1, y1 = best_box
            bw, bh = max(20, x1 - x0), max(20, y1 - y0)
            pad_x, pad_y = int(bw * 0.35) + 16, int(bh * 0.35) + 16
            cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            cx1, cy1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
            crop = im.crop((cx0, cy0, cx1, cy1))
            # 画细框标出目标位置（不遮挡内部原色）
            cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
            scale = min((cell_w - 6) / cw, (cell_h - 6) / ch)
            nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
            crop_rs = crop.resize((nw, nh), Image.BILINEAR)
            bx0 = int((x0 - cx0) * scale)
            by0 = int((y0 - cy0) * scale)
            bx1 = int((x1 - cx0) * scale)
            by1 = int((y1 - cy0) * scale)
            dc = ImageDraw.Draw(crop_rs)
            dc.rectangle([bx0, by0, bx1, by1], outline=border_col, width=2)
            best_crop = crop_rs

        if best_crop is not None:
            px = ox + (cell_w - best_crop.size[0]) // 2
            py = oy + (cell_h - best_crop.size[1]) // 2
            canvas.paste(best_crop, (px, py))

        d_cell = ImageDraw.Draw(canvas)
        d_cell.rectangle([ox + 1, oy + 1, ox + cell_w - 2, oy + cell_h - 2], outline=border_col, width=2)
        tag = f"#{idx_c + 1}"
        tw = 36 if idx_c + 1 >= 10 else 28
        d_cell.rectangle([ox + 3, oy + 3, ox + 3 + tw, oy + 29], fill=(0, 0, 0), outline=border_col, width=2)
        d_cell.text((ox + 7, oy + 5), tag, fill=(255, 255, 0), font=f_tag)

    canvas.save(out_path, quality=92)
    return out_path


def render_finalist_wide_context(
    clusters, finalist_0based, all_triples, axis_inv, info, img_cache, out_path,
    dep_cache=None, scan_cap=60,
):
    """Pass 2 专用：从全场景为每位决赛候选筛选最多 2 个不同方位的清晰视角，渲染 2xK 广角高清无遮挡原色特写对比图。"""
    n = len(finalist_0based)
    if n == 0 or not all_triples:
        return None
    if len(all_triples) > int(scan_cap):
        pos = np.round(np.linspace(0, len(all_triples) - 1, int(scan_cap))).astype(int)
        scan_triples = [all_triples[int(i)] for i in pos]
    else:
        scan_triples = all_triples

    dep_cache = dep_cache if dep_cache is not None else {}
    W_i = int(info.get('colorWidth', 640))
    H_i = int(info.get('colorHeight', 480))
    cell_w, cell_h = 380, 290
    top_h = 30
    use_row_grid = (n >= 3)
    if use_row_grid:
        canvas = Image.new('RGB', (2 * cell_w, n * cell_h + top_h), (18, 18, 18))
    else:
        canvas = Image.new('RGB', (n * cell_w, 2 * cell_h + top_h), (18, 18, 18))
    d_top = ImageDraw.Draw(canvas)
    f_hdr = load_font(15)
    f_tag = load_font(20)
    ids_label = ", ".join(f"#{i + 1}" for i in finalist_0based)
    layout_tag = "Left=V1 Right=V2" if use_row_grid else "Top=V1 Bottom=V2"
    d_top.text(
        (10, 6),
        f"2-View Wide-Context HD Crops (Finalists {ids_label}, {layout_tag}, Unmasked RGB + 2.2x Context)",
        fill=(235, 235, 235),
        font=f_hdr,
    )

    def _draw_view_crop(rgb_p, box_xyxy, border_col, tag_text, ox, oy):
        best_crop = None
        if rgb_p is not None and box_xyxy is not None:
            im = img_cache.get(rgb_p)
            if im is None:
                im = Image.open(rgb_p).convert('RGB')
                img_cache[rgb_p] = im
            W, H = im.size
            x0, y0, x1, y1 = box_xyxy
            bw, bh = max(24, x1 - x0), max(24, y1 - y0)
            pad_x, pad_y = int(bw * 0.65) + 30, int(bh * 0.65) + 30
            cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            cx1, cy1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
            crop = im.crop((cx0, cy0, cx1, cy1))
            cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
            scale = min((cell_w - 8) / cw, (cell_h - 8) / ch)
            nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
            crop_rs = crop.resize((nw, nh), Image.BILINEAR)
            bx0 = int((x0 - cx0) * scale)
            by0 = int((y0 - cy0) * scale)
            bx1 = int((x1 - cx0) * scale)
            by1 = int((y1 - cy0) * scale)
            dc = ImageDraw.Draw(crop_rs)
            dc.rectangle([bx0, by0, bx1, by1], outline=border_col, width=3)
            best_crop = crop_rs

        if best_crop is not None:
            px = ox + (cell_w - best_crop.size[0]) // 2
            py = oy + (cell_h - best_crop.size[1]) // 2
            canvas.paste(best_crop, (px, py))

        d_cell = ImageDraw.Draw(canvas)
        d_cell.rectangle([ox + 1, oy + 1, ox + cell_w - 2, oy + cell_h - 2], outline=border_col, width=3)
        tw = max(48, len(tag_text) * 12 + 12)
        d_cell.rectangle([ox + 4, oy + 4, ox + 4 + tw, oy + 32], fill=(0, 0, 0), outline=border_col, width=2)
        d_cell.text((ox + 9, oy + 6), tag_text, fill=(255, 255, 0), font=f_tag)

    axis = np.linalg.inv(axis_inv)
    for slot_i, idx_c in enumerate(finalist_0based):
        c = clusters[idx_c]
        pts = c['pts_aligned']
        obj_xy = np.asarray(c['bbox'][:2], dtype=np.float64)
        cands_v = []
        for s_i, (rgb_p, dep_p, T_d2w) in enumerate(scan_triples):
            if rgb_p in dep_cache:
                dep_m = dep_cache[rgb_p]
            else:
                dep_m = None
                if os.path.exists(dep_p):
                    d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
                    if d_raw is not None:
                        dep_m = d_raw.astype(np.float32) / 1000.0
                dep_cache[rgb_p] = dep_m
            u, v, _ = project_aligned_to_frame(pts, T_d2w, axis_inv, info, depth_m=dep_m)
            if len(u) < 5:
                continue
            x0, y0, x1, y1 = int(u.min()), int(v.min()), int(u.max()), int(v.max())
            bw, bh = max(1, x1 - x0), max(1, y1 - y0)
            min_margin = min(x0, y0, W_i - 1 - x1, H_i - 1 - y1)
            area_frac = float(bw * bh) / max(1.0, float(W_i * H_i))
            border_ok = 1.0 if min_margin >= 15 else (0.65 if min_margin >= 4 else 0.30)
            size_ok = 1.0 if (bw >= 24 and bh >= 24 and area_frac <= 0.85) else (0.55 if (bw >= 12 and bh >= 12) else 0.15)
            score = float(len(u)) * border_ok * size_ok
            cam_w = T_d2w[:3, 3]
            cam_al = (axis @ np.array([cam_w[0], cam_w[1], cam_w[2], 1.0], dtype=np.float64))[:2]
            az = math.atan2(float(cam_al[1] - obj_xy[1]), float(cam_al[0] - obj_xy[0]))
            cands_v.append((score, s_i, az, rgb_p, (x0, y0, x1, y1)))

        cands_v.sort(key=lambda x: x[0], reverse=True)
        v1 = cands_v[0] if cands_v else None
        v2 = None
        if len(cands_v) >= 2 and v1 is not None:
            for item in cands_v[1:]:
                d_az = abs(math.atan2(math.sin(item[2] - v1[2]), math.cos(item[2] - v1[2])))
                if d_az >= math.radians(25.0) or abs(item[1] - v1[1]) >= 4:
                    v2 = item
                    break
            if v2 is None:
                v2 = cands_v[1]

        if use_row_grid:
            ox1, oy1 = 0, top_h + slot_i * cell_h
            ox2, oy2 = cell_w, top_h + slot_i * cell_h
        else:
            ox1, oy1 = slot_i * cell_w, top_h
            ox2, oy2 = slot_i * cell_w, top_h + cell_h
        border_col = COLORS[idx_c % len(COLORS)]
        if v1 is not None:
            _draw_view_crop(v1[3], v1[4], border_col, f"#{idx_c + 1} V1", ox1, oy1)
        else:
            _draw_view_crop(None, None, border_col, f"#{idx_c + 1} V1", ox1, oy1)
        if v2 is not None:
            _draw_view_crop(v2[3], v2[4], border_col, f"#{idx_c + 1} V2", ox2, oy2)
        else:
            _draw_view_crop(v1[3] if v1 else None, v1[4] if v1 else None, border_col, f"#{idx_c + 1} V2", ox2, oy2)

    canvas.save(out_path, quality=92)
    return out_path


def refine_target_bbox_multiview(
    proc, model, win_cluster, target_cls, all_triples, info, axis, sc_data=None,
    k_views=12, thresh_refine=0.45, q_low=0.0, q_high=100.0, tail_jump_ratio=0.0,
    min_ov_orig=0.55, min_vol_ratio=0.75, max_vol_ratio=1.65,
):
    """Stage 3：仅围绕后端最终胜出目标做全视角方位分散抽帧 + SAM3 分割 + 严格 3D 实例锁定补全精修。"""
    from agent.tools.diag_candidates import _mask_to_np
    from agent.tools.sub_tools import segment_mask

    orig_bbox = win_cluster['bbox']
    orig_pts = win_cluster.get('pts_aligned')
    view_indices, view_meta = select_diverse_target_views(
        orig_bbox, all_triples, axis, info, k_views=k_views,
    )
    if not view_indices:
        return orig_bbox, orig_pts, {'refined': False, 'reason': 'no_views', 'views_used': 0, 'n_accepted': 0}

    fp_cache = sc_data['fp_cache'] if sc_data is not None else {}
    img_cache = sc_data['img_cache'] if sc_data is not None else {}
    orig_b = np.asarray(orig_bbox, dtype=np.float64).reshape(6)
    orig_vol = max(float(np.prod(np.maximum(orig_b[3:], 1e-3))), 1e-4)
    exp_min = orig_b[:3] - orig_b[3:] * 0.5 - 0.12
    exp_max = orig_b[:3] + orig_b[3:] * 0.5 + 0.12

    extra_pts_list = []
    for f_i in view_indices:
        rgb_p, dep_p, T_d2w = all_triples[int(f_i)]
        img = img_cache.get(rgb_p)
        if img is None:
            img = Image.open(rgb_p).convert('RGB')
            if sc_data is not None and len(img_cache) < 120:
                img_cache[rgb_p] = img
        _, res = _stage_call('sam3', segment_mask, proc, model, img, target_cls, thresh_refine)
        ms = res.get('masks') if isinstance(res, dict) else None
        if ms is None or len(ms) == 0:
            continue
        fp = fp_cache.get(rgb_p)
        if fp is None:
            fp = _safe_frame_points(rgb_p, dep_p, T_d2w, info, axis)
            if sc_data is not None and len(fp_cache) < 120:
                fp_cache[rgb_p] = fp
        if fp is None:
            continue
        pts_w, ui, vi, ch, cw = fp

        best_pts = None
        best_ov = -1.0
        for sid in range(len(ms)):
            m = _mask_to_np(ms[sid])
            if m is None or m.sum() < 50:
                continue
            if m.shape[0] != ch or m.shape[1] != cw:
                m = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
            sel = m[vi, ui]
            if sel.sum() < 20:
                continue
            pts_m = pts_w[sel]
            ov = float(np.all((pts_m >= exp_min) & (pts_m <= exp_max), axis=1).mean())
            pmn, pmx = pts_m.min(axis=0), pts_m.max(axis=0)
            vol_r = float(np.prod(np.maximum(pmx - pmn, 1e-3))) / orig_vol
            if vol_r <= 2.5 and ov > best_ov:
                best_ov = ov
                best_pts = pts_m.astype(np.float32)
        if best_pts is not None:
            extra_pts_list.append(best_pts)

    ref_bbox, ref_pts, ref_meta = fuse_and_refine_target_points(
        orig_pts, orig_bbox, extra_pts_list,
        q_low=q_low, q_high=q_high, tail_jump_ratio=tail_jump_ratio, min_new_views=2,
        min_ov_orig=min_ov_orig, min_vol_ratio=min_vol_ratio, max_vol_ratio=max_vol_ratio,
    )
    ref_meta['views_used'] = len(view_indices)
    ref_meta['azimuth_span_deg'] = view_meta.get('azimuth_span_deg', 0.0)
    return ref_bbox, ref_pts, ref_meta


def complete_target_bbox_core_projection(
    proc, model, win_cluster, target_cls, all_triples, info, axis,
    pts_scene=None, sc_data=None, k_views=32, scan_cap=90, thresh=0.45,
    use_floor_grounding=False, min_accept_ratio=0.42, min_vol_ratio=0.55, max_vol_ratio=3.5,
    preserve_orig_bbox=False, max_xy_ratio=3.5,
):
    """v5.0 Pillar 1：将选中目标真实表面的 3D 核心点反投影回全场景无遮挡帧，做 2D 核心像素锁定与高密度重建，并辅以局部 RGB-D 地面物理接地。"""
    from agent.tools.diag_candidates import _mask_to_np
    from agent.tools.sub_tools import segment_mask

    orig_bbox = win_cluster['bbox']
    orig_pts = win_cluster.get('pts_aligned')
    orig_b = np.asarray(orig_bbox, dtype=np.float64).reshape(6)
    orig_vol = max(float(np.prod(np.maximum(orig_b[3:], 1e-3))), 1e-4)
    orig_max_ext = max(float(np.max(orig_b[3:])), 0.15)
    core_pts = extract_core_seed_points(orig_pts, orig_bbox, max_pts=64)

    if not all_triples:
        return orig_bbox, orig_pts, {
            'refined': False, 'core_refined': False, 'floor_grounded': False,
            'core_bbox': orig_bbox, 'reason': 'no_frames', 'views_used': 0, 'n_accepted': 0,
        }

    if len(all_triples) > int(scan_cap):
        scan_pos = np.round(np.linspace(0, len(all_triples) - 1, int(scan_cap))).astype(int).tolist()
    else:
        scan_pos = list(range(len(all_triples)))

    axis_inv = np.linalg.inv(axis)
    W_i, H_i = int(info.get('colorWidth', 640)), int(info.get('colorHeight', 480))
    dep_cache = sc_data['dep_cache'] if sc_data is not None else {}
    img_cache = sc_data['img_cache'] if sc_data is not None else {}
    fp_cache = sc_data['fp_cache'] if sc_data is not None else {}
    min_core_vis = max(4, int(0.15 * len(core_pts)))

    obj_xy = orig_b[:2]
    vis_cands = []
    for f_i in scan_pos:
        rgb_p, dep_p, T_d2w = all_triples[int(f_i)]
        if rgb_p in dep_cache:
            dep_m = dep_cache[rgb_p]
        else:
            dep_m = None
            if os.path.exists(dep_p):
                d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
                if d_raw is not None:
                    dep_m = d_raw.astype(np.float32) / 1000.0
            if sc_data is not None and len(dep_cache) < 200:
                dep_cache[rgb_p] = dep_m
        u_c, v_c, _ = project_aligned_to_frame(core_pts, T_d2w, axis_inv, info, depth_m=dep_m, z_tol=0.25)
        if len(u_c) < min_core_vis:
            continue
        ux0, uy0, ux1, uy1 = int(u_c.min()), int(v_c.min()), int(u_c.max()), int(v_c.max())
        margin = min(ux0, uy0, W_i - 1 - ux1, H_i - 1 - uy1)
        if margin < 8 and len(u_c) < max(8, int(0.35 * len(core_pts))):
            continue
        cam_w = T_d2w[:3, 3]
        cam_al = (axis @ np.array([cam_w[0], cam_w[1], cam_w[2], 1.0], dtype=np.float64))[:2]
        az = math.atan2(float(cam_al[1] - obj_xy[1]), float(cam_al[0] - obj_xy[0]))
        dist = float(np.linalg.norm(cam_al - obj_xy))
        vis_cands.append((int(f_i), az, dist, len(u_c), u_c, v_c))

    if not vis_cands:
        core_bbox = orig_bbox
        core_pts_out = orig_pts
        core_meta = {'refined': False, 'reason': 'no_core_visible_frames', 'n_accepted': 0}
        view_indices = []
        az_span = 0.0
    else:
        # 贪心最远方位角选帧，优先保证环绕不同视角全覆盖
        vis_cands.sort(key=lambda x: (x[3], -abs(x[2] - 2.2)), reverse=True)
        chosen = [vis_cands[0]]
        used_c = {0}
        k_lim = min(int(k_views), len(vis_cands))
        while len(chosen) < k_lim:
            best_j = -1
            best_sc = (-1.0, -1)
            for j, item in enumerate(vis_cands):
                if j in used_c:
                    continue
                min_ang = min(
                    abs(math.atan2(math.sin(item[1] - ch[1]), math.cos(item[1] - ch[1])))
                    for ch in chosen
                )
                sc_j = (round(min_ang, 3), item[3])
                if sc_j > best_sc:
                    best_sc = sc_j
                    best_j = j
            if best_j < 0:
                break
            used_c.add(best_j)
            chosen.append(vis_cands[best_j])

        view_indices = [x[0] for x in chosen]
        angs = sorted(x[1] for x in chosen)
        if len(angs) >= 2:
            gaps = [angs[(i + 1) % len(angs)] - angs[i] + (2 * math.pi if i == len(angs) - 1 else 0.0) for i in range(len(angs))]
            az_span = round(math.degrees(2 * math.pi - max(gaps)), 1)
        else:
            az_span = 0.0

        orig_pts_arr = np.asarray(orig_pts, dtype=np.float32) if orig_pts is not None and len(orig_pts) >= 15 else None
        locked_pts_list = []
        for f_i, _, _, _, u_c, v_c in chosen:
            rgb_p, dep_p, T_d2w = all_triples[int(f_i)]
            img = img_cache.get(rgb_p)
            if img is None:
                img = Image.open(rgb_p).convert('RGB')
                if sc_data is not None and len(img_cache) < 160:
                    img_cache[rgb_p] = img
            _, res = _stage_call('sam3', segment_mask, proc, model, img, target_cls, thresh)
            ms = res.get('masks') if isinstance(res, dict) else None
            sc = res.get('scores') if isinstance(res, dict) else None
            if ms is None or len(ms) == 0:
                _, res = _stage_call('sam3', segment_mask, proc, model, img, target_cls, max(0.30, float(thresh) - 0.10))
                ms = res.get('masks') if isinstance(res, dict) else None
                sc = res.get('scores') if isinstance(res, dict) else None
            if ms is None or len(ms) == 0:
                continue

            fp = fp_cache.get(rgb_p)
            if fp is None:
                fp = _safe_frame_points(rgb_p, dep_p, T_d2w, info, axis)
                if sc_data is not None and len(fp_cache) < 160:
                    fp_cache[rgb_p] = fp
            if fp is None:
                continue
            pts_w, ui, vi, ch, cw = fp

            best_pts = None
            best_key = (-1.0, -1, -1.0)
            for sid in range(len(ms)):
                m = _mask_to_np(ms[sid])
                if m is None or m.sum() < 50:
                    continue
                if m.shape[0] != ch or m.shape[1] != cw:
                    m = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                u_clip = np.clip(u_c, 0, cw - 1)
                v_clip = np.clip(v_c, 0, ch - 1)
                hit_cnt = int(m[v_clip, u_clip].sum())
                hit_frac = hit_cnt / float(max(1, len(u_c)))
                if not (hit_frac >= 0.35 or (hit_cnt >= 3 and hit_frac >= 0.25)):
                    continue
                sel = m[vi, ui]
                if sel.sum() < 20:
                    continue
                pts_m = pts_w[sel]
                pmn, pmx = pts_m.min(axis=0), pts_m.max(axis=0)
                pext = pmx - pmn
                max_ext = float(np.max(pext))
                vol_m = float(np.prod(np.maximum(pext, 1e-3)))
                if max_ext > max(3.5, 3.0 * orig_max_ext) or vol_m > max(4.5 * orig_vol, 1.5):
                    continue
                if orig_pts_arr is not None:
                    in_m = float(np.all((orig_pts_arr >= pmn - 0.18) & (orig_pts_arr <= pmx + 0.18), axis=1).mean())
                    if in_m < 0.20:
                        continue
                s_val = float(sc[sid]) if sc is not None and len(sc) > sid else 0.5
                key = (round(hit_frac, 2), -int(m.sum()), s_val)
                if key > best_key:
                    best_key = key
                    best_pts = pts_m.astype(np.float32)

            if best_pts is not None:
                locked_pts_list.append(best_pts)

        acc_ratio = len(locked_pts_list) / float(max(1, len(view_indices)))
        if acc_ratio < float(min_accept_ratio):
            core_bbox, core_pts_out = orig_bbox, orig_pts
            core_meta = {
                'refined': False,
                'reason': 'low_accept_ratio',
                'n_accepted': len(locked_pts_list),
                'accept_ratio': round(acc_ratio, 3),
            }
        else:
            core_bbox, core_pts_out, core_meta = reconstruct_core_locked_point_cloud(
                orig_pts, orig_bbox, locked_pts_list,
                min_views=3,
                min_vol_ratio=float(min_vol_ratio),
                max_vol_ratio=float(max_vol_ratio),
                max_xy_ratio=float(max_xy_ratio),
                min_core_retention=(0.80 if float(min_vol_ratio) >= 0.85 else 0.70),
                preserve_orig_bbox=bool(preserve_orig_bbox),
            )

    core_refined = bool(core_meta.get('refined', False))
    final_bbox = core_bbox
    floor_grounded = False
    floor_meta = {}
    if use_floor_grounding and pts_scene is not None:
        gb, fmeta = ground_bbox_to_local_floor(core_bbox, target_cls, pts_scene)
        if fmeta.get('grounded'):
            final_bbox = gb
            floor_grounded = True
        floor_meta = fmeta

    return final_bbox, core_pts_out, {
        'refined': core_refined or floor_grounded,
        'core_refined': core_refined,
        'floor_grounded': floor_grounded,
        'core_bbox': core_bbox,
        'views_used': len(view_indices),
        'n_accepted': int(core_meta.get('n_accepted', 0)),
        'azimuth_span_deg': az_span,
        'vol_ratio': core_meta.get('vol_ratio', 1.0),
        'core_ret': core_meta.get('core_ret', 1.0),
        'reason': core_meta.get('reason', '') or floor_meta.get('reason', ''),
    }


def render_room_contact_sheet(all_triples, out_path, n_tiles=16, img_cache=None):
    """v5.0 Pillar 2：为全场景均匀抽 16 帧生成 4x4 带 F1..F16 编号的房间全景缩略拼图。"""
    if not all_triples:
        return None, []
    k = min(max(1, int(n_tiles)), len(all_triples))
    pos = np.round(np.linspace(0, len(all_triples) - 1, k)).astype(int).tolist()
    seen = set()
    tile_indices = []
    for p in pos:
        if p not in seen:
            seen.add(p)
            tile_indices.append(p)
    for p in range(len(all_triples)):
        if len(tile_indices) >= k:
            break
        if p not in seen:
            seen.add(p)
            tile_indices.append(p)
    tile_indices.sort()

    cols_n = 4
    rows_n = max(1, (len(tile_indices) + cols_n - 1) // cols_n)
    tw, th = 320, 240
    canvas = Image.new('RGB', (cols_n * tw, rows_n * th), (18, 18, 18))
    f_tag = load_font(20)
    dr = ImageDraw.Draw(canvas)
    for ti, f_idx in enumerate(tile_indices):
        rgb_p = all_triples[int(f_idx)][0]
        im = img_cache.get(rgb_p) if img_cache is not None else None
        if im is None:
            im = Image.open(rgb_p).convert('RGB')
            if img_cache is not None and len(img_cache) < 160:
                img_cache[rgb_p] = im
        tile = im.resize((tw, th), Image.BILINEAR)
        r_i, c_i = divmod(ti, cols_n)
        ox, oy = c_i * tw, r_i * th
        canvas.paste(tile, (ox, oy))
        dr.rectangle([ox + 1, oy + 1, ox + tw - 2, oy + th - 2], outline=(210, 210, 210), width=1)
        lbl = f"F{ti + 1}"
        bw = 44 if ti + 1 >= 10 else 36
        dr.rectangle([ox + 4, oy + 4, ox + 4 + bw, oy + 32], fill=(0, 0, 0), outline=(255, 220, 0), width=2)
        dr.text((ox + 9, oy + 6), lbl, fill=(255, 255, 0), font=f_tag)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=90)
    return out_path, tile_indices


def run_active_visual_rescue(
    proc, model, client, desc, target_cls, all_triples, info, axis, pts_scene,
    out_img_dir, idx, sc_data=None, k_views=32, use_floor_grounding=False,
    use_core_complete=True,
):
    """v5.0 Pillar 2：当快速前端漏检或后端判定 mismatch 时，由 VLM 主动翻阅 16 宫格搜帧 + 框选单目标 + Pillar 1 核心全场景补全救援。"""
    from agent.tools.diag_candidates import _mask_to_np
    from agent.tools.sub_tools import segment_mask

    if not all_triples:
        return None, None, {'triggered': True, 'succeeded': False, 'reason': 'no_frames'}

    os.makedirs(out_img_dir, exist_ok=True)
    img_cache = sc_data['img_cache'] if sc_data is not None else {}
    fp_cache = sc_data['fp_cache'] if sc_data is not None else {}

    cs_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_cs.jpg')
    _, tile_indices = _stage_call('fusion_bev', render_room_contact_sheet, all_triples, cs_path, n_tiles=16, img_cache=img_cache)
    frame_nums, seg_prompt, why_cs = _stage_call('reason_api', ask_rescue_frames, client, cs_path, desc, n_tiles=len(tile_indices))
    seg_cls = _normalize_target_cls(seg_prompt, strip_modifiers=True) if seg_prompt else target_cls
    if not seg_cls or seg_cls == 'object':
        seg_cls = target_cls
    if not frame_nums:
        return None, None, {'triggered': True, 'succeeded': False, 'seg_prompt': seg_cls, 'reason': 'no_frames_picked'}

    f_tag = load_font(22)
    for att_i, fn in enumerate(frame_nums[:2]):
        try:
            fn_i = int(fn)
        except Exception:
            continue
        if fn_i < 1 or fn_i > len(tile_indices):
            continue
        base_f = tile_indices[fn_i - 1]
        cand_offsets = [0, -2, 2]
        picked_m = None
        picked_fp = None
        picked_frame_idx = base_f

        for off in cand_offsets:
            f_i = int(base_f) + off
            if f_i < 0 or f_i >= len(all_triples):
                continue
            rgb_p, dep_p, T_d2w = all_triples[f_i]
            img = img_cache.get(rgb_p)
            if img is None:
                img = Image.open(rgb_p).convert('RGB')
                if sc_data is not None and len(img_cache) < 160:
                    img_cache[rgb_p] = img

            masks_valid = []
            for pr_try, th_try in ((seg_cls, 0.35), (seg_cls, 0.25), (target_cls, 0.25)):
                if pr_try == target_cls and seg_cls == target_cls and th_try == 0.25 and masks_valid:
                    break
                _, res = _stage_call('sam3', segment_mask, proc, model, img, pr_try, th_try)
                ms = res.get('masks') if isinstance(res, dict) else None
                if ms is not None and len(ms) > 0:
                    W_im, H_im = img.size
                    for sid in range(len(ms)):
                        m = _mask_to_np(ms[sid])
                        if m is None or m.sum() < 50:
                            continue
                        if m.shape[0] != H_im or m.shape[1] != W_im:
                            m = cv2.resize(m.astype(np.uint8), (W_im, H_im), interpolation=cv2.INTER_NEAREST) > 0
                        masks_valid.append(m)
                    if masks_valid:
                        break
            if not masks_valid:
                continue

            fp = fp_cache.get(rgb_p)
            if fp is None:
                fp = _safe_frame_points(rgb_p, dep_p, T_d2w, info, axis)
                if sc_data is not None and len(fp_cache) < 160:
                    fp_cache[rgb_p] = fp
            if fp is None:
                continue

            # 仅画清晰无遮挡编号边框（不涂半透明遮罩），保留目标真实外观
            boxed = img.copy()
            dr = ImageDraw.Draw(boxed)
            for bi, m in enumerate(masks_valid[:10], 1):
                ys_m, xs_m = np.where(m)
                if len(xs_m) == 0:
                    continue
                x0, y0, x1, y1 = int(xs_m.min()), int(ys_m.min()), int(xs_m.max()), int(ys_m.max())
                col = COLORS[(bi - 1) % len(COLORS)]
                dr.rectangle([x0, y0, x1, y1], outline=col, width=3)
                tag = f"#{bi}"
                tw_b = 42 if bi >= 10 else 32
                dr.rectangle([x0, max(0, y0 - 26), x0 + tw_b, max(26, y0)], fill=(0, 0, 0), outline=col, width=2)
                dr.text((x0 + 4, max(2, y0 - 24)), tag, fill=(255, 255, 0), font=f_tag)

            rbox_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_rbox{att_i}.jpg')
            boxed.save(rbox_path, quality=92)
            m_pick, m_why = _stage_call('reason_api', ask_rescue_mask_pick, client, rbox_path, desc, min(len(masks_valid), 10))
            if 1 <= m_pick <= min(len(masks_valid), 10):
                picked_m = masks_valid[m_pick - 1]
                picked_fp = fp
                picked_frame_idx = f_i
                break

        if picked_m is not None and picked_fp is not None:
            pts_w, ui, vi, ch, cw = picked_fp
            m_use = picked_m
            if m_use.shape[0] != ch or m_use.shape[1] != cw:
                m_use = cv2.resize(m_use.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
            sel = m_use[vi, ui]
            if sel.sum() < 20:
                continue
            seed_raw = pts_w[sel].astype(np.float32)
            seed_pts = _clean_instance_points(seed_raw)
            if len(seed_pts) < 15:
                seed_pts = seed_raw
            seed_bbox, seed_pts = compute_robust_aabb(seed_pts, q_low=0.0, q_high=100.0, tail_jump_ratio=0.0)
            if not use_core_complete:
                return seed_bbox, seed_pts, {
                    'triggered': True,
                    'succeeded': True,
                    'seg_prompt': seg_cls,
                    'tile_picked': int(fn),
                    'frame_idx': int(picked_frame_idx),
                    'views_used': 0,
                    'n_accepted': 0,
                    'core_refined': False,
                    'floor_grounded': False,
                    'reason': why_cs,
                }
            seed_cluster = {'bbox': seed_bbox, 'pts_aligned': seed_pts, 'n_frames': 1}
            rescued_bbox, rescued_pts, c_meta = _stage_call('core_refine', complete_target_bbox_core_projection,
                proc, model, seed_cluster, seg_cls, all_triples, info, axis,
                pts_scene=pts_scene, sc_data=sc_data, k_views=k_views,
                thresh=0.35, use_floor_grounding=use_floor_grounding,
                min_accept_ratio=0.25, max_vol_ratio=8.0,
            )
            return rescued_bbox, rescued_pts, {
                'triggered': True,
                'succeeded': True,
                'seg_prompt': seg_cls,
                'tile_picked': int(fn),
                'frame_idx': int(picked_frame_idx),
                'views_used': int(c_meta.get('views_used', 0)),
                'n_accepted': int(c_meta.get('n_accepted', 0)),
                'core_refined': bool(c_meta.get('core_refined', False)),
                'floor_grounded': bool(c_meta.get('floor_grounded', False)),
                'reason': why_cs,
            }

    return None, None, {'triggered': True, 'succeeded': False, 'seg_prompt': seg_cls, 'reason': 'no_mask_picked'}


def scan_class_clusters(
    proc, model, frame_paths, frames_rgb_dep_ext, info, axis,
    cls_name, thresh=0.45, tau_vc=0.55, min_covis=2, max_clusters=8,
    sc_data=None, bbox_q_low=0.0, bbox_q_high=100.0, bbox_tail_jump=0.0,
    erode_mask_px=0, apply_mv_filter=True, dedup_iou=0.0,
    vc_linkage='average', vc_strict_depth=False, preserve_single_frame=False,
    clean_mode='strict',
    soft_tier_thresh=0.0, soft_tier_trigger_max_base=8,
    soft_tier_min_frames=2, soft_tier_mv_min_score=0.28,
    soft_tier_min_score=0.38, soft_tier_max_add=3,
    soft_max_masks_per_frame=12, return_soft_novel=False,
):
    """对给定类别名扫描指定帧列表，执行 SAM3 分割 + 抗飞点反投影 + 视角共识 3D 实例聚类（支持帧集合级缓存与 V7-1 单趟双层软阈值救援）。"""
    from agent.tools.diag_candidates import _mask_to_np
    from agent.tools.sub_tools import segment_mask
    from our_method.v7_frontend import filter_soft_tier_novel_clusters

    use_soft_tier = (float(soft_tier_thresh) > 0.0) and (float(soft_tier_thresh) < float(thresh))
    frame_key = tuple(os.path.basename(t[0]) for t in frames_rgb_dep_ext)
    cache_key = (
        cls_name,
        frame_key,
        round(float(thresh), 3),
        round(float(tau_vc), 3),
        int(min_covis),
        round(float(bbox_q_low), 2),
        round(float(bbox_q_high), 2),
        round(float(bbox_tail_jump), 3),
        int(erode_mask_px),
        bool(apply_mv_filter),
        round(float(dedup_iou), 3),
        str(vc_linkage),
        bool(vc_strict_depth),
        bool(preserve_single_frame),
        str(clean_mode),
    )
    soft_cache_key = (
        'v7_soft', cache_key,
        round(float(soft_tier_thresh), 3),
        int(soft_tier_trigger_max_base),
        int(soft_tier_min_frames),
        round(float(soft_tier_mv_min_score), 3),
        round(float(soft_tier_min_score), 3),
        int(soft_tier_max_add),
        int(soft_max_masks_per_frame),
    )
    if use_soft_tier:
        if sc_data is not None and soft_cache_key in sc_data['cls_cache']:
            cached_prim, cached_soft, frames_meta = sc_data['cls_cache'][soft_cache_key]
            out_clusters = list(cached_prim[:max_clusters]) if (max_clusters is not None and int(max_clusters) > 0) else list(cached_prim)
            if return_soft_novel:
                return out_clusters, frames_meta, list(cached_soft)
            return out_clusters, frames_meta
    elif sc_data is not None and cache_key in sc_data['cls_cache']:
        cached_pool, frames_meta = sc_data['cls_cache'][cache_key]
        out_clusters = list(cached_pool[:max_clusters]) if (max_clusters is not None and int(max_clusters) > 0) else list(cached_pool)
        if return_soft_novel:
            return out_clusters, frames_meta, []
        return out_clusters, frames_meta

    W_c, H_c = int(info['colorWidth']), int(info['colorHeight'])
    mask_nodes = []
    frames_meta = []
    primary_local_masks_per_frame = [] if use_soft_tier else None
    soft_stashed_per_frame = [] if use_soft_tier else None
    fp_cache = sc_data['fp_cache'] if sc_data is not None else {}
    dep_cache = sc_data['dep_cache'] if sc_data is not None else {}
    img_cache = sc_data['img_cache'] if sc_data is not None else {}

    erode_kernel = None
    if int(erode_mask_px) > 0:
        ksz = 2 * int(erode_mask_px) + 1
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))

    seg_thresh = float(soft_tier_thresh) if use_soft_tier else float(thresh)

    for f_i, (rgb_p, dep_p, T_d2w) in enumerate(frames_rgb_dep_ext):
        img = img_cache.get(rgb_p)
        if img is None:
            img = Image.open(rgb_p).convert('RGB')
            if sc_data is not None:
                img_cache[rgb_p] = img
        _, res = _stage_call('sam3', segment_mask, proc, model, img, cls_name, seg_thresh)
        ms = res.get('masks') if isinstance(res, dict) else None
        sc = res.get('scores') if isinstance(res, dict) else None

        if rgb_p in dep_cache:
            dep_m = dep_cache[rgb_p]
        else:
            dep_m = None
            if os.path.exists(dep_p):
                d_raw = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
                if d_raw is not None:
                    dep_m = d_raw.astype(np.float32) / 1000.0
            if sc_data is not None:
                dep_cache[rgb_p] = dep_m

        local_masks = []
        soft_stashed_f = []
        if ms is not None and len(ms) > 0:
            if rgb_p in fp_cache:
                fp = fp_cache[rgb_p]
            else:
                fp = _safe_frame_points(rgb_p, dep_p, T_d2w, info, axis)
                if sc_data is not None:
                    fp_cache[rgb_p] = fp
            if fp is not None:
                pts_w, ui, vi, ch, cw = fp
                for sid in range(len(ms)):
                    score = float(sc[sid]) if sc is not None and len(sc) > sid else 0.5
                    if use_soft_tier and score < float(soft_tier_thresh):
                        continue
                    m = _mask_to_np(ms[sid])
                    if m is None or m.sum() < 50:
                        continue
                    if m.shape[0] != ch or m.shape[1] != cw:
                        m = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0

                    if use_soft_tier and score < float(thresh):
                        # Stash lightweight soft masks; delay back-projection until AFTER primary gate!
                        soft_stashed_f.append((score, m))
                        continue

                    # 仅对 3D 反投影做轻微边界腐蚀以剔除边缘背景深度飞点，2D label_map 仍保留原始掩码
                    m_proj = m
                    m_sum = int(m.sum())
                    if erode_kernel is not None and m_sum >= 1500:
                        m_er = cv2.erode(m.astype(np.uint8), erode_kernel, iterations=1) > 0
                        if int(m_er.sum()) >= int(0.70 * m_sum) and int(m_er[vi, ui].sum()) >= 30:
                            m_proj = m_er

                    sel = m_proj[vi, ui]
                    if sel.sum() < 20:
                        sel = m[vi, ui]
                    if sel.sum() < 20:
                        continue
                    pts = pts_w[sel]
                    local_id = len(local_masks)
                    local_masks.append(m)
                    mask_nodes.append({
                        'frame_idx': f_i,
                        'local_id': local_id,
                        'pts': pts.astype(np.float32),
                        'score': score,
                    })

        if use_soft_tier:
            primary_local_masks_per_frame.append(list(local_masks))
            soft_stashed_f.sort(key=lambda t: t[0], reverse=True)
            soft_stashed_per_frame.append(soft_stashed_f[:int(soft_max_masks_per_frame)])

        lmap = build_frame_label_map(local_masks, H_c, W_c)
        frames_meta.append({
            'T_d2w': T_d2w,
            'label_map': lmap,
            'depth_m': dep_m,
            'rgb_path': rgb_p,
        })

    clusters = _stage_call('vc_cluster', cluster_masks_view_consensus,
        mask_nodes, frames_meta, axis, info,
        tau_vc=tau_vc,
        min_covis=min_covis,
        min_cluster_frames=1,
        bbox_q_low=bbox_q_low,
        bbox_q_high=bbox_q_high,
        bbox_tail_jump=bbox_tail_jump,
        dedup_iou=dedup_iou,
        linkage=vc_linkage,
        two_sided_depth=vc_strict_depth,
        distinct_pixels=vc_strict_depth,
        clean_mode=clean_mode,
    )
    for c_item in clusters:
        c_item['seg_prompt'] = cls_name
        c_item.setdefault('source_tier', 'primary')
    # 候选较多时优先保留多视角稳健实例（preserve_single_frame=True 时降权保留最多 4 个高分单帧备选，不破坏多视角序）
    if apply_mv_filter and len(clusters) > 6:
        multi_view = [c for c in clusters if int(c.get('n_frames', 1)) >= 2]
        if len(multi_view) >= 4:
            if preserve_single_frame:
                single_view = sorted(
                    [c for c in clusters if int(c.get('n_frames', 1)) < 2],
                    key=lambda c: (c.get('mean_score', 0.0), len(c.get('pts_aligned', []))),
                    reverse=True,
                )
                clusters = multi_view + single_view[:4]
            else:
                clusters = multi_view
    if sc_data is not None:
        sc_data['cls_cache'][cache_key] = (clusters, frames_meta)

    soft_novel = []
    if use_soft_tier:
        soft_gate_ok = (int(soft_tier_trigger_max_base) <= 0) or (len(clusters) <= int(soft_tier_trigger_max_base))
        has_any_soft = any(bool(sf) for sf in soft_stashed_per_frame)
        if soft_gate_ok and has_any_soft:
            soft_nodes = list(mask_nodes)
            soft_frames_meta = []
            for f_i, (rgb_p, dep_p, T_d2w) in enumerate(frames_rgb_dep_ext):
                s_local_masks = list(primary_local_masks_per_frame[f_i])
                fp = fp_cache.get(rgb_p)
                if fp is None and soft_stashed_per_frame[f_i]:
                    fp = _safe_frame_points(rgb_p, dep_p, T_d2w, info, axis)
                    if sc_data is not None:
                        fp_cache[rgb_p] = fp
                if fp is not None and soft_stashed_per_frame[f_i]:
                    pts_w, ui, vi, ch, cw = fp
                    for score_s, m_s in soft_stashed_per_frame[f_i]:
                        sel = m_s[vi, ui]
                        if sel.sum() < 20:
                            continue
                        lid_s = len(s_local_masks)
                        s_local_masks.append(m_s)
                        soft_nodes.append({
                            'frame_idx': f_i,
                            'local_id': lid_s,
                            'pts': pts_w[sel].astype(np.float32),
                            'score': float(score_s),
                        })
                s_lmap = build_frame_label_map(s_local_masks, H_c, W_c)
                soft_frames_meta.append({
                    'T_d2w': T_d2w,
                    'label_map': s_lmap,
                    'depth_m': frames_meta[f_i]['depth_m'],
                    'rgb_path': rgb_p,
                })
            unified_soft = _stage_call('vc_cluster', cluster_masks_view_consensus,
                soft_nodes, soft_frames_meta, axis, info,
                tau_vc=min(float(tau_vc), 0.50),
                min_covis=1,
                min_cluster_frames=1,
                bbox_q_low=bbox_q_low,
                bbox_q_high=bbox_q_high,
                bbox_tail_jump=bbox_tail_jump,
                dedup_iou=dedup_iou,
                linkage=vc_linkage,
                two_sided_depth=vc_strict_depth,
                distinct_pixels=vc_strict_depth,
                clean_mode=clean_mode,
            )
            for sc_item in unified_soft:
                sc_item['seg_prompt'] = cls_name
            soft_novel = filter_soft_tier_novel_clusters(
                clusters,
                unified_soft,
                iou_thresh=0.35,
                min_frames=int(soft_tier_min_frames),
                mv_min_score=float(soft_tier_mv_min_score),
                sv_min_score=float(soft_tier_min_score),
                max_add=int(soft_tier_max_add),
            )
        if sc_data is not None:
            sc_data['cls_cache'][soft_cache_key] = (clusters, soft_novel, frames_meta)

    out_clusters = list(clusters[:max_clusters]) if (max_clusters is not None and int(max_clusters) > 0) else list(clusters)
    if return_soft_novel:
        return out_clusters, frames_meta, soft_novel
    return out_clusters, frames_meta


def _safe_frame_points(rgb_p, dep_p, T_d2w, info, axis, depth_scale=1000.0):
    """纯基于 rgb/depth/T_d2w/info/axis 的安全反投影，返回 (pts_aligned, u_c, v_c, H_c, W_c)。"""
    if not os.path.exists(dep_p):
        return None
    dep = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
    if dep is None:
        return None
    T_d2w = np.asarray(T_d2w, dtype=np.float64)
    if not np.isfinite(T_d2w).all():
        return None
    z = dep.astype(np.float32) / depth_scale
    H_d, W_d = z.shape
    ys, xs = np.mgrid[0:H_d, 0:W_d]
    valid = (z > 0.1) & (z < 8.0)
    if valid.sum() < 50:
        return None
    xv, yv, zv = xs[valid].astype(np.float64), ys[valid].astype(np.float64), z[valid].astype(np.float64)
    fx_d, fy_d = float(info['fx_depth']), float(info['fy_depth'])
    cx_d, cy_d = float(info['mx_depth']), float(info['my_depth'])
    pts_d = np.stack([(xv - cx_d) * zv / fx_d, (yv - cy_d) * zv / fy_d, zv, np.ones_like(zv)], axis=-1)

    if 'colorToDepthExtrinsics' in info:
        T_d2c = np.linalg.inv(np.asarray(info['colorToDepthExtrinsics'], dtype=np.float64).reshape(4, 4))
    else:
        T_d2c = np.eye(4, dtype=np.float64)
    pts_c = (T_d2c @ pts_d.T).T[:, :3]
    zc = pts_c[:, 2]
    fx_c, fy_c = float(info['fx_color']), float(info['fy_color'])
    cx_c, cy_c = float(info['mx_color']), float(info['my_color'])
    W_c, H_c = int(info['colorWidth']), int(info['colorHeight'])
    uc = np.round(pts_c[:, 0] * fx_c / np.where(zc > 0.05, zc, 1.0) + cx_c).astype(int)
    vc = np.round(pts_c[:, 1] * fy_c / np.where(zc > 0.05, zc, 1.0) + cy_c).astype(int)
    ok = (zc > 0.05) & (uc >= 0) & (uc < W_c) & (vc >= 0) & (vc < H_c)
    if ok.sum() < 30:
        return None
    pts_w = (T_d2w @ pts_d[ok].T).T[:, :3]
    pts_h = np.hstack([pts_w, np.ones((len(pts_w), 1), dtype=np.float64)])
    pts_al = (np.asarray(axis, dtype=np.float64) @ pts_h.T).T[:, :3].astype(np.float32)
    return pts_al, uc[ok], vc[ok], H_c, W_c


def select_monotonic_with_m2(
    base_clusters,
    m2_novel_clusters,
    anchor_clusters_by_cls=None,
    use_landmark_rank=True,
    base_keep=10,
    max_clusters=14,
    landmark_weight=0.75,
    dist_sigma=1.5,
    m2_max_add=0,
    m2_min_score=0.0,
):
    """严格单调零回退 M2 扩展排序：先锁定 base_clusters 前 max_clusters 槽位，仅用剩余空槽按多视角与地标优先级填充 M2 新簇。"""
    cap = int(max_clusters) if (max_clusters is not None and int(max_clusters) > 0) else 0
    if use_landmark_rank:
        base_ranked = rank_clusters_monotonic_augment(
            base_clusters,
            anchor_clusters_by_cls=anchor_clusters_by_cls,
            base_keep=base_keep,
            max_clusters=max_clusters,
            landmark_weight=landmark_weight,
            dist_sigma=dist_sigma,
        )
    else:
        base_ranked = list(base_clusters[:cap]) if cap > 0 else list(base_clusters)

    if m2_novel_clusters:
        m2_pool = list(m2_novel_clusters)
        if float(m2_min_score) > 0.0:
            m2_pool = [
                c for c in m2_pool
                if int(c.get('n_frames', 1)) >= 2 or float(c.get('mean_score', 0.0)) >= float(m2_min_score)
            ]
        rem_slots = (cap - len(base_ranked)) if cap > 0 else len(m2_pool)
        if int(m2_max_add) > 0:
            eff_slots = min(rem_slots, int(m2_max_add))
        else:
            eff_slots = rem_slots
        if eff_slots > 0 and m2_pool:
            m2_mv = [c for c in m2_pool if int(c.get('n_frames', 1)) >= 2]
            m2_sv = [c for c in m2_pool if int(c.get('n_frames', 1)) < 2]

            def _rank_m2_tier(tier):
                if not tier:
                    return []
                if use_landmark_rank:
                    return rank_clusters_monotonic_augment(
                        tier,
                        anchor_clusters_by_cls=anchor_clusters_by_cls,
                        base_keep=0,
                        max_clusters=len(tier),
                        landmark_weight=landmark_weight,
                        dist_sigma=dist_sigma,
                    )
                return sorted(
                    tier,
                    key=lambda c: (int(c.get('n_frames', 1)), float(c.get('mean_score', 0.0)), len(c.get('pts_aligned', []))),
                    reverse=True,
                )

            m2_ordered = _rank_m2_tier(m2_mv) + _rank_m2_tier(m2_sv)
            base_ranked.extend(m2_ordered[:eff_slots])
    return base_ranked


def select_complementary_view_frame(
    gallery_frames_meta, inst_dict, order, best_frame, axis_inv, info, axis,
    min_angle_deg=25.0, max_angle_deg=95.0,
):
    """Select a diverse same-half-space (<=115 deg) viewpoint with high candidate visibility."""
    if not gallery_frames_meta or best_frame is None:
        return None
    cam_pos_a, fwd_a, _ = compute_heading_basis(best_frame['T'], axis, info=info)
    best_vis = max(1, int(best_frame.get('vis', 1)))
    cands = []
    for fm in gallery_frames_meta:
        if fm['rgb_path'] == best_frame['rgb_path']:
            continue
        T_d2w = fm['T_d2w']
        dep_m = fm.get('depth_m')
        projs, vis_cnt, tot_pts = {}, 0, 0
        for cid in order:
            u, v, _ = project_aligned_to_frame(inst_dict[cid]['pts_aligned'], T_d2w, axis_inv, info, depth_m=dep_m)
            projs[cid] = (u, v)
            if len(u) >= 20:
                vis_cnt += 1
            tot_pts += min(len(u), 300)
        cam_pos_b, fwd_b, _ = compute_heading_basis(T_d2w, axis, info=info)
        dot_f = float(np.clip(np.dot(fwd_a, fwd_b), -1.0, 1.0))
        ang_deg = float(math.degrees(math.acos(dot_f)))
        cam_shift = float(np.linalg.norm(cam_pos_b[:2] - cam_pos_a[:2]))
        cands.append({
            'rgb_path': fm['rgb_path'],
            'T': T_d2w,
            'projs': projs,
            'vis': vis_cnt,
            'tot': tot_pts,
            'angle_deg': ang_deg,
            'cam_shift': cam_shift,
        })
    pri = [
        c for c in cands
        if min_angle_deg <= c['angle_deg'] <= max_angle_deg and c['vis'] >= max(2, int(0.6 * best_vis))
    ]
    if pri:
        return max(pri, key=lambda c: (c['vis'], -abs(c['angle_deg'] - 55.0), c['tot']))
    fb1 = [
        c for c in cands
        if 15.0 <= c['angle_deg'] <= 115.0 and c['vis'] >= max(2, int(0.5 * best_vis))
    ]
    if fb1:
        return max(fb1, key=lambda c: (c['vis'], c['cam_shift'], c['tot']))
    fb2 = [
        c for c in cands
        if c['angle_deg'] <= 115.0 and c['cam_shift'] >= 0.35 and c['vis'] >= 2
    ]
    if fb2:
        return max(fb2, key=lambda c: (c['vis'], c['cam_shift'], c['tot']))
    return None


def _render_fp_overlay_image(frame_dict, order, out_path, f_badge):
    """Render first-person RGB view with candidate point overlays, boxes, and #1..#N badges."""
    base = Image.open(frame_dict['rgb_path']).convert('RGB')
    over = base.copy()
    dr = ImageDraw.Draw(over)
    for i, cid in enumerate(order):
        u, v = frame_dict['projs'][cid]
        if len(u) < 20:
            continue
        c = COLORS[i % len(COLORS)]
        for du in range(-1, 2):
            for dv in range(-1, 2):
                dr.point(list(zip((u + du).tolist(), (v + dv).tolist())), fill=c)
        dr.rectangle([int(u.min()), int(v.min()), int(u.max()), int(v.max())], outline=c, width=3)
    fp_img = Image.blend(base, over, 0.55)
    d2 = ImageDraw.Draw(fp_img)
    for i, cid in enumerate(order):
        u, v = frame_dict['projs'][cid]
        if len(u) < 20:
            continue
        tx, ty = float(u.mean()), float(np.percentile(v, 5))
        d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
        d2.text((tx - 8, ty - 12), str(i + 1), fill=(255, 255, 0), font=f_badge)
    fp_img.save(out_path, quality=92)
    return fp_img


def _dump_candidate_pool(
    dump_pool_dir, idx, scene, desc, target_cls, anchor_classes, explicit_anchors,
    clusters, anchor_clusters_by_cls, sc_data, info, axis, best_frame=None, alt_frame=None,
    fp_path=None, gal_path=None,
):
    """Persist frozen frontend 3D candidate pool (strictly GT-free) for zero-SAM matched-pool ablation."""
    import shutil
    os.makedirs(dump_pool_dir, exist_ok=True)
    imgs_sub = os.path.join(dump_pool_dir, 'imgs')
    os.makedirs(imgs_sub, exist_ok=True)

    fp_rel = ''
    if fp_path and os.path.exists(fp_path):
        fp_dst = os.path.join(imgs_sub, f'q{int(idx):03d}_fp.jpg')
        if os.path.abspath(fp_path) != os.path.abspath(fp_dst):
            shutil.copy2(fp_path, fp_dst)
        fp_rel = os.path.join('imgs', f'q{int(idx):03d}_fp.jpg')

    gal_rel = ''
    if gal_path and os.path.exists(gal_path):
        gal_dst = os.path.join(imgs_sub, f'q{int(idx):03d}_gal.jpg')
        if os.path.abspath(gal_path) != os.path.abspath(gal_dst):
            shutil.copy2(gal_path, gal_dst)
        gal_rel = os.path.join('imgs', f'q{int(idx):03d}_gal.jpg')

    npz_payload = {'axis': np.asarray(axis, dtype=np.float64)}
    pts_sc = sc_data.get('pts_scene')
    cols_sc = sc_data.get('cols_scene')
    if pts_sc is not None and len(pts_sc) > 0:
        if len(pts_sc) > 80000:
            sub_idx = np.linspace(0, len(pts_sc) - 1, 80000, dtype=int)
            pts_sc = pts_sc[sub_idx]
            cols_sc = cols_sc[sub_idx] if (cols_sc is not None and len(cols_sc) == len(sc_data['pts_scene'])) else cols_sc
        npz_payload['pts_scene'] = np.asarray(pts_sc, dtype=np.float32)
        if cols_sc is not None:
            npz_payload['cols_scene'] = np.asarray(cols_sc, dtype=np.uint8)
    else:
        npz_payload['pts_scene'] = np.zeros((0, 3), dtype=np.float32)
        npz_payload['cols_scene'] = np.zeros((0, 3), dtype=np.uint8)

    if best_frame is not None and best_frame.get('T') is not None:
        npz_payload['T_best'] = np.asarray(best_frame['T'], dtype=np.float64)
    if alt_frame is not None and alt_frame.get('T') is not None:
        npz_payload['T_alt'] = np.asarray(alt_frame['T'], dtype=np.float64)

    clusters_meta = []
    for k_c, c in enumerate(clusters):
        cpts = np.asarray(c.get('pts_aligned', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
        if len(cpts) > 2000:
            cpts = cpts[np.linspace(0, len(cpts) - 1, 2000, dtype=int)]
        npz_payload[f'c_{k_c}_pts'] = cpts
        c_meta = {
            'bbox': [float(x) for x in c['bbox']],
            'n_frames': int(c.get('n_frames', 1)),
            'mean_score': float(c.get('mean_score', 0.0)),
            'seg_prompt': str(c.get('seg_prompt', target_cls)),
        }
        if 'landmark_score' in c:
            c_meta['landmark_score'] = float(c['landmark_score'])
        if 'source_tier' in c:
            c_meta['source_tier'] = str(c['source_tier'])
        if 'is_soft_tier' in c:
            c_meta['is_soft_tier'] = bool(c['is_soft_tier'])
        if 'fg_score' in c:
            c_meta['fg_score'] = float(c['fg_score'])
        clusters_meta.append(c_meta)

    anchors_meta = []
    a_idx = 0
    for acls in anchor_classes:
        for ac in anchor_clusters_by_cls.get(acls, []):
            apts = np.asarray(ac.get('pts_aligned', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
            if len(apts) > 2000:
                apts = apts[np.linspace(0, len(apts) - 1, 2000, dtype=int)]
            npz_payload[f'a_{a_idx}_pts'] = apts
            anchors_meta.append({'label': str(acls), 'bbox': [float(x) for x in ac['bbox']]})
            a_idx += 1

    npz_path = os.path.join(dump_pool_dir, f'pool_q{int(idx):03d}.npz')
    np.savez_compressed(npz_path, **npz_payload)

    info_clean = {}
    for k_i, v_i in (info or {}).items():
        if isinstance(v_i, np.ndarray):
            info_clean[k_i] = v_i.tolist()
        elif isinstance(v_i, (int, float, str, bool, list)):
            info_clean[k_i] = v_i
        else:
            try:
                info_clean[k_i] = float(v_i)
            except Exception:
                info_clean[k_i] = str(v_i)

    meta = {
        'idx': int(idx),
        'scene_id': str(scene),
        'description': str(desc),
        'target_cls': str(target_cls),
        'anchors': list(anchor_classes),
        'explicit_anchors': list(explicit_anchors),
        'clusters_meta': clusters_meta,
        'anchors_meta': anchors_meta,
        'info': info_clean,
        'rgb_best': best_frame.get('rgb_path', '') if best_frame else '',
        'rgb_alt': alt_frame.get('rgb_path', '') if alt_frame else '',
        'fp_img': fp_rel,
        'gal_img': gal_rel,
        'npz_file': f'pool_q{int(idx):03d}.npz',
    }
    json_path = os.path.join(dump_pool_dir, f'pool_q{int(idx):03d}.json')
    with open(json_path, 'w', encoding='utf-8') as fj:
        json.dump(meta, fj, ensure_ascii=False, indent=2)


@_profile_query
def run_single_query_e2e(
    idx, scene, desc, gt_bbox,
    proc, model, client,
    scene_dir, frames_root, out_img_dir,
    scene_cache, k_frames=24, thresh=0.45, tau_vc=0.55,
    max_clusters=14, base_keep=10, use_gallery=True,
    coarse_frames=0, coarse_res=384, coarse_batch=4,
    fallback_coarse_frames=64,
    bbox_q_low=0.0, bbox_q_high=100.0, bbox_tail_jump=0.0, erode_mask_px=0,
    use_landmark_rank=True, landmark_weight=0.75, anchor_frames=16,
    reserve_robust=5, oracle_only=False, parsed_override=None,
    use_two_pass=True, use_target_refine=True, refine_views=12, refine_thresh=0.45,
    refine_max_orig_frames=4, use_core_complete=True, core_views=32,
    core_max_orig_frames=5, use_floor_grounding=False, use_active_rescue=True,
    use_verifier_rescue=False, vc_linkage='average', vc_strict_depth=False,
    preserve_single_frame=False, expand_extra_frames=0, expand_alias=False,
    joint_expand_frames=0, clean_mode='strict', dedup_iou=0.0,
    m2_trigger_max_base=0, m2_max_add=0, m2_min_score=0.0,
    m2_require_no_multiview=False, direct_finalist_max_n=2, no_tiebreak=False,
    subtype_broad_union=False, core_min_vol_ratio=0.55, core_max_vol_ratio=3.5,
    core_preserve_orig=False, core_max_xy_ratio=3.5,
    shortlist_max_k=3, shortlist_pad_min=2,
    dual_view_verify=False, dual_view_min_clusters=5, dual_view_always=False,
    dump_pool_dir="", dump_pool_only=False,
    soft_tier_thresh=0.0, soft_tier_trigger_max_base=8,
    soft_tier_min_frames=2, soft_tier_mv_min_score=0.28,
    soft_tier_min_score=0.38, soft_tier_max_add=3,
    v7_anchor_zoom_frames=0, v7_anchor_zoom_radius=2.5,
    v7_fg_ranker=False, v7_fg_base_keep=4,
    v7_fg_mmr_slots=2, v7_fg_mmr_lambda=0.10,
):
    from agent.tools.diag_candidates import _load_info
    from agent.tools.sub_tools import load_extrinsics
    from datasets.scanref import read_axis_alignment

    t0 = time.time()
    txt_p = os.path.join(scene_dir, scene, scene + '.txt')
    if scene not in scene_cache:
        scene_cache.clear()
        info = _load_info(txt_p)
        axis = np.asarray(read_axis_alignment(txt_p), dtype=np.float64)
        jpgs = sorted(glob.glob(os.path.join(frames_root, scene, '*.jpg')))
        all_triples = []
        for f in jpgs:
            ext = f.replace('.jpg', '.txt')
            dep = f.replace('.jpg', '.png')
            if not (os.path.exists(ext) and os.path.exists(dep)):
                continue
            T = load_extrinsics(ext)
            if hasattr(T, 'cpu'):
                T = T.cpu().numpy()
            T = np.asarray(T, dtype=np.float64)
            if np.isfinite(T).all():
                all_triples.append((f, dep, T))

        n_bg = min(24, len(all_triples))
        bg_pos = np.round(np.linspace(0, max(0, len(all_triples) - 1), n_bg)).astype(int) if n_bg > 0 else []
        bg_triples = [all_triples[int(i)] for i in bg_pos]
        pts_scene, cols_scene = _stage_call('fusion_bev', fuse_rgbd_scene_cloud, bg_triples, info, axis, max_points=180000)

        n_anc = min(max(1, int(anchor_frames)), len(all_triples))
        anc_pos = np.round(np.linspace(0, max(0, len(all_triples) - 1), n_anc)).astype(int) if n_anc > 0 else []
        anchor_triples = [all_triples[int(i)] for i in anc_pos]

        scene_cache[scene] = {
            'info': info,
            'axis': axis,
            'jpgs': jpgs,
            'all_triples': all_triples,
            'anchor_triples': anchor_triples,
            'pts_scene': pts_scene,
            'cols_scene': cols_scene,
            'fp_cache': {},
            'dep_cache': {},
            'img_cache': {},
            'cls_cache': {},
            'coarse_cache': {},
        }

    sc_data = scene_cache[scene]
    info, axis = sc_data['info'], sc_data['axis']
    all_triples = sc_data['all_triples']
    anchor_triples = sc_data['anchor_triples']
    axis_inv = np.linalg.inv(axis)

    # 1) 纯文本 Query Parse（无 GT 类别名，规范化修饰词并区分显式地标与兜底地标）
    alt_cls = ''
    if parsed_override is not None:
        target_cls = _normalize_target_cls(parsed_override.get('target_cls') or 'object', strip_modifiers=True)
        alt_raw = str(parsed_override.get('alt_target_class') or '').strip().lower()
        alt_cls = _normalize_target_cls(alt_raw, strip_modifiers=True) if alt_raw else ''
        raw_anc = [_normalize_target_cls(x, strip_modifiers=True) for x in (parsed_override.get('anchors') or []) if str(x).strip()]
        anchor_classes = []
        for x in raw_anc:
            if x and x != target_cls and x not in _BAD_ANCHORS and x != 'object' and x not in anchor_classes:
                anchor_classes.append(x)
        if not anchor_classes:
            anchor_classes = [x for x in ('table', 'door') if x != target_cls][:2]
        explicit_anchors = _extract_explicit_anchors(desc, anchor_classes, target_cls)
    else:
        target_cls, anchor_classes, explicit_anchors = _stage_call('parse_api', parse_query_targets, client, desc, return_explicit=True)
        last_alt = getattr(parse_query_targets, '_last_alt', None)
        alt_cls = last_alt[1] if isinstance(last_alt, tuple) and len(last_alt) == 2 and last_alt[0] == desc else ''

    # 2) Stage 1 前端视角选择：严格包含 v2.1 24 帧骨架的超集均匀加密（默认 24 或 48 帧）
    if int(coarse_frames) > 0 and len(all_triples) > int(k_frames):
        fine_indices, coarse_meta = coarse_scan_class_frames(
            proc, model, all_triples, target_cls,
            coarse_frames=int(coarse_frames),
            coarse_res=int(coarse_res),
            coarse_thresh=max(0.25, float(thresh) - 0.10),
            coarse_batch=int(coarse_batch),
            k_fine=int(k_frames),
            sc_data=sc_data,
        )
        fine_idx = list(fine_indices)
        fine_triples = [all_triples[i] for i in fine_idx]
    else:
        jpgs_all = sc_data['jpgs']
        base_k = min(24, int(k_frames))
        step_v21 = max(1, len(jpgs_all) // max(1, base_k))
        picked_set = set(jpgs_all[::step_v21][:base_k])
        base_idx = [i for i, t in enumerate(all_triples) if t[0] in picked_set]
        if not base_idx:
            base_idx = list(range(min(base_k, len(all_triples))))
        if int(k_frames) > len(base_idx) and len(all_triples) > len(base_idx):
            base_set = set(base_idx)
            rem_idx = [i for i in range(len(all_triples)) if i not in base_set]
            need = min(int(k_frames), len(all_triples)) - len(base_idx)
            if rem_idx and need > 0:
                extra_pos = np.round(np.linspace(0, len(rem_idx) - 1, min(need, len(rem_idx)))).astype(int)
                fine_idx = sorted(base_set | {rem_idx[int(p)] for p in extra_pos})
            else:
                fine_idx = sorted(base_set)
            fine_triples = [all_triples[i] for i in fine_idx]
        else:
            fine_idx = list(base_idx)
            fine_triples = [all_triples[i] for i in fine_idx]
        coarse_meta = {'windows': [], 'cov_ratio': 1.0, 'n_hits': 0}

    if int(joint_expand_frames) > 0 and len(all_triples) > len(fine_idx):
        j_extra = select_complementary_expansion_frames(
            all_triples, fine_idx, axis, k_extra=int(joint_expand_frames),
        )
        if j_extra:
            fine_idx = sorted(set(fine_idx) | set(j_extra))
            fine_triples = [all_triples[i] for i in fine_idx]

    # 3) Stage 1 视角共识 3D 实例聚类（含 V7-1 单趟双层软阈值救援、斜杠双名词合并与弱召回备选词兜底）
    use_v7_soft = (float(soft_tier_thresh) > 0.0) and (float(soft_tier_thresh) < float(thresh))
    soft_novel_clusters = []
    if use_v7_soft:
        raw_clusters, frames_meta, soft_novel_clusters = scan_class_clusters(
            proc, model, [t[0] for t in fine_triples], fine_triples, info, axis,
            target_cls, thresh=thresh, tau_vc=tau_vc, min_covis=2, max_clusters=None,
            sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
            bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=True,
            dedup_iou=dedup_iou, vc_linkage=vc_linkage, vc_strict_depth=vc_strict_depth,
            preserve_single_frame=preserve_single_frame, clean_mode=clean_mode,
            soft_tier_thresh=float(soft_tier_thresh),
            soft_tier_trigger_max_base=int(soft_tier_trigger_max_base),
            soft_tier_min_frames=int(soft_tier_min_frames),
            soft_tier_mv_min_score=float(soft_tier_mv_min_score),
            soft_tier_min_score=float(soft_tier_min_score),
            soft_tier_max_add=int(soft_tier_max_add),
            return_soft_novel=True,
        )
    else:
        raw_clusters, frames_meta = scan_class_clusters(
            proc, model, [t[0] for t in fine_triples], fine_triples, info, axis,
            target_cls, thresh=thresh, tau_vc=tau_vc, min_covis=2, max_clusters=None,
            sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
            bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=True,
            dedup_iou=dedup_iou, vc_linkage=vc_linkage, vc_strict_depth=vc_strict_depth,
            preserve_single_frame=preserve_single_frame, clean_mode=clean_mode,
        )
    n_primary_clusters = len(raw_clusters)
    primary_oracle_iou_val = (
        float(max((iou_3d(gt_bbox, c['bbox']) for c in raw_clusters), default=0.0))
        if ((gt_bbox is not None) and is_valid_bbox(gt_bbox)) else None
    )
    # 若阈值 0.45 没切出，自动降阈值 0.30 兜底（B7: 若 V7-1 软阈值已覆盖 <=0.30 则跳过冗余重扫）
    if (not raw_clusters) and (not (use_v7_soft and float(soft_tier_thresh) <= 0.30)):
        raw_clusters, frames_meta = scan_class_clusters(
            proc, model, [t[0] for t in fine_triples], fine_triples, info, axis,
            target_cls, thresh=0.30, tau_vc=0.45, min_covis=1, max_clusters=None,
            sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
            bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=True,
            dedup_iou=dedup_iou, vc_linkage=vc_linkage, vc_strict_depth=vc_strict_depth,
            preserve_single_frame=preserve_single_frame, clean_mode=clean_mode,
        )

    # 显式斜杠双名词（如 counter/desk）：并集补充另一名词候选并用 3D IoU >= 0.50 去重
    slash_cls = _extract_slash_partner(desc, target_cls)
    if slash_cls and slash_cls != target_cls:
        sl_clusters, _ = scan_class_clusters(
            proc, model, [t[0] for t in fine_triples], fine_triples, info, axis,
            slash_cls, thresh=max(0.35, float(thresh) - 0.05), tau_vc=tau_vc, min_covis=1, max_clusters=None,
            sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
            bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=True,
            dedup_iou=dedup_iou, vc_linkage=vc_linkage, vc_strict_depth=vc_strict_depth,
            preserve_single_frame=preserve_single_frame, clean_mode=clean_mode,
        )
        for sc_c in sl_clusters:
            if not any(iou_3d(sc_c['bbox'], ec['bbox']) >= 0.50 for ec in raw_clusters):
                raw_clusters.append(sc_c)

    # 同义/上位备选词兜底：仅当主名词零召回或无多视角稳健簇 (<2 帧) 时尝试
    fb_cls = _derive_fallback_target_cls(target_cls, desc, alt_cls=alt_cls)
    need_cls_fb = (not raw_clusters) or max(int(c.get('n_frames', 1)) for c in raw_clusters) < 2
    if need_cls_fb and fb_cls and fb_cls != target_cls and fb_cls != slash_cls:
        alt_clusters, alt_frames = scan_class_clusters(
            proc, model, [t[0] for t in fine_triples], fine_triples, info, axis,
            fb_cls, thresh=max(0.35, float(thresh) - 0.05), tau_vc=0.50, min_covis=1, max_clusters=None,
            sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
            bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=True,
            dedup_iou=dedup_iou, vc_linkage=vc_linkage, vc_strict_depth=vc_strict_depth,
            preserve_single_frame=preserve_single_frame, clean_mode=clean_mode,
        )
        if alt_clusters and (
            not raw_clusters
            or max(int(c.get('n_frames', 1)) for c in alt_clusters) > max(int(c.get('n_frames', 1)) for c in raw_clusters)
            or (len(raw_clusters) == 1 and len(alt_clusters) >= 2 and max(int(c.get('n_frames', 1)) for c in alt_clusters) >= 2)
        ):
            raw_clusters, frames_meta = alt_clusters, alt_frames

    # 严格复合子类别并集补齐（如 end table -> table, bookshelf -> shelf）：当原始簇<=5时并入高稳健多视角上位簇
    n_pre_subtype_base = len(raw_clusters)
    if subtype_broad_union and target_cls in _STRICT_SUBTYPE_UNION_MAP and len(raw_clusters) <= 5:
        broad_cls = _STRICT_SUBTYPE_UNION_MAP[target_cls]
        broad_clusters, broad_frames = scan_class_clusters(
            proc, model, [t[0] for t in fine_triples], fine_triples, info, axis,
            broad_cls, thresh=max(0.40, float(thresh) - 0.05), tau_vc=tau_vc, min_covis=2, max_clusters=None,
            sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
            bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=True,
            dedup_iou=dedup_iou, vc_linkage=vc_linkage, vc_strict_depth=vc_strict_depth,
            preserve_single_frame=False, clean_mode=clean_mode,
        )
        novel_broad = [
            bc for bc in broad_clusters
            if int(bc.get('n_frames', 1)) >= 2
            and not any(iou_3d(bc['bbox'], ec['bbox']) >= 0.45 for ec in raw_clusters)
        ]
        novel_broad.sort(
            key=lambda c: (int(c.get('n_frames', 1)), float(c.get('mean_score', 0.0)), len(c.get('pts_aligned', []))),
            reverse=True,
        )
        for nb_c in novel_broad[:4]:
            nb_c['source_tier'] = 'subtype_union'
        raw_clusters.extend(novel_broad[:4])
        if not frames_meta and broad_frames:
            frames_meta = broad_frames

    # 条件式粗到细兜底补扫：仅当 24 帧完全零命中时触发，绝不扰动原有非空查询
    if int(fallback_coarse_frames) > 0 and int(coarse_frames) == 0 and (not raw_clusters) and (not soft_novel_clusters) and len(all_triples) > int(k_frames):
        fb_idx, fb_meta = coarse_scan_class_frames(
            proc, model, all_triples, target_cls,
            coarse_frames=int(fallback_coarse_frames),
            coarse_res=int(coarse_res),
            coarse_thresh=max(0.25, float(thresh) - 0.15),
            coarse_batch=int(coarse_batch),
            k_fine=int(k_frames),
            sc_data=sc_data,
        )
        if fb_meta.get('n_hits', 0) > 0:
            fb_triples = [all_triples[i] for i in fb_idx]
            fb_clusters, fb_frames = scan_class_clusters(
                proc, model, [t[0] for t in fb_triples], fb_triples, info, axis,
                target_cls, thresh=max(0.30, float(thresh) - 0.10), tau_vc=0.45, min_covis=1, max_clusters=None,
                sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
                bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=True,
                dedup_iou=dedup_iou, vc_linkage=vc_linkage, vc_strict_depth=vc_strict_depth,
                preserve_single_frame=preserve_single_frame, clean_mode=clean_mode,
            )
            if fb_clusters:
                raw_clusters, frames_meta = fb_clusters, fb_frames
                fine_triples, coarse_meta = fb_triples, fb_meta
                fine_idx = list(fb_idx)

    # M2：仅当冻结 24 帧母池未填满指定触发阈值/空位时，按位姿互补性或 V7-2 显式锚点视锥追加盲区视角（严格零挤占、零回退）
    base_clusters = list(raw_clusters)
    cap_clusters = int(max_clusters) if (max_clusters is not None and int(max_clusters) > 0) else 0
    m2_novel_clusters = []
    m2_frames = []
    n_m2_added = 0
    v7_zoom_meta = {'n_zoom': 0, 'n_pose': 0, 'n_anchor_centers': 0}
    anchor_clusters_by_cls = {}
    m2_base_count = n_pre_subtype_base if (int(v7_anchor_zoom_frames) > 0) else len(base_clusters)
    if int(m2_trigger_max_base) > 0:
        m2_gate_ok = m2_base_count <= int(m2_trigger_max_base)
    else:
        m2_gate_ok = (cap_clusters == 0 or m2_base_count < cap_clusters)
    if m2_require_no_multiview:
        has_mv_base = any(int(c.get('n_frames', 1)) >= 2 for c in base_clusters)
        m2_gate_ok = m2_gate_ok and (not has_mv_base)
    if int(expand_extra_frames) > 0 and len(all_triples) > len(fine_triples) and m2_gate_ok:
        if int(v7_anchor_zoom_frames) > 0 and explicit_anchors:
            # B3: Early explicit-anchor scan ONLY when V7-2 anchor zoom is enabled & M2 gate fires
            for acls in explicit_anchors:
                if acls == target_cls or acls in anchor_clusters_by_cls:
                    continue
                aclusters, _ = scan_class_clusters(
                    proc, model, [t[0] for t in anchor_triples], anchor_triples, info, axis,
                    acls, thresh=0.40, tau_vc=0.50, min_covis=1, max_clusters=4,
                    sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
                    bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=False,
                )
                anchor_clusters_by_cls[acls] = aclusters
            from our_method.v7_frontend import select_v7_m2_expansion_frames
            extra_idx, v7_zoom_meta = select_v7_m2_expansion_frames(
                all_triples, fine_idx, anchor_clusters_by_cls, explicit_anchors,
                info, axis,
                k_zoom=int(v7_anchor_zoom_frames),
                zoom_radius=float(v7_anchor_zoom_radius),
                k_total_extra=int(expand_extra_frames),
            )
        else:
            extra_idx = select_complementary_expansion_frames(
                all_triples, fine_idx, axis, k_extra=int(expand_extra_frames),
            )
        if extra_idx:
            extra_triples = [all_triples[i] for i in extra_idx]
            m2_clusters, m2_frames = scan_class_clusters(
                proc, model, [t[0] for t in extra_triples], extra_triples, info, axis,
                target_cls, thresh=max(0.35, float(thresh) - 0.05), tau_vc=tau_vc, min_covis=1, max_clusters=None,
                sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
                bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=False,
                dedup_iou=dedup_iou, vc_linkage=vc_linkage, vc_strict_depth=vc_strict_depth,
                preserve_single_frame=True, clean_mode=clean_mode,
            )
            if expand_alias and fb_cls and fb_cls != target_cls:
                alias_triples = extra_triples[:min(6, len(extra_triples))]
                al_clusters, _ = scan_class_clusters(
                    proc, model, [t[0] for t in alias_triples], alias_triples, info, axis,
                    fb_cls, thresh=max(0.35, float(thresh) - 0.05), tau_vc=tau_vc, min_covis=1, max_clusters=None,
                    sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
                    bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=False,
                    dedup_iou=dedup_iou, vc_linkage=vc_linkage, vc_strict_depth=vc_strict_depth,
                    preserve_single_frame=True, clean_mode=clean_mode,
                )
                m2_clusters.extend(al_clusters)
            existing_for_m2 = list(raw_clusters) + list(soft_novel_clusters)
            for mc in m2_clusters:
                if not any(iou_3d(mc['bbox'], bc['bbox']) >= 0.35 for bc in existing_for_m2):
                    mc['source_tier'] = 'm2_zoom'
                    raw_clusters.append(mc)
                    existing_for_m2.append(mc)
                    m2_novel_clusters.append(mc)
                    n_m2_added += 1
            if not frames_meta and m2_frames:
                frames_meta = m2_frames

    has_gt = (gt_bbox is not None) and is_valid_bbox(gt_bbox)

    if (not raw_clusters) and (not soft_novel_clusters):
        if dump_pool_dir:
            _dump_candidate_pool(
                dump_pool_dir, idx, scene, desc, target_cls, anchor_classes, explicit_anchors,
                [], anchor_clusters_by_cls, sc_data, info, axis, best_frame=None, alt_frame=None, fp_path=None, gal_path=None,
            )
        if dump_pool_only and (not oracle_only):
            return {
                'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
                'status': 'pool_dumped', 'anchors': anchor_classes, 'explicit_anchors': explicit_anchors,
                'n_raw_clusters': 0, 'n_primary_clusters': 0, 'n_clusters': 0, 'n_soft_kept': 0, 'n_m2_added': n_m2_added,
                'primary_oracle_iou': 0.0 if has_gt else None,
                'raw_oracle_iou': 0.0 if has_gt else None, 'oracle_iou': 0.0 if has_gt else None,
                'pred_iou': None, 'pred_bbox': None, 'pool_dumped': True,
                'elapsed_s': round(time.time() - t0, 1),
            }
        if oracle_only:
            return {
                'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
                'status': 'oracle_only', 'anchors': anchor_classes, 'explicit_anchors': explicit_anchors,
                'n_raw_clusters': 0, 'n_primary_clusters': 0, 'n_clusters': 0, 'n_soft_kept': 0, 'n_m2_added': n_m2_added,
                'pick': 0, 'primary_oracle_iou': 0.0 if has_gt else None,
                'raw_oracle_iou': 0.0 if has_gt else None, 'oracle_iou': 0.0 if has_gt else None,
                'pred_iou': 0.0 if has_gt else None, 'pred_iou_raw': 0.0 if has_gt else None,
                'pred_iou_pre_refine': 0.0 if has_gt else None, 'pred_bbox': None, 'best_oracle_bbox': None,
                'best_oracle_source': 'none', 'pool_dumped': bool(dump_pool_dir),
                'n_coarse_hits': int(coarse_meta.get('n_hits', 0)),
                'n_fine_frames': len(fine_triples),
                'n_windows': len(coarse_meta.get('windows', [])),
                'cov_ratio': float(coarse_meta.get('cov_ratio', 0.0)),
                'why': 'oracle_only_no_clusters', 'elapsed_s': round(time.time() - t0, 1),
            }
        if use_active_rescue and (not oracle_only) and client is not None:
            r_box, _, r_meta = run_active_visual_rescue(
                proc, model, client, desc, target_cls, all_triples, info, axis,
                sc_data['pts_scene'], out_img_dir, idx, sc_data=sc_data,
                k_views=core_views, use_floor_grounding=use_floor_grounding,
                use_core_complete=use_core_complete,
            )
            if r_meta.get('succeeded') and r_box is not None:
                p_iou_r = float(iou_3d(gt_bbox, r_box)) if has_gt else None
                return {
                    'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
                    'status': 'ok',
                    'anchors': anchor_classes, 'explicit_anchors': explicit_anchors,
                    'n_raw_clusters': 0, 'n_clusters': 0, 'n_m2_added': n_m2_added, 'pick': 1,
                    'raw_oracle_iou': 0.0 if has_gt else None, 'oracle_iou': 0.0 if has_gt else None,
                    'pred_iou_pre_refine': 0.0 if has_gt else None,
                    'pred_iou_core_only': (round(p_iou_r, 4) if r_meta.get('core_refined') else 0.0) if has_gt else None,
                    'pred_iou': round(p_iou_r, 4) if has_gt else None,
                    'pred_iou_raw': p_iou_r,
                    'pred_bbox': r_box,
                    'elapsed_s': round(time.time() - t0, 1),
                    'n_coarse_hits': int(coarse_meta.get('n_hits', 0)),
                    'n_fine_frames': len(fine_triples),
                    'n_windows': len(coarse_meta.get('windows', [])),
                    'cov_ratio': float(coarse_meta.get('cov_ratio', 0.0)),
                    'two_pass_used': False, 'finalists': [], 'pass1_pick': 0, 'pass1_conf': 'none',
                    'match_quality': 'mismatch', 'rescue_triggered': True, 'rescue_succeeded': True,
                    'rescue_prompt': r_meta.get('seg_prompt', ''),
                    'refine_applied': bool(r_meta.get('core_refined') or r_meta.get('floor_grounded')),
                    'core_refined': bool(r_meta.get('core_refined', False)),
                    'floor_grounded': bool(r_meta.get('floor_grounded', False)),
                    'refine_views_used': int(r_meta.get('views_used', 0)),
                    'refine_accepted': int(r_meta.get('n_accepted', 0)),
                    'why': f"active_rescue({r_meta.get('seg_prompt', '')}): {r_meta.get('reason', '')}",
                }
        return {
            'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
            'status': 'no_clusters',
            'anchors': anchor_classes, 'explicit_anchors': explicit_anchors,
            'n_raw_clusters': 0, 'n_clusters': 0, 'n_m2_added': n_m2_added,
            'raw_oracle_iou': 0.0 if has_gt else None, 'oracle_iou': 0.0 if has_gt else None,
            'pred_iou': 0.0 if has_gt else None, 'pred_iou_raw': 0.0 if has_gt else None,
            'pred_iou_pre_refine': 0.0 if has_gt else None, 'pred_iou_core_only': 0.0 if has_gt else None,
            'pred_bbox': None, 'elapsed_s': round(time.time() - t0, 1),
            'n_coarse_hits': int(coarse_meta.get('n_hits', 0)),
            'n_fine_frames': len(fine_triples),
            'n_windows': len(coarse_meta.get('windows', [])),
            'cov_ratio': float(coarse_meta.get('cov_ratio', 0.0)),
            'two_pass_used': False, 'finalists': [], 'pass1_pick': 0, 'pass1_conf': 'none',
            'match_quality': 'mismatch', 'rescue_triggered': bool(use_active_rescue and not oracle_only), 'rescue_succeeded': False,
            'rescue_prompt': '', 'refine_applied': False, 'core_refined': False, 'floor_grounded': False,
            'refine_views_used': 0, 'refine_accepted': 0,
            'error': 'no_clusters',
        }

    all_raw_pool = list(raw_clusters) + list(soft_novel_clusters)
    n_raw_clusters = len(all_raw_pool)
    raw_oracle_iou = float(max(iou_3d(gt_bbox, c['bbox']) for c in all_raw_pool)) if has_gt else None

    # 4) 在截断前扫描全场景参照地标（无 GT，同场景按类别缓存；B1: dump_pool_dir 时扫描完整 anchor_classes！）
    anc_scan_list = list(explicit_anchors) if (oracle_only and not dump_pool_dir) else list(anchor_classes)
    if v7_fg_ranker and ('door' in anchor_classes) and ('door' not in anc_scan_list):
        anc_scan_list.append('door')
    for acls in anc_scan_list:
        if acls == target_cls or acls in anchor_clusters_by_cls:
            continue
        aclusters, _ = scan_class_clusters(
            proc, model, [t[0] for t in anchor_triples], anchor_triples, info, axis,
            acls, thresh=0.40, tau_vc=0.50, min_covis=1, max_clusters=4,
            sc_data=sc_data, bbox_q_low=bbox_q_low, bbox_q_high=bbox_q_high,
            bbox_tail_jump=bbox_tail_jump, erode_mask_px=erode_mask_px, apply_mv_filter=False,
        )
        anchor_clusters_by_cls[acls] = aclusters

    # 5) Stage 1 单调零回退扩展：若开启 V7-3 因子图排序或存在 V7-1 软层候选则使用 select_monotonic_v7，否则保持 v6.3 逐比特一致
    n_soft_kept = 0
    v7_rank_meta = {'fg_used': False, 'reason': 'legacy'}
    if v7_fg_ranker or soft_novel_clusters:
        from our_method.v7_frontend import select_monotonic_v7
        clusters, v7_rank_meta = select_monotonic_v7(
            base_clusters,
            soft_novel_clusters,
            m2_novel_clusters,
            anchor_clusters_by_cls=anchor_clusters_by_cls,
            explicit_anchors=explicit_anchors,
            description=desc,
            target_cls=target_cls,
            pts_scene=sc_data.get('pts_scene'),
            axis=axis,
            use_fg_ranker=bool(v7_fg_ranker),
            use_landmark_rank=use_landmark_rank,
            base_keep=base_keep,
            fg_base_keep=int(v7_fg_base_keep),
            max_clusters=max_clusters,
            landmark_weight=landmark_weight,
            dist_sigma=1.5,
            soft_max_add=int(soft_tier_max_add),
            m2_max_add=m2_max_add,
            m2_min_score=m2_min_score,
            mmr_slots=int(v7_fg_mmr_slots),
            mmr_lambda=float(v7_fg_mmr_lambda),
        )
        n_soft_kept = int(v7_rank_meta.get('n_soft_kept', 0))
        n_m2_kept = int(v7_rank_meta.get('n_m2_kept', 0))
    else:
        explicit_anchor_map = {
            a: anchor_clusters_by_cls[a]
            for a in explicit_anchors
            if anchor_clusters_by_cls.get(a)
        } if use_landmark_rank else None
        clusters = select_monotonic_with_m2(
            base_clusters,
            m2_novel_clusters,
            anchor_clusters_by_cls=explicit_anchor_map,
            use_landmark_rank=use_landmark_rank,
            base_keep=base_keep,
            max_clusters=max_clusters,
            landmark_weight=landmark_weight,
            dist_sigma=1.5,
            m2_max_add=m2_max_add,
            m2_min_score=m2_min_score,
        )
        n_base_kept = min(len(base_clusters), cap_clusters) if cap_clusters > 0 else len(base_clusters)
        n_m2_kept = max(0, len(clusters) - n_base_kept)
    gallery_frames_meta = list(frames_meta)
    if m2_novel_clusters and m2_frames:
        seen_rgb = {fm['rgb_path'] for fm in gallery_frames_meta}
        for fm in m2_frames:
            if fm['rgb_path'] not in seen_rgb:
                gallery_frames_meta.append(fm)
                seen_rgb.add(fm['rgb_path'])

    cluster_ious = [iou_3d(gt_bbox, c['bbox']) for c in clusters] if has_gt else [0.0 for _ in clusters]
    oracle_iou = float(max(cluster_ious)) if (has_gt and cluster_ious) else (0.0 if has_gt else None)
    best_ora_idx = int(np.argmax(cluster_ious)) if (has_gt and cluster_ious) else 0
    best_oracle_source = str(clusters[best_ora_idx].get('source_tier', 'primary')) if (has_gt and clusters) else 'none'

    def _make_oracle_only_rec(pool_dumped_flag=False):
        return {
            'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
            'status': 'oracle_only',
            'anchors': anchor_classes, 'explicit_anchors': explicit_anchors,
            'n_raw_clusters': n_raw_clusters, 'n_primary_clusters': n_primary_clusters,
            'n_clusters': len(clusters), 'n_soft_kept': n_soft_kept,
            'n_m2_added': n_m2_added, 'n_m2_kept': n_m2_kept, 'pick': 0,
            'primary_oracle_iou': round(primary_oracle_iou_val, 4) if (has_gt and primary_oracle_iou_val is not None) else None,
            'raw_oracle_iou': round(raw_oracle_iou, 4) if has_gt else None,
            'oracle_iou': round(oracle_iou, 4) if has_gt else None,
            'best_oracle_source': best_oracle_source,
            'fg_used': bool(v7_rank_meta.get('fg_used', False)),
            'v7_n_zoom_frames': int(v7_zoom_meta.get('n_zoom', 0)),
            'pool_dumped': bool(pool_dumped_flag),
            'pred_iou': 0.0 if has_gt else None, 'pred_iou_raw': 0.0 if has_gt else None,
            'pred_iou_pre_refine': 0.0 if has_gt else None, 'pred_bbox': None,
            'best_oracle_bbox': clusters[best_ora_idx]['bbox'] if (has_gt and clusters) else None,
            'n_coarse_hits': int(coarse_meta.get('n_hits', 0)),
            'n_fine_frames': len(fine_triples),
            'n_windows': len(coarse_meta.get('windows', [])),
            'cov_ratio': float(coarse_meta.get('cov_ratio', 0.0)),
            'why': 'oracle_only', 'elapsed_s': round(time.time() - t0, 1),
        }

    # B1: Fast exit when oracle_only WITHOUT dump_pool_dir; if dump_pool_dir is set, dump first then return oracle_only!
    if oracle_only and (not dump_pool_dir):
        return _make_oracle_only_rec(pool_dumped_flag=False)

    two_pass_used = False
    tiebreak_used = False
    finalists = []
    pass1_pick = 0
    pass2_pick = 0
    pass1_conf = 'none'
    match_quality = 'strong'
    single_view_pick = 0
    dual_view_triggered = False
    dual_view_disagreed = False
    view_b_pick = 0
    view_b_finalists = []
    view_b_angle_deg = None

    if dump_pool_dir and len(clusters) == 1:
        inst_1 = {1: {'label': target_cls, 'pts_aligned': clusters[0]['pts_aligned']}}
        nid_1 = 100
        for acls in anchor_classes:
            for ac in anchor_clusters_by_cls.get(acls, []):
                inst_1[nid_1] = {'label': acls, 'pts_aligned': ac['pts_aligned']}
                nid_1 += 1
        bf_1 = None
        for fm in gallery_frames_meta:
            u1, v1, _ = project_aligned_to_frame(inst_1[1]['pts_aligned'], fm['T_d2w'], axis_inv, info, depth_m=fm['depth_m'])
            score_1 = (1 if len(u1) >= 20 else 0, min(len(u1), 300))
            if bf_1 is None or score_1 > (bf_1['vis'], bf_1['tot']):
                bf_1 = {'rgb_path': fm['rgb_path'], 'T': fm['T_d2w'], 'projs': {1: (u1, v1)}, 'vis': score_1[0], 'tot': score_1[1]}
        os.makedirs(out_img_dir, exist_ok=True)
        fp_1 = os.path.join(out_img_dir, f'e2e_q{idx:03d}_fp.jpg') if bf_1 is not None else None
        gal_1 = os.path.join(out_img_dir, f'e2e_q{idx:03d}_gal.jpg') if use_gallery else None
        if bf_1 is not None and fp_1 is not None:
            _stage_call('fusion_bev', _render_fp_overlay_image, bf_1, [1], fp_1, load_font(22))
        if gal_1 is not None:
            _stage_call('fusion_bev', render_candidate_gallery, clusters, gallery_frames_meta, axis_inv, info, sc_data['img_cache'], gal_1)
        _dump_candidate_pool(
            dump_pool_dir, idx, scene, desc, target_cls, anchor_classes, explicit_anchors,
            clusters, anchor_clusters_by_cls, sc_data, info, axis,
            best_frame=bf_1, alt_frame=None, fp_path=fp_1, gal_path=gal_1,
        )
        if oracle_only:
            return _make_oracle_only_rec(pool_dumped_flag=True)
        if dump_pool_only:
            return {
                'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
                'status': 'pool_dumped', 'anchors': anchor_classes, 'explicit_anchors': explicit_anchors,
                'n_raw_clusters': n_raw_clusters, 'n_primary_clusters': n_primary_clusters,
                'n_clusters': 1, 'n_soft_kept': n_soft_kept, 'n_m2_added': n_m2_added,
                'primary_oracle_iou': round(primary_oracle_iou_val, 4) if (has_gt and primary_oracle_iou_val is not None) else None,
                'raw_oracle_iou': round(raw_oracle_iou, 4) if has_gt else None,
                'oracle_iou': round(oracle_iou, 4) if has_gt else None,
                'pred_iou': None, 'pred_bbox': None, 'pool_dumped': True,
                'elapsed_s': round(time.time() - t0, 1),
            }

    # 仅 1 个候选实例时直接选 #1，随后由统一独立二元核验把关
    if len(clusters) == 1:
        pick = 1
        chosen_idx = 0
        single_view_pick = 1
        why = 'single_cluster'
    else:
        inst_dict = {}
        order = []
        for i, c in enumerate(clusters, 1):
            inst_dict[i] = {'label': target_cls, 'pts_aligned': c['pts_aligned']}
            order.append(i)

        next_id = 100
        for acls in anchor_classes:
            for ac in anchor_clusters_by_cls.get(acls, []):
                inst_dict[next_id] = {'label': acls, 'pts_aligned': ac['pts_aligned']}
                next_id += 1

        # 6) 挑选最佳共视第一人称帧并渲染全局三视图（包含 M2 扩展帧）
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

        os.makedirs(out_img_dir, exist_ok=True)
        fp_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_fp.jpg')
        bev_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_hbev.jpg')
        gal_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_gal.jpg')

        # 始终渲染第一人称全图，供 Pass 1 与 Pass 2 联合核对全局视角
        f_badge = load_font(22)
        _stage_call('fusion_bev', _render_fp_overlay_image, best_frame, order, fp_path, f_badge)

        if dump_pool_dir:
            if use_gallery and not os.path.exists(gal_path):
                _stage_call('fusion_bev', render_candidate_gallery, clusters, gallery_frames_meta, axis_inv, info, sc_data['img_cache'], gal_path)
            alt_dump = select_complementary_view_frame(
                gallery_frames_meta, inst_dict, order, best_frame, axis_inv, info, axis,
            )
            _dump_candidate_pool(
                dump_pool_dir, idx, scene, desc, target_cls, anchor_classes, explicit_anchors,
                clusters, anchor_clusters_by_cls, sc_data, info, axis,
                best_frame=best_frame, alt_frame=alt_dump, fp_path=fp_path,
                gal_path=(gal_path if use_gallery else None),
            )
            if oracle_only:
                return _make_oracle_only_rec(pool_dumped_flag=True)
            if dump_pool_only:
                return {
                    'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
                    'status': 'pool_dumped', 'anchors': anchor_classes, 'explicit_anchors': explicit_anchors,
                    'n_raw_clusters': n_raw_clusters, 'n_primary_clusters': n_primary_clusters,
                    'n_clusters': len(clusters), 'n_soft_kept': n_soft_kept, 'n_m2_added': n_m2_added,
                    'primary_oracle_iou': round(primary_oracle_iou_val, 4) if (has_gt and primary_oracle_iou_val is not None) else None,
                    'raw_oracle_iou': round(raw_oracle_iou, 4) if has_gt else None,
                    'oracle_iou': round(oracle_iou, 4) if has_gt else None,
                    'pred_iou': None, 'pred_bbox': None, 'pool_dumped': True,
                    'elapsed_s': round(time.time() - t0, 1),
                }

        # 7) Stage 2 后端推理：小候选集直接全进高清终审；大候选集可配额入围，并支持多实例跨视角自适应复核
        if use_two_pass and 2 <= len(clusters) <= int(direct_finalist_max_n):
            two_pass_used = True
            direct_ids = list(order)
            direct_0based = [fid - 1 for fid in direct_ids]
            finalists = list(direct_ids)
            pass1_pick = 1
            pass1_conf = f'direct_{len(direct_ids)}'
            wctx_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_wctx.jpg')
            fbv_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_fbv.jpg')
            _stage_call('fusion_bev', render_finalist_wide_context,
                clusters, direct_0based, all_triples, axis_inv, info, sc_data['img_cache'],
                wctx_path, dep_cache=sc_data['dep_cache'],
            )
            fbv_img = _stage_call('fusion_bev', render_heading_bev,
                sc_data['pts_scene'], sc_data['cols_scene'],
                inst_dict, order, target_cls, best_frame['T'], axis, size=800,
                badge_labels={cid: str(cid) for cid in order}, highlight_ids=direct_ids, info=info,
            )
            fbv_img.save(fbv_path, quality=92)
            pw_tbl = _stage_call('fusion_bev', build_pairwise_finalist_table,
                sc_data['pts_scene'], inst_dict, direct_ids, target_cls, best_frame['T'], axis,
                all_order=order, info=info,
            )
            pick, why = _stage_call('reason_api', ask_b4_finalists, client, wctx_path, fbv_path, pw_tbl, desc, direct_ids, fp_path=fp_path)
            pass2_pick = pick
            single_view_pick = int(pick) if (isinstance(pick, (int, np.integer)) and 1 <= int(pick) <= len(clusters)) else 0
            lmq = getattr(ask_b4_finalists, '_last_match_quality', None)
            if isinstance(lmq, tuple) and len(lmq) == 2 and lmq[0] == desc:
                match_quality = lmq[1]
        else:
            bev_img = _stage_call('fusion_bev', render_heading_bev,
                sc_data['pts_scene'], sc_data['cols_scene'],
                inst_dict, order, target_cls, best_frame['T'], axis, size=800, info=info,
            )
            bev_img.save(bev_path, quality=92)

            if use_gallery:
                _stage_call('fusion_bev', render_candidate_gallery, clusters, gallery_frames_meta, axis_inv, info, sc_data['img_cache'], gal_path)
            else:
                gal_path = None

            spatial_table = _stage_call('fusion_bev', build_spatial_table,
                sc_data['pts_scene'], inst_dict, order, target_cls, best_frame['T'], axis, info=info,
            )

            if use_two_pass:
                top_k, p1_pick, p1_conf, p1_why = _stage_call('reason_api', ask_b4_shortlist,
                    client, fp_path, bev_path, spatial_table, desc, len(order),
                    gallery_path=gal_path, max_k=shortlist_max_k,
                )
                pass1_pick = p1_pick
                pass1_conf = p1_conf
                top_k_clean = []
                for fid in (top_k or []):
                    try:
                        fi = int(fid)
                    except Exception:
                        continue
                    if 1 <= fi <= len(clusters) and fi not in top_k_clean:
                        top_k_clean.append(fi)
                top_k = top_k_clean
                max_fin = min(max(1, int(shortlist_max_k)), len(clusters))
                target_fin = min(max(1, int(shortlist_pad_min)), max_fin)
                if len(top_k) < target_fin:
                    p_anchor = top_k[0] if top_k else (p1_pick if 1 <= p1_pick <= len(clusters) else 1)
                    if p_anchor not in top_k:
                        top_k.append(p_anchor)
                    p_ctr = np.asarray(clusters[p_anchor - 1]['bbox'][:3], dtype=np.float64)
                    rem_ids = [oid for oid in order if oid not in top_k]
                    rem_ids.sort(
                        key=lambda oid: (
                            float(clusters[oid - 1].get('landmark_score', 0.0)) if explicit_anchors else 0.0,
                            -float(np.linalg.norm(np.asarray(clusters[oid - 1]['bbox'][:3], dtype=np.float64) - p_ctr)),
                            int(clusters[oid - 1].get('n_frames', 1)),
                        ),
                        reverse=True,
                    )
                    for oid in rem_ids:
                        if len(top_k) >= target_fin:
                            break
                        top_k.append(oid)
                finalists = list(top_k[:max_fin])
                judge_ids = sorted(finalists)
                two_pass_used = True
                f_0based = [fid - 1 for fid in judge_ids]
                wctx_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_wctx.jpg')
                fbv_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_fbv.jpg')
                _stage_call('fusion_bev', render_finalist_wide_context,
                    clusters, f_0based, all_triples, axis_inv, info, sc_data['img_cache'],
                    wctx_path, dep_cache=sc_data['dep_cache'],
                )
                fbv_img = _stage_call('fusion_bev', render_heading_bev,
                    sc_data['pts_scene'], sc_data['cols_scene'],
                    inst_dict, order, target_cls, best_frame['T'], axis, size=800,
                    badge_labels={fid: str(fid) for fid in order}, highlight_ids=judge_ids, info=info,
                )
                fbv_img.save(fbv_path, quality=92)
                pw_tbl = _stage_call('fusion_bev', build_pairwise_finalist_table,
                    sc_data['pts_scene'], inst_dict, judge_ids, target_cls, best_frame['T'], axis,
                    all_order=order, info=info,
                )
                pick, why = _stage_call('reason_api', ask_b4_finalists, client, wctx_path, fbv_path, pw_tbl, desc, judge_ids, fp_path=fp_path)
                pass2_pick = pick
                # v5.2 分歧 1v1 加赛（no_tiebreak=True 时跳过，信任 Pass 2 高清终裁）
                if (not no_tiebreak) and 1 <= pass1_pick <= len(clusters) and 1 <= pick <= len(clusters) and pick != pass1_pick:
                    tiebreak_used = True
                    tb_ids = sorted([pass1_pick, pick])
                    tb_0based = [fid - 1 for fid in tb_ids]
                    tb_wctx = os.path.join(out_img_dir, f'e2e_q{idx:03d}_tb_wctx.jpg')
                    tb_fbv = os.path.join(out_img_dir, f'e2e_q{idx:03d}_tb_fbv.jpg')
                    _stage_call('fusion_bev', render_finalist_wide_context,
                        clusters, tb_0based, all_triples, axis_inv, info, sc_data['img_cache'],
                        tb_wctx, dep_cache=sc_data['dep_cache'],
                    )
                    tb_bev_img = _stage_call('fusion_bev', render_heading_bev,
                        sc_data['pts_scene'], sc_data['cols_scene'],
                        inst_dict, order, target_cls, best_frame['T'], axis, size=800,
                        badge_labels={fid: str(fid) for fid in order}, highlight_ids=tb_ids, info=info,
                    )
                    tb_bev_img.save(tb_fbv, quality=92)
                    tb_pw = _stage_call('fusion_bev', build_pairwise_finalist_table,
                        sc_data['pts_scene'], inst_dict, tb_ids, target_cls, best_frame['T'], axis,
                        all_order=order, info=info,
                    )
                    pick, why = _stage_call('reason_api', ask_b4_finalists, client, tb_wctx, tb_fbv, tb_pw, desc, tb_ids, fp_path=fp_path)
                single_view_pick = int(pick) if (isinstance(pick, (int, np.integer)) and 1 <= int(pick) <= len(clusters)) else 0

                # 多实例自适应跨视角独立复核（dual_view_always=False 时 high-conf 一致快退，否则无条件启用；仅分歧时触发 1v1 高清对决）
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
                            fp_b_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_fp_vb.jpg')
                            bev_b_path = os.path.join(out_img_dir, f'e2e_q{idx:03d}_hbev_vb.jpg')
                            _stage_call('fusion_bev', _render_fp_overlay_image, alt_frame, order, fp_b_path, f_badge)
                            bev_b_img = _stage_call('fusion_bev', render_heading_bev,
                                sc_data['pts_scene'], sc_data['cols_scene'],
                                inst_dict, order, target_cls, alt_frame['T'], axis, size=800, info=info,
                            )
                            bev_b_img.save(bev_b_path, quality=92)
                            spatial_table_b = _stage_call('fusion_bev', build_spatial_table,
                                sc_data['pts_scene'], inst_dict, order, target_cls, alt_frame['T'], axis, info=info,
                            )
                            top_k_b, p1_b, conf_b, why_b = _stage_call('reason_api', ask_b4_shortlist,
                                client, fp_b_path, bev_b_path, spatial_table_b, desc, len(order),
                                gallery_path=gal_path, max_k=shortlist_max_k,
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
                                h2h_wctx = os.path.join(out_img_dir, f'e2e_q{idx:03d}_dv_wctx.jpg')
                                h2h_fbv = os.path.join(out_img_dir, f'e2e_q{idx:03d}_dv_fbv.jpg')
                                _stage_call('fusion_bev', render_finalist_wide_context,
                                    clusters, h2h_0based, all_triples, axis_inv, info, sc_data['img_cache'],
                                    h2h_wctx, dep_cache=sc_data['dep_cache'],
                                )
                                h2h_bev_img = _stage_call('fusion_bev', render_heading_bev,
                                    sc_data['pts_scene'], sc_data['cols_scene'],
                                    inst_dict, order, target_cls, best_frame['T'], axis, size=800,
                                    badge_labels={fid: str(fid) for fid in order}, highlight_ids=h2h_ids, info=info,
                                )
                                h2h_bev_img.save(h2h_fbv, quality=92)
                                h2h_pw = _stage_call('fusion_bev', build_pairwise_finalist_table,
                                    sc_data['pts_scene'], inst_dict, h2h_ids, target_cls, best_frame['T'], axis,
                                    all_order=order, info=info,
                                )
                                dv_pick, dv_why = _stage_call('reason_api', ask_b4_finalists,
                                    client, h2h_wctx, h2h_fbv, h2h_pw, desc, h2h_ids,
                                    fp_path=fp_path, alt_fp_path=fp_b_path,
                                )
                                if dv_pick in set(h2h_ids):
                                    why = f"[dv:{single_view_pick}v{view_b_pick}->{dv_pick}] {dv_why}"
                                    pick = int(dv_pick)
            else:
                pick, why = _stage_call('reason_api', ask_b4, client, fp_path, bev_path, spatial_table, desc, len(order), mode='full', gallery_path=gal_path)
                single_view_pick = int(pick) if (isinstance(pick, (int, np.integer)) and 1 <= int(pick) <= len(clusters)) else 0

        try:
            pick_int = int(pick)
        except Exception:
            pick_int = -1
        if not (1 <= pick_int <= len(clusters)):
            return {
                'idx': idx, 'scene_id': scene, 'target_cls': target_cls,
                'status': 'invalid_prediction', 'error': 'invalid_id',
                'anchors': anchor_classes, 'explicit_anchors': explicit_anchors,
                'n_raw_clusters': n_raw_clusters, 'n_clusters': len(clusters), 'n_m2_added': n_m2_added,
                'pick': pick_int,
                'raw_oracle_iou': round(raw_oracle_iou, 4) if has_gt else None,
                'oracle_iou': round(oracle_iou, 4) if has_gt else None,
                'pred_iou_pre_refine': 0.0 if has_gt else None,
                'pred_iou_core_only': 0.0 if has_gt else None,
                'pred_iou': 0.0 if has_gt else None,
                'pred_iou_raw': 0.0 if has_gt else None,
                'pred_bbox': None,
                'n_coarse_hits': int(coarse_meta.get('n_hits', 0)),
                'n_fine_frames': len(fine_triples),
                'n_windows': len(coarse_meta.get('windows', [])),
                'cov_ratio': float(coarse_meta.get('cov_ratio', 0.0)),
                'two_pass_used': two_pass_used, 'tiebreak_used': tiebreak_used,
                'finalists': finalists, 'pass1_pick': pass1_pick, 'pass2_pick': pass2_pick,
                'pass1_conf': pass1_conf, 'win_n_frames': 0, 'match_quality': match_quality,
                'rescue_triggered': False, 'rescue_succeeded': False, 'rescue_prompt': '',
                'refine_applied': False, 'core_refined': False, 'floor_grounded': False,
                'refine_views_used': 0, 'refine_accepted': 0,
                'why': f"invalid_id({pick}): {why}",
                'elapsed_s': round(time.time() - t0, 1),
            }
        pick = pick_int
        chosen_idx = pick - 1

    # v5.2 独立无偏误二元核验（默认关闭，仅当显式开启 use_verifier_rescue 时启用；默认主动救援仅在 0 簇时触发，零误杀风险）
    if use_active_rescue and use_verifier_rescue and (not oracle_only) and client is not None and (len(clusters) <= 4 or pass1_conf == 'low'):
        os.makedirs(out_img_dir, exist_ok=True)
        v_wctx = os.path.join(out_img_dir, f'e2e_q{idx:03d}_verify.jpg')
        _stage_call('fusion_bev', render_finalist_wide_context,
            clusters, [chosen_idx], all_triples, axis_inv, info, sc_data['img_cache'],
            v_wctx, dep_cache=sc_data['dep_cache'],
        )
        mq_v, why_v = _stage_call('reason_api', ask_single_cluster_verify, client, v_wctx, desc, cand_id=pick)
        match_quality = mq_v
        if mq_v == 'mismatch' and why_v:
            why = f"verify_mismatch({why_v}) | {why}"

    win_cluster = clusters[chosen_idx]
    win_cls = str(win_cluster.get('seg_prompt') or target_cls)
    win_n_frames = int(win_cluster.get('n_frames', 1))
    pre_refine_bbox = win_cluster['bbox']
    pred_iou_pre_refine = float(cluster_ious[chosen_idx]) if has_gt else None

    # 8) Stage 3 v5.2：稀疏观测簇（n_frames <= core_max_orig_frames）触发全场景 3D 核心反投影多视角体素共识补全
    refine_applied = False
    core_refined = False
    floor_grounded = False
    refine_views_used = 0
    refine_accepted = 0
    pred_iou_core_only = pred_iou_pre_refine
    if use_target_refine:
        if use_core_complete:
            if win_n_frames <= int(core_max_orig_frames):
                pred_bbox, _, ref_meta = _stage_call('core_refine', complete_target_bbox_core_projection,
                    proc, model, win_cluster, win_cls, all_triples, info, axis,
                    pts_scene=sc_data['pts_scene'], sc_data=sc_data, k_views=core_views,
                    thresh=refine_thresh, use_floor_grounding=use_floor_grounding,
                    min_vol_ratio=core_min_vol_ratio, max_vol_ratio=core_max_vol_ratio,
                    preserve_orig_bbox=core_preserve_orig, max_xy_ratio=core_max_xy_ratio,
                )
                core_refined = bool(ref_meta.get('core_refined', False))
                floor_grounded = bool(ref_meta.get('floor_grounded', False))
                refine_applied = bool(ref_meta.get('refined', False))
                refine_views_used = int(ref_meta.get('views_used', 0))
                refine_accepted = int(ref_meta.get('n_accepted', 0))
                core_box = ref_meta.get('core_bbox', pre_refine_bbox)
                pred_iou_core_only = float(iou_3d(gt_bbox, core_box)) if has_gt else None
            else:
                pred_bbox = pre_refine_bbox
        elif int(win_cluster.get('n_frames', 1)) <= int(refine_max_orig_frames):
            pred_bbox, _, ref_meta = _stage_call('core_refine', refine_target_bbox_multiview,
                proc, model, win_cluster, win_cls, all_triples, info, axis,
                sc_data=sc_data, k_views=refine_views, thresh_refine=refine_thresh,
                q_low=0.0, q_high=100.0, tail_jump_ratio=0.0,
            )
            refine_applied = bool(ref_meta.get('refined', False))
            refine_views_used = int(ref_meta.get('views_used', 0))
            refine_accepted = int(ref_meta.get('n_accepted', 0))
            pred_iou_core_only = float(iou_3d(gt_bbox, pred_bbox)) if has_gt else None
        else:
            pred_bbox = pre_refine_bbox
    else:
        pred_bbox = pre_refine_bbox

    # 9) v5.0 Pillar 2 主动视觉救援：当后端判定全部候选均不匹配时，翻阅 16 宫格主动搜帧救援
    rescue_triggered = False
    rescue_succeeded = False
    rescue_prompt = ''
    if use_active_rescue and (not oracle_only) and match_quality == 'mismatch' and client is not None:
        rescue_triggered = True
        r_box, _, r_meta = run_active_visual_rescue(
            proc, model, client, desc, target_cls, all_triples, info, axis,
            sc_data['pts_scene'], out_img_dir, idx, sc_data=sc_data,
            k_views=core_views, use_floor_grounding=use_floor_grounding,
            use_core_complete=use_core_complete,
        )
        rescue_prompt = str(r_meta.get('seg_prompt', ''))
        if r_meta.get('succeeded') and r_box is not None:
            rescue_succeeded = True
            pred_bbox = r_box
            refine_views_used = max(refine_views_used, int(r_meta.get('views_used', 0)))
            refine_accepted = max(refine_accepted, int(r_meta.get('n_accepted', 0)))
            core_refined = bool(r_meta.get('core_refined', core_refined))
            floor_grounded = bool(r_meta.get('floor_grounded', floor_grounded))
            refine_applied = refine_applied or core_refined or floor_grounded
            why = f"active_rescue({rescue_prompt}): {why}"

    pred_iou_raw = float(iou_3d(gt_bbox, pred_bbox)) if has_gt else None
    pred_iou = round(pred_iou_raw, 4) if has_gt else None
    oracle_in_finalists = (
        bool(any(cluster_ious[fid - 1] >= 0.5 for fid in finalists)) if (has_gt and finalists)
        else (bool(oracle_iou >= 0.5) if (has_gt and len(clusters) == 1) else None)
    )
    pred_iou_single_view = (
        round(float(cluster_ious[single_view_pick - 1]), 4)
        if (has_gt and 1 <= single_view_pick <= len(clusters)) else None
    )
    union_fin_ids = list(dict.fromkeys(list(finalists) + list(view_b_finalists)))
    oracle_in_union_finalists = (
        bool(any(cluster_ious[fid - 1] >= 0.5 for fid in union_fin_ids))
        if (has_gt and union_fin_ids) else oracle_in_finalists
    )

    return {
        'idx': idx,
        'scene_id': scene,
        'target_cls': target_cls,
        'status': 'ok',
        'anchors': anchor_classes,
        'explicit_anchors': explicit_anchors,
        'n_raw_clusters': n_raw_clusters,
        'n_primary_clusters': n_primary_clusters,
        'n_clusters': len(clusters),
        'n_soft_kept': n_soft_kept,
        'n_m2_added': n_m2_added,
        'n_m2_kept': n_m2_kept,
        'primary_oracle_iou': round(primary_oracle_iou_val, 4) if (has_gt and primary_oracle_iou_val is not None) else None,
        'best_oracle_source': best_oracle_source,
        'fg_used': bool(v7_rank_meta.get('fg_used', False)),
        'v7_n_zoom_frames': int(v7_zoom_meta.get('n_zoom', 0)),
        'pick': pick,
        'single_view_pick': single_view_pick,
        'pred_iou_single_view': pred_iou_single_view,
        'dual_view_triggered': dual_view_triggered,
        'dual_view_disagreed': dual_view_disagreed,
        'view_b_pick': view_b_pick,
        'view_b_finalists': view_b_finalists,
        'view_b_angle_deg': view_b_angle_deg,
        'raw_oracle_iou': round(raw_oracle_iou, 4) if has_gt else None,
        'oracle_iou': round(oracle_iou, 4) if has_gt else None,
        'oracle_in_finalists': oracle_in_finalists,
        'oracle_in_union_finalists': oracle_in_union_finalists,
        'pred_iou_pre_refine': round(pred_iou_pre_refine, 4) if has_gt else None,
        'pred_iou_core_only': round(pred_iou_core_only, 4) if has_gt else None,
        'pred_iou': pred_iou,
        'pred_iou_raw': pred_iou_raw,
        'pred_bbox': pred_bbox,
        'n_coarse_hits': int(coarse_meta.get('n_hits', 0)),
        'n_fine_frames': len(fine_triples),
        'n_windows': len(coarse_meta.get('windows', [])),
        'cov_ratio': float(coarse_meta.get('cov_ratio', 0.0)),
        'two_pass_used': two_pass_used,
        'tiebreak_used': tiebreak_used,
        'finalists': finalists,
        'pass1_pick': pass1_pick,
        'pass2_pick': pass2_pick,
        'pass1_conf': pass1_conf,
        'win_n_frames': win_n_frames,
        'match_quality': match_quality,
        'rescue_triggered': rescue_triggered,
        'rescue_succeeded': rescue_succeeded,
        'rescue_prompt': rescue_prompt,
        'refine_applied': refine_applied,
        'core_refined': core_refined,
        'floor_grounded': floor_grounded,
        'refine_views_used': refine_views_used,
        'refine_accepted': refine_accepted,
        'why': why,
        'elapsed_s': round(time.time() - t0, 1),
    }


def _sanitize_parsed_override(rec):
    """Strict allowlist sanitizer for --cached_parse entries (blocks any GT-derived fields from entering inference)."""
    if rec is None:
        return None
    out = {
        'target_cls': rec.get('target_cls'),
        'alt_target_class': rec.get('alt_target_class', ''),
        'anchors': list(rec.get('anchors') or []),
    }
    if 'explicit_anchors' in rec and rec['explicit_anchors'] is not None:
        out['explicit_anchors'] = list(rec['explicit_anchors'])
    if 'description_sha256' in rec:
        out['description_sha256'] = rec['description_sha256']
    if 'scene_id' in rec:
        out['scene_id'] = rec['scene_id']
    return out


def _compute_sparf_code_sha256():
    """Deterministic SHA-256 over canonical SPARF-3D source files (for B1 versioned SPARF run_id)."""
    tools_dir = os.environ.get('OUR_METHOD_DIR') or os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'our_method'))
    h = hashlib.sha256()
    for fname in (
        'sparf_frustum.py', 'sparf_superpoints.py', 'sparf_factor_graph.py',
        'sparf_canonical_view.py', 'sparf_pipeline.py', 'sparf_pool_v2.py',
    ):
        p = os.path.join(tools_dir, fname)
        h.update(fname.encode('utf-8'))
        if os.path.isfile(p):
            with open(p, 'rb') as f:
                h.update(f.read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


def _classify_p2_flip(p1_iou, p2_iou, flipped):
    if not flipped or p2_iou is None:
        return 'none'
    p1_ok = p1_iou >= 0.50
    p2_ok = p2_iou >= 0.50
    if (not p1_ok) and p2_ok:
        return 'helpful'
    if p1_ok and (not p2_ok):
        return 'harmful'
    return 'neutral_both_pass' if p1_ok else 'neutral_both_fail'


@_profile_query
def _run_sparf3d_query_wrapper(
    idx, scene, desc, gt_bbox,
    proc, model, client, scene_dir, frames_root, out_img_dir,
    scene_cache, parsed_override=None, args=None, run_id='', sparf_code_sha256='',
):
    """Outer GT-isolated wrapper for --arch sparf3d: keeps run_single_query_sparf3d 100% GT-free,
    then attaches post-hoc float64 IoU & Pass-1/Pass-2 flip metrics strictly after inference.
    """
    from agent.tools.diag_candidates import _load_info
    from agent.tools.sub_tools import load_extrinsics
    from our_method.sparf_pipeline import run_single_query_sparf3d
    from datasets.scanref import read_axis_alignment

    if scene not in scene_cache:
        scene_cache.clear()
        txt_p = os.path.join(scene_dir, scene, scene + '.txt')
        info = _load_info(txt_p)
        axis = np.asarray(read_axis_alignment(txt_p), dtype=np.float64)
        jpgs = sorted(glob.glob(os.path.join(frames_root, scene, '*.jpg')))
        all_triples = []
        for f in jpgs:
            ext = f.replace('.jpg', '.txt')
            dep = f.replace('.jpg', '.png')
            if not (os.path.exists(ext) and os.path.exists(dep)):
                continue
            T = load_extrinsics(ext)
            if hasattr(T, 'cpu'):
                T = T.cpu().numpy()
            T = np.asarray(T, dtype=np.float64)
            if np.isfinite(T).all():
                all_triples.append((f, dep, T))
        scene_cache[scene] = {
            'info': info, 'axis': axis, 'jpgs': jpgs, 'all_triples': all_triples,
            'fp_cache': {}, 'dep_cache': {}, 'img_cache': {}, 'cls_cache': {}, 'coarse_cache': {},
        }

    def _parse_bridge(cli, q_desc):
        t_cls, ancs, exp_ancs = parse_query_targets(cli, q_desc, return_explicit=True)
        last_alt = getattr(parse_query_targets, '_last_alt', None)
        alt_c = last_alt[1] if isinstance(last_alt, tuple) and len(last_alt) == 2 and last_alt[0] == q_desc else ''
        return t_cls, ancs, exp_ancs, alt_c

    safe_override = _sanitize_parsed_override(parsed_override)

    # Physical GT isolation: gt_bbox is NEVER passed into run_single_query_sparf3d!
    rec = run_single_query_sparf3d(
        idx=idx, scene=scene, desc=desc, proc=proc, model=model, client=client,
        sc_data=scene_cache[scene], out_img_dir=out_img_dir, parse_fn=_parse_bridge,
        parsed_override=safe_override, stage_call_fn=_stage_call,
        k_frames=int(args.k_frames), anchor_frames=int(args.anchor_frames),
        soft_thresh=float(args.sparf_soft_thresh), seed_thresh=float(args.sparf_seed_thresh),
        support_thresh=float(args.sparf_support_thresh), tau_fine=float(args.sparf_tau_fine),
        top_m=int(args.sparf_top_m), nms_iou=float(args.sparf_nms_iou),
        ext_min_gain=float(args.sparf_ext_min_gain), pass2_mode=str(args.sparf_pass2_mode),
        oracle_only=bool(args.oracle_only),
        dump_pool_dir=str(args.dump_pool_dir or ''), dump_pool_only=bool(args.dump_pool_only),
        enable_pillar4=(not bool(args.no_sparf_pillar4)), k_zoom=int(args.sparf_k_zoom),
        enable_winner_zoom=bool(args.sparf_winner_zoom),
        run_id=str(run_id or ''), sparf_code_sha256=str(sparf_code_sha256 or ''),
    )

    # Post-hoc metric logging ONLY after inference is complete (compatible with offline_eval_audit.py)
    cand_boxes = rec.pop('candidate_bboxes', [])
    atom_boxes = rec.pop('atomic_bboxes', [])
    comp_boxes = rec.pop('complete_bboxes', [])
    pre_zoom_b = rec.pop('pred_bbox_pre_zoom', None)
    win_ext = rec.pop('winner_extents', None) or {}
    has_gt = gt_bbox is not None
    if has_gt:
        pred_b = rec.get('pred_bbox')
        p_iou = iou_3d(gt_bbox, pred_b) if pred_b is not None else 0.0
        p_pre = iou_3d(gt_bbox, pre_zoom_b) if pre_zoom_b is not None else p_iou
        c_ious = [iou_3d(gt_bbox, cb) for cb in cand_boxes]
        a_ious = [iou_3d(gt_bbox, cb) for cb in atom_boxes]
        k_ious = [iou_3d(gt_bbox, cb) for cb in comp_boxes]
        ora_iou = max(c_ious, default=0.0)
        at_ora = max(a_ious, default=ora_iou)
        multi_ora = max(c_ious + a_ious + k_ious, default=ora_iou)
        fids = rec.get('finalists') or []
        rk_ids = rec.get('ranked_ids') or fids
        top5_iou = max((c_ious[int(f) - 1] for f in fids if 1 <= int(f) <= len(c_ious)), default=0.0)
        top7_iou = max((c_ious[int(f) - 1] for f in rk_ids[:7] if 1 <= int(f) <= len(c_ious)), default=top5_iou)
        p1_r = rec.get('p1_record')
        p2_r = rec.get('p2_record')
        p1_iou = iou_3d(gt_bbox, p1_r['pred_bbox']) if (isinstance(p1_r, dict) and p1_r.get('pred_bbox') is not None) else p_iou
        p2_iou = iou_3d(gt_bbox, p2_r['pred_bbox']) if (isinstance(p2_r, dict) and p2_r.get('pred_bbox') is not None) else None
        rec['pred_iou'] = round(p_iou, 4)
        rec['pred_iou_raw'] = round(p_iou, 4)
        rec['pred_iou_pre_refine'] = round(p_pre, 4)
        rec['oracle_iou'] = round(ora_iou, 4)
        rec['raw_oracle_iou'] = round(ora_iou, 4)
        rec['atomic_oracle_iou'] = round(at_ora, 4)
        rec['multi_extent_oracle_iou'] = round(multi_ora, 4)
        rec['top5_oracle_iou'] = round(top5_iou, 4)
        rec['top7_oracle_iou'] = round(top7_iou, 4)
        rec['p1_pick_iou'] = round(p1_iou, 4)
        rec['p2_pick_iou'] = round(p2_iou, 4) if p2_iou is not None else None
        rec['p2_flip_class'] = _classify_p2_flip(p1_iou, p2_iou, bool(isinstance(p2_r, dict) and p2_r.get('flipped')))
        rec['winner_atomic_iou'] = round(iou_3d(gt_bbox, win_ext['atomic']), 4) if win_ext.get('atomic') else round(p_iou, 4)
        rec['winner_complete_iou'] = round(iou_3d(gt_bbox, win_ext['complete']), 4) if win_ext.get('complete') else round(p_iou, 4)
        rec['oracle_in_finalists'] = bool(any(1 <= int(f) <= len(c_ious) and c_ious[int(f) - 1] >= 0.50 for f in fids))
    else:
        rec['pred_iou'] = None
        rec['pred_iou_raw'] = None
        rec['pred_iou_pre_refine'] = None
        rec['oracle_iou'] = None
        rec['raw_oracle_iou'] = None
        rec['atomic_oracle_iou'] = None
        rec['multi_extent_oracle_iou'] = None
        rec['top5_oracle_iou'] = None
        rec['top7_oracle_iou'] = None
        rec['p1_pick_iou'] = None
        rec['p2_pick_iou'] = None
        rec['p2_flip_class'] = None
        rec['winner_atomic_iou'] = None
        rec['winner_complete_iou'] = None
        rec['oracle_in_finalists'] = None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anno', default='/root/anno_250_with_gt.json')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--frames_dir', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--sam_path', default='/root/autodl-tmp/models/sam3')
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    ap.add_argument('--only_idx', default='')
    ap.add_argument('--out', default='/root/autodl-tmp/e2e_results/results_e2e.jsonl')
    ap.add_argument('--img_dir', default='/root/autodl-tmp/e2e_results/imgs')
    ap.add_argument('--k_frames', type=int, default=24)
    ap.add_argument('--thresh', type=float, default=0.45)
    ap.add_argument('--tau_vc', type=float, default=0.55)
    ap.add_argument('--max_clusters', type=int, default=14)
    ap.add_argument('--base_keep', type=int, default=10)
    ap.add_argument('--coarse_frames', type=int, default=0)
    ap.add_argument('--coarse_res', type=int, default=384)
    ap.add_argument('--coarse_batch', type=int, default=4)
    ap.add_argument('--fallback_coarse_frames', type=int, default=64)
    ap.add_argument('--bbox_q_low', type=float, default=0.0)
    ap.add_argument('--bbox_q_high', type=float, default=100.0)
    ap.add_argument('--bbox_tail_jump', type=float, default=0.0)
    ap.add_argument('--erode_mask_px', type=int, default=0)
    ap.add_argument('--landmark_weight', type=float, default=0.75)
    ap.add_argument('--anchor_frames', type=int, default=16)
    ap.add_argument('--reserve_robust', type=int, default=5)
    ap.add_argument('--oracle_only', action='store_true')
    ap.add_argument('--cached_parse', default='')
    ap.add_argument('--no_two_pass', action='store_true')
    ap.add_argument('--no_target_refine', action='store_true')
    ap.add_argument('--refine_views', type=int, default=12)
    ap.add_argument('--refine_thresh', type=float, default=0.45)
    ap.add_argument('--refine_max_orig_frames', type=int, default=4)
    ap.add_argument('--no_core_complete', action='store_true')
    ap.add_argument('--core_views', type=int, default=32)
    ap.add_argument('--core_max_orig_frames', type=int, default=5)
    ap.add_argument('--no_floor_ground', action='store_true')
    ap.add_argument('--no_active_rescue', action='store_true')
    ap.add_argument('--enable_verifier_rescue', action='store_true')
    ap.add_argument('--no_landmark_rank', action='store_true')
    ap.add_argument('--no_gallery', action='store_true')
    ap.add_argument('--vc_linkage', default='average', choices=['average', 'complete'])
    ap.add_argument('--vc_strict_depth', action='store_true')
    ap.add_argument('--preserve_single_frame', action='store_true')
    ap.add_argument('--expand_extra_frames', type=int, default=0)
    ap.add_argument('--expand_alias', action='store_true')
    ap.add_argument('--joint_expand_frames', type=int, default=0)
    ap.add_argument('--clean_mode', default='strict', choices=['strict', 'gentle'])
    ap.add_argument('--dedup_iou', type=float, default=0.0)
    ap.add_argument('--m2_trigger_max_base', type=int, default=0)
    ap.add_argument('--m2_max_add', type=int, default=0)
    ap.add_argument('--m2_min_score', type=float, default=0.0)
    ap.add_argument('--m2_require_no_multiview', action='store_true')
    ap.add_argument('--direct_finalist_max_n', type=int, default=2)
    ap.add_argument('--no_tiebreak', action='store_true')
    ap.add_argument('--subtype_broad_union', action='store_true')
    ap.add_argument('--core_min_vol_ratio', type=float, default=0.55)
    ap.add_argument('--core_max_vol_ratio', type=float, default=3.5)
    ap.add_argument('--core_preserve_orig', action='store_true')
    ap.add_argument('--core_max_xy_ratio', type=float, default=3.5)
    ap.add_argument('--shortlist_max_k', type=int, default=3)
    ap.add_argument('--shortlist_pad_min', type=int, default=2)
    ap.add_argument('--dual_view_verify', action='store_true')
    ap.add_argument('--dual_view_min_clusters', type=int, default=5)
    ap.add_argument('--dual_view_always', action='store_true')
    ap.add_argument('--dump_pool_dir', default='')
    ap.add_argument('--dump_pool_only', action='store_true')
    ap.add_argument('--allow_legacy_resume', action='store_true')
    ap.add_argument('--profile_stages', action='store_true')
    ap.add_argument('--arch', default='legacy', choices=['legacy', 'sparf3d'])
    ap.add_argument('--sparf_top_m', type=int, default=5)
    ap.add_argument('--sparf_soft_thresh', type=float, default=0.22)
    ap.add_argument('--sparf_seed_thresh', type=float, default=0.42)
    ap.add_argument('--sparf_support_thresh', type=float, default=0.20)
    ap.add_argument('--sparf_tau_fine', type=float, default=0.55)
    ap.add_argument('--sparf_nms_iou', type=float, default=0.45)
    ap.add_argument('--sparf_ext_min_gain', type=float, default=0.035)
    ap.add_argument('--sparf_pass2_mode', default='binary_v1', choices=['binary_v1', 'off'])
    ap.add_argument('--sparf_winner_zoom', action='store_true')
    ap.add_argument('--no_sparf_pillar4', action='store_true')
    ap.add_argument('--sparf_k_zoom', type=int, default=8)
    ap.add_argument('--soft_tier_thresh', type=float, default=0.0)
    ap.add_argument('--soft_tier_trigger_max_base', type=int, default=8)
    ap.add_argument('--soft_tier_min_frames', type=int, default=2)
    ap.add_argument('--soft_tier_mv_min_score', type=float, default=0.28)
    ap.add_argument('--soft_tier_min_score', type=float, default=0.38)
    ap.add_argument('--soft_tier_max_add', type=int, default=3)
    ap.add_argument('--v7_anchor_zoom_frames', type=int, default=0)
    ap.add_argument('--v7_anchor_zoom_radius', type=float, default=2.5)
    ap.add_argument('--v7_fg_ranker', action='store_true')
    ap.add_argument('--v7_fg_base_keep', type=int, default=4)
    ap.add_argument('--v7_fg_mmr_slots', type=int, default=2)
    ap.add_argument('--v7_fg_mmr_lambda', type=float, default=0.10)
    ap.add_argument('--v7_thinking_budget', type=int, default=0)
    ap.add_argument('--require_zero_api', action='store_true')
    args = ap.parse_args()

    anno_list = json.load(open(args.anno, encoding='utf-8'))
    raw_idx_list = [int(a['idx']) for a in anno_list]
    if len(set(raw_idx_list)) != len(raw_idx_list):
        raise ValueError("标注文件中存在重复 idx，拒绝启动评测")
    all_idx_set = set(raw_idx_list)
    if args.only_idx:
        keep = {int(x) for x in args.only_idx.replace(' ', '').split(',') if x}
        unknown_ids = sorted(keep - all_idx_set)
        if unknown_ids:
            raise ValueError(f"--only_idx 包含标注中不存在的 ID: {unknown_ids[:10]}")
        anno_list = [a for a in anno_list if int(a['idx']) in keep]
    # 按场景分组排序，最大化同场景点云/反投影/SAM3 类别聚类缓存命中率
    anno_list.sort(key=lambda a: (a['scene_id'], int(a['idx'])))

    parsed_map = {}
    cached_parse_sha256 = ''
    if args.cached_parse:
        if not os.path.exists(args.cached_parse):
            raise FileNotFoundError(f"--cached_parse 文件不存在: {args.cached_parse}")
        with open(args.cached_parse, 'rb') as fcb:
            cached_parse_sha256 = hashlib.sha256(fcb.read()).hexdigest()[:16]
        with open(args.cached_parse, encoding='utf-8') as f:
            for l_no, line in enumerate(f, 1):
                if line.strip():
                    rec_c = json.loads(line)
                    ci = int(rec_c['idx'])
                    if ci in parsed_map:
                        raise ValueError(f"--cached_parse 第 {l_no} 行存在重复 idx={ci}")
                    parsed_map[ci] = rec_c
        planned_ids = [int(a['idx']) for a in anno_list]
        missing_cache = [i for i in planned_ids if i not in parsed_map]
        if missing_cache:
            raise ValueError(f"--cached_parse 缺少 {len(missing_cache)} 条计划样本: {missing_cache[:10]}")
        for a in anno_list:
            rec_c = parsed_map[int(a['idx'])]
            if 'scene_id' in rec_c and str(rec_c['scene_id']) != str(a['scene_id']):
                raise ValueError(f"--cached_parse idx={a['idx']} scene_id 不匹配 ({rec_c['scene_id']} vs {a['scene_id']})")
            exp_sha = hashlib.sha256(str(a['description']).encode('utf-8')).hexdigest()
            if 'description_sha256' in rec_c:
                if rec_c['description_sha256'] != exp_sha:
                    raise ValueError(f"--cached_parse idx={a['idx']} description_sha256 不匹配")
            elif args.arch != 'legacy':
                raise ValueError(f"--cached_parse idx={a['idx']} 缺少必需字段 description_sha256")
        print(f"[e2e] 已加载并校验缓存 Query 解析={len(parsed_map)} 条 (sha={cached_parse_sha256})", flush=True)
    elif args.require_zero_api:
        raise ValueError("--require_zero_api 要求必须提供完整校验通过的 --cached_parse")

    if args.require_zero_api and not (args.oracle_only or args.dump_pool_only):
        raise ValueError("--require_zero_api 仅允许配合 --oracle_only 或 --dump_pool_only 使用")

    if args.arch == 'legacy':
        planned_sig = [
            [int(a['idx']), hashlib.sha256(str(a['description']).encode('utf-8')).hexdigest()]
            for a in anno_list
        ]
    else:
        planned_sig = [
            [int(a['idx']), str(a['scene_id']), hashlib.sha256(str(a['description']).encode('utf-8')).hexdigest()]
            for a in anno_list
        ]
    cfg_sig = {
        'model': args.model, 'k_frames': args.k_frames, 'thresh': args.thresh, 'tau_vc': args.tau_vc,
        'max_clusters': args.max_clusters, 'base_keep': args.base_keep, 'no_gallery': args.no_gallery,
        'coarse_frames': args.coarse_frames, 'fallback_coarse_frames': args.fallback_coarse_frames,
        'bbox_q_low': args.bbox_q_low, 'bbox_q_high': args.bbox_q_high, 'bbox_tail_jump': args.bbox_tail_jump,
        'erode_mask_px': args.erode_mask_px, 'no_landmark_rank': args.no_landmark_rank,
        'landmark_weight': args.landmark_weight, 'anchor_frames': args.anchor_frames,
        'oracle_only': args.oracle_only, 'no_two_pass': args.no_two_pass,
        'no_target_refine': args.no_target_refine, 'refine_views': args.refine_views,
        'refine_thresh': args.refine_thresh, 'refine_max_orig_frames': args.refine_max_orig_frames,
        'no_core_complete': args.no_core_complete, 'core_views': args.core_views,
        'core_max_orig_frames': args.core_max_orig_frames, 'no_floor_ground': args.no_floor_ground,
        'no_active_rescue': args.no_active_rescue, 'enable_verifier_rescue': args.enable_verifier_rescue,
        'vc_linkage': args.vc_linkage, 'vc_strict_depth': args.vc_strict_depth,
        'preserve_single_frame': args.preserve_single_frame,
        'expand_extra_frames': args.expand_extra_frames, 'expand_alias': args.expand_alias,
        'joint_expand_frames': args.joint_expand_frames, 'clean_mode': args.clean_mode, 'dedup_iou': args.dedup_iou,
        'm2_trigger_max_base': args.m2_trigger_max_base, 'm2_max_add': args.m2_max_add,
        'm2_min_score': args.m2_min_score, 'm2_require_no_multiview': args.m2_require_no_multiview,
        'direct_finalist_max_n': args.direct_finalist_max_n, 'no_tiebreak': args.no_tiebreak,
        'subtype_broad_union': args.subtype_broad_union, 'core_min_vol_ratio': args.core_min_vol_ratio,
        'core_max_vol_ratio': args.core_max_vol_ratio, 'core_preserve_orig': args.core_preserve_orig,
        'core_max_xy_ratio': args.core_max_xy_ratio,
        'shortlist_max_k': args.shortlist_max_k, 'shortlist_pad_min': args.shortlist_pad_min,
        'dual_view_verify': args.dual_view_verify, 'dual_view_min_clusters': args.dual_view_min_clusters,
        'dual_view_always': args.dual_view_always,
    }
    if args.dump_pool_only:
        cfg_sig['dump_pool_only'] = True
    if args.profile_stages:
        cfg_sig['profile_stages'] = True
    # Backward compatibility guard: NEVER mutate 52-key legacy cfg_sig when --arch legacy and all V7 flags are off!
    v7_enabled = (args.arch == 'legacy') and any([
        float(args.soft_tier_thresh) > 0.0,
        int(args.v7_anchor_zoom_frames) > 0,
        bool(args.v7_fg_ranker),
        int(args.v7_thinking_budget) > 0,
    ])
    zero_api_precheck = bool((args.oracle_only or args.dump_pool_only) and args.cached_parse)
    if v7_enabled:
        if int(args.v7_thinking_budget) > 0:
            if (not zero_api_precheck) and os.environ.get('TAB_THINKING', '0') != '1':
                raise ValueError("--v7_thinking_budget > 0 requires TAB_THINKING=1 in VLM mode")
            os.environ['TAB_THINKING_BUDGET'] = str(int(args.v7_thinking_budget))
        if (not zero_api_precheck) and (not os.environ.get('TAB_USAGE_LOG')):
            os.environ['TAB_USAGE_LOG'] = str(os.path.abspath(args.out)) + '.usage.jsonl'
        from our_method.v7_frontend import compute_v7_code_sha256
        v7_code_sha = compute_v7_code_sha256(os.path.dirname(os.path.abspath(__file__)), TAB)
        cfg_sig['v7_schema_rev'] = 'e2e_v7.1'
        cfg_sig['v7_code_sha256'] = v7_code_sha
        cfg_sig['soft_tier_thresh'] = float(args.soft_tier_thresh)
        cfg_sig['soft_tier_trigger_max_base'] = int(args.soft_tier_trigger_max_base)
        cfg_sig['soft_tier_min_frames'] = int(args.soft_tier_min_frames)
        cfg_sig['soft_tier_mv_min_score'] = float(args.soft_tier_mv_min_score)
        cfg_sig['soft_tier_min_score'] = float(args.soft_tier_min_score)
        cfg_sig['soft_tier_max_add'] = int(args.soft_tier_max_add)
        cfg_sig['v7_anchor_zoom_frames'] = int(args.v7_anchor_zoom_frames)
        cfg_sig['v7_anchor_zoom_radius'] = float(args.v7_anchor_zoom_radius)
        cfg_sig['v7_fg_ranker'] = bool(args.v7_fg_ranker)
        cfg_sig['v7_fg_base_keep'] = int(args.v7_fg_base_keep)
        cfg_sig['v7_fg_mmr_slots'] = int(args.v7_fg_mmr_slots)
        cfg_sig['v7_fg_mmr_lambda'] = float(args.v7_fg_mmr_lambda)
        cfg_sig['v7_thinking_budget'] = int(args.v7_thinking_budget)
        cfg_sig['env_thinking'] = os.environ.get('TAB_THINKING', '')
        cfg_sig['env_thinking_budget'] = os.environ.get('TAB_THINKING_BUDGET', '')
        cfg_sig['env_max_tokens'] = os.environ.get('TAB_API_MAX_TOKENS', '')
        cfg_sig['env_img_max_side'] = os.environ.get('TAB_IMG_MAX_SIDE', '')
        cfg_sig['env_temperature'] = os.environ.get('TAB_GEN_TEMPERATURE', '')
        cfg_sig['cached_parse_sha256'] = cached_parse_sha256
        cfg_sig['dump_pool_schema'] = 'v7_pool_v1' if args.dump_pool_dir else ''
    sparf_code_sha = ''
    if args.arch != 'legacy':
        sparf_code_sha = _compute_sparf_code_sha256()
        cfg_sig['arch'] = args.arch
        cfg_sig['sparf_schema_rev'] = 'sparf3d_v2.1'
        cfg_sig['sparf_code_sha256'] = sparf_code_sha
        cfg_sig['sparf_top_m'] = int(args.sparf_top_m)
        cfg_sig['sparf_soft_thresh'] = float(args.sparf_soft_thresh)
        cfg_sig['sparf_seed_thresh'] = float(args.sparf_seed_thresh)
        cfg_sig['sparf_support_thresh'] = float(args.sparf_support_thresh)
        cfg_sig['sparf_tau_fine'] = float(args.sparf_tau_fine)
        cfg_sig['sparf_nms_iou'] = float(args.sparf_nms_iou)
        cfg_sig['sparf_ext_min_gain'] = float(args.sparf_ext_min_gain)
        cfg_sig['sparf_pass2_mode'] = str(args.sparf_pass2_mode)
        cfg_sig['sparf_winner_zoom'] = bool(args.sparf_winner_zoom)
        cfg_sig['sparf_pillar4'] = (not bool(args.no_sparf_pillar4))
        cfg_sig['sparf_k_zoom'] = int(args.sparf_k_zoom)
        cfg_sig['env_thinking'] = os.environ.get('TAB_THINKING', '')
        cfg_sig['env_thinking_budget'] = os.environ.get('TAB_THINKING_BUDGET', '')
        cfg_sig['env_max_tokens'] = os.environ.get('TAB_API_MAX_TOKENS', '')
        cfg_sig['env_img_max_side'] = os.environ.get('TAB_IMG_MAX_SIDE', '')
        cfg_sig['env_temperature'] = os.environ.get('TAB_GEN_TEMPERATURE', '')
        cfg_sig['cached_parse_sha256'] = cached_parse_sha256
        cfg_sig['dump_pool_schema'] = 'sparf_pool_v2' if args.dump_pool_dir else ''
        cfg_sig['rescue_policy'] = 'frozen_pre_vlm' if args.dump_pool_only else 'live_falsification'
    run_id = hashlib.sha256(
        json.dumps({'planned': planned_sig, 'cfg': cfg_sig}, sort_keys=True).encode('utf-8')
    ).hexdigest()[:16]

    # 严格 Run Manifest 隔离与断点续跑校验
    done = set()
    planned_id_set = {int(a['idx']) for a in anno_list}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    manifest_path = args.out + '.manifest.json'
    if os.path.exists(manifest_path):
        mf = json.load(open(manifest_path, encoding='utf-8'))
        if mf.get('run_id') != run_id and not args.allow_legacy_resume:
            raise RuntimeError(
                f"输出 manifest run_id 不一致 ({mf.get('run_id')} vs {run_id})，拒绝混写；如确需接续旧跑法请加 --allow_legacy_resume"
            )
    elif os.path.exists(args.out) and os.path.getsize(args.out) > 0 and not args.allow_legacy_resume:
        raise RuntimeError(f"输出文件 {args.out} 已存在但缺少 manifest，拒绝静默追加；请更换路径或加 --allow_legacy_resume")

    if not os.path.exists(manifest_path):
        with open(manifest_path, 'w', encoding='utf-8') as fmf:
            json.dump({'run_id': run_id, 'planned_ids': [int(a['idx']) for a in anno_list], 'cfg': cfg_sig}, fmf, ensure_ascii=False, indent=2)

    if args.arch != 'legacy' and args.dump_pool_dir:
        from our_method.sparf_pool_v2 import write_sparf_pool_v2_manifest
        write_sparf_pool_v2_manifest(
            args.dump_pool_dir,
            run_id=run_id,
            planned_ids=[int(a['idx']) for a in anno_list],
            cfg=cfg_sig,
            rescue_policy='frozen_pre_vlm' if args.dump_pool_only else 'live_falsification',
            sparf_code_sha256=sparf_code_sha,
        )

    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as f:
            for l_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec_old = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[warn] 忽略 {args.out} 第 {l_no} 行残行: {e}", flush=True)
                    continue
                if not args.allow_legacy_resume and rec_old.get('run_id') != run_id:
                    raise RuntimeError(f"{args.out} 第 {l_no} 行 run_id={rec_old.get('run_id')} 与当前 {run_id} 不一致")
                old_i = int(rec_old['idx'])
                if not args.allow_legacy_resume:
                    if old_i in done:
                        raise RuntimeError(f"{args.out} 第 {l_no} 行存在重复 idx={old_i}")
                    if old_i not in planned_id_set:
                        raise RuntimeError(f"{args.out} 第 {l_no} 行包含计划外 idx={old_i}")
                done.add(old_i)
    print(f"[e2e] run_id={run_id} 目标={len(anno_list)} 条，已完成跳过={len(done)} 条", flush=True)

    import torch
    from transformers import Sam3Processor, Sam3Model
    from agent.client import Client

    proc = Sam3Processor.from_pretrained(args.sam_path)
    model = Sam3Model.from_pretrained(args.sam_path, dtype=torch.float16).to('cuda:0').eval()
    zero_api_mode = bool((args.oracle_only or args.dump_pool_only) and args.cached_parse)
    if args.require_zero_api and not zero_api_mode:
        raise RuntimeError("--require_zero_api 拒绝实例化远程 API Client")
    client = None if zero_api_mode else Client(args.model)

    scene_cache = {}
    status_counts = {}
    written_ids = set(done)
    fout = open(args.out, 'a', encoding='utf-8')
    for n, a in enumerate(anno_list, 1):
        idx = int(a['idx'])
        if idx in done:
            continue
        t_q0 = time.time()
        profiler = _StageProfiler() if args.profile_stages else None
        rec = None
        last_err = None
        for _attempt in range(3):
            try:
                if args.arch == 'sparf3d':
                    rec = _run_sparf3d_query_wrapper(
                        idx, a['scene_id'], a['description'], a.get('gt_bbox'),
                        proc, model, client, args.scene_dir, args.frames_dir, args.img_dir,
                        scene_cache, parsed_override=parsed_map.get(idx), args=args,
                        run_id=run_id, sparf_code_sha256=sparf_code_sha, _profiler=profiler,
                    )
                else:
                    rec = run_single_query_e2e(
                        idx, a['scene_id'], a['description'], a.get('gt_bbox'),
                        proc, model, client,
                        args.scene_dir, args.frames_dir, args.img_dir,
                        scene_cache, k_frames=args.k_frames, thresh=args.thresh, tau_vc=args.tau_vc,
                        max_clusters=args.max_clusters, base_keep=args.base_keep, use_gallery=(not args.no_gallery),
                        coarse_frames=args.coarse_frames, coarse_res=args.coarse_res,
                        coarse_batch=args.coarse_batch,
                        fallback_coarse_frames=args.fallback_coarse_frames,
                        bbox_q_low=args.bbox_q_low, bbox_q_high=args.bbox_q_high,
                        bbox_tail_jump=args.bbox_tail_jump, erode_mask_px=args.erode_mask_px,
                        use_landmark_rank=(not args.no_landmark_rank),
                        landmark_weight=args.landmark_weight,
                        anchor_frames=args.anchor_frames,
                        reserve_robust=args.reserve_robust,
                        oracle_only=args.oracle_only,
                        parsed_override=parsed_map.get(idx),
                        use_two_pass=(not args.no_two_pass),
                        use_target_refine=(not args.no_target_refine),
                        refine_views=args.refine_views,
                        refine_thresh=args.refine_thresh,
                        refine_max_orig_frames=args.refine_max_orig_frames,
                        use_core_complete=(not args.no_core_complete),
                        core_views=args.core_views,
                        core_max_orig_frames=args.core_max_orig_frames,
                        use_floor_grounding=(not args.no_floor_ground),
                        use_active_rescue=(not args.no_active_rescue),
                        use_verifier_rescue=args.enable_verifier_rescue,
                        vc_linkage=args.vc_linkage,
                        vc_strict_depth=args.vc_strict_depth,
                        preserve_single_frame=args.preserve_single_frame,
                        expand_extra_frames=args.expand_extra_frames,
                        expand_alias=args.expand_alias,
                        joint_expand_frames=args.joint_expand_frames,
                        clean_mode=args.clean_mode,
                        dedup_iou=args.dedup_iou,
                        m2_trigger_max_base=args.m2_trigger_max_base,
                        m2_max_add=args.m2_max_add,
                        m2_min_score=args.m2_min_score,
                        m2_require_no_multiview=args.m2_require_no_multiview,
                        direct_finalist_max_n=args.direct_finalist_max_n,
                        no_tiebreak=args.no_tiebreak,
                        subtype_broad_union=args.subtype_broad_union,
                        core_min_vol_ratio=args.core_min_vol_ratio,
                        core_max_vol_ratio=args.core_max_vol_ratio,
                        core_preserve_orig=args.core_preserve_orig,
                        core_max_xy_ratio=args.core_max_xy_ratio,
                        shortlist_max_k=args.shortlist_max_k,
                        shortlist_pad_min=args.shortlist_pad_min,
                        dual_view_verify=args.dual_view_verify,
                        dual_view_min_clusters=args.dual_view_min_clusters,
                        dual_view_always=args.dual_view_always,
                        dump_pool_dir=args.dump_pool_dir,
                        dump_pool_only=args.dump_pool_only,
                        soft_tier_thresh=args.soft_tier_thresh,
                        soft_tier_trigger_max_base=args.soft_tier_trigger_max_base,
                        soft_tier_min_frames=args.soft_tier_min_frames,
                        soft_tier_mv_min_score=args.soft_tier_mv_min_score,
                        soft_tier_min_score=args.soft_tier_min_score,
                        soft_tier_max_add=args.soft_tier_max_add,
                        v7_anchor_zoom_frames=args.v7_anchor_zoom_frames,
                        v7_anchor_zoom_radius=args.v7_anchor_zoom_radius,
                        v7_fg_ranker=args.v7_fg_ranker,
                        v7_fg_base_keep=args.v7_fg_base_keep,
                        v7_fg_mmr_slots=args.v7_fg_mmr_slots,
                        v7_fg_mmr_lambda=args.v7_fg_mmr_lambda,
                        _profiler=profiler,
                    )
                break
            except Exception as e:
                import traceback
                last_err = e
                print(f"[e2e] idx={idx} 第{_attempt+1}次异常: {e}", flush=True)
                if _attempt < 2:
                    time.sleep(5)
                else:
                    traceback.print_exc()

        if rec is None:
            rec = {
                'idx': idx,
                'scene_id': a['scene_id'],
                'status': 'runtime_error',
                'pred_bbox': None,
                'pred_iou': 0.0,
                'pred_iou_raw': 0.0,
                'attempts': 3,
                'error': str(last_err)[:240],
                'elapsed_s': round(time.time() - t_q0, 1),
            }

        if profiler is not None:
            profiler.finish(rec)
        rec['run_id'] = run_id
        rec['type'] = a.get('type', 'unknown')
        st = rec.get('status', 'ok')
        status_counts[st] = status_counts.get(st, 0) + 1
        written_ids.add(idx)
        fout.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
        fout.flush()

        p_show = rec.get('pred_iou') or 0.0
        pre_show = rec.get('pred_iou_pre_refine') or 0.0
        or_show = rec.get('oracle_iou') or 0.0
        raw_show = rec.get('raw_oracle_iou') or 0.0
        print(
            f"[e2e] {n}/{len(anno_list)} idx={idx:3d} st={st} cls={str(rec.get('target_cls','')):12s} "
            f"簇={rec.get('n_clusters',0)}/{rec.get('n_raw_clusters', rec.get('n_clusters',0))} "
            f"选={rec.get('pick',0)} p2={int(bool(rec.get('two_pass_used')))} "
            f"IoU={p_show:.3f}(pre={pre_show:.3f}, ref={int(bool(rec.get('refine_applied')))}) "
            f"(神谕={or_show:.3f}/raw={raw_show:.3f}) {rec.get('elapsed_s',0)}s",
            flush=True,
        )
        if n > 12:
            for suf in ('_fp.jpg', '_hbev.jpg', '_gal.jpg', '_wctx.jpg', '_fbv.jpg', '_tb_wctx.jpg', '_tb_fbv.jpg', '_fp_vb.jpg', '_hbev_vb.jpg', '_dv_wctx.jpg', '_dv_fbv.jpg', '_verify.jpg', '_cs.jpg', '_rbox0.jpg', '_rbox1.jpg'):
                p_rm = os.path.join(args.img_dir, f'e2e_q{idx:03d}{suf}')
                if os.path.exists(p_rm):
                    try:
                        os.remove(p_rm)
                    except Exception:
                        pass
            for suf in ('_canon_bev.jpg', '_wide_rgb.jpg', '_strip3d.jpg', '_rgb_strip.jpg', '_r2_canon_bev.jpg', '_r2_wide_rgb.jpg', '_r2_strip3d.jpg', '_r2_rgb_strip.jpg', '_pair_bev.jpg', '_pair_rgb.jpg'):
                p_rm = os.path.join(args.img_dir, f'sparf_q{idx:03d}{suf}')
                if os.path.exists(p_rm):
                    try:
                        os.remove(p_rm)
                    except Exception:
                        pass

    fout.close()
    print(f"[e2e] RECONCILE planned={len(anno_list)} present={len(written_ids)} new_status={status_counts}", flush=True)
    print("[e2e] DONE", flush=True)


if __name__ == '__main__':
    main()
