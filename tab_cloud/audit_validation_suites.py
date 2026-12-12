# -*- coding: utf-8 -*-
"""三组顶会验证套件（Suite A / B / C）统一全精度 CPU 统计审计器。

特点：
  1. 严格 float64 全精度 3D IoU（先校验 6 个有限正尺寸），拒绝舍入误差翻转；
  2. 统一按场景聚类（scene_id）做有放回重采样 Paired Bootstrap 95% CI（B=10000, seed=42）；
  3. 精确双侧 McNemar p 值，以及 Suite A 2x2 析因交互风险差置信区间；
  4. Suite B 强制校验 Holdout 与 Dev 零场景重叠，否则直接报错退出；
  5. Suite C 同时输出 ReferIt3D Official Instance Match 与 3D IoU 双口径，以及 dev 重叠/未见场景分层。
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

TAB = os.environ.get('TAB_DIR', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'TAB-Agent')))
if TAB not in sys.path:
    sys.path.insert(0, TAB)

DIRECTIONAL_RE = re.compile(
    r'\b(?:left|right|front|behind|next\s+to|beside|closest|nearest|farthest|furthest|between|middle|center|second|third|fourth|2nd|3rd|4th)\b',
    re.I,
)

# TAB-Official ScanRefer 参考指标（论文释放结果与表1）
TAB_OFFICIAL_SR = {
    'acc50': 45.20,
    'hits50': 113,
    'n': 250,
    'acc25': 71.20,
    'miou': 0.4213,
    'unique50': 56.52,
    'multiple50': 38.61,
}
TAB_BASE_SR = {
    'acc50': 41.20,
    'hits50': 103,
    'n': 250,
    'acc25': 65.20,
    'miou': 0.3977,
    'unique50': 57.61,
    'multiple50': 31.65,
    'speed': 563.1,
}


def is_valid_bbox(b):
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


def iou_3d_exact(g, p):
    if not (is_valid_bbox(g) and is_valid_bbox(p)):
        return 0.0
    g = np.asarray(g, dtype=np.float64).reshape(6)
    p = np.asarray(p, dtype=np.float64).reshape(6)
    gmin, gmax = g[:3] - g[3:] * 0.5, g[:3] + g[3:] * 0.5
    pmin, pmax = p[:3] - p[3:] * 0.5, p[:3] + p[3:] * 0.5
    inter = np.maximum(0.0, np.minimum(gmax, pmax) - np.maximum(gmin, pmin))
    vi = float(inter.prod())
    if not math.isfinite(vi) or vi <= 0.0:
        return 0.0
    vg = float(g[3:].prod())
    vp = float(p[3:].prod())
    den = vg + vp - vi
    if not math.isfinite(den) or den <= 0.0:
        return 0.0
    v = vi / den
    return v if math.isfinite(v) else 0.0


def mcnemar_exact(b, c):
    n = int(b + c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, float(p))


def is_directional_query(desc):
    return bool(DIRECTIONAL_RE.search(str(desc or '')))


def scene_clustered_bootstrap_binary(anno_list, hits_a, hits_b, vals_a=None, vals_b=None, n_boot=10000, seed=42):
    """按 scene_id 聚类重采样计算 Acc 差值（pp）与可选连续指标（如 mIoU）差值的 95% CI。"""
    scene_to_pos = {}
    for pos, a in enumerate(anno_list):
        scene_to_pos.setdefault(str(a['scene_id']), []).append(pos)
    groups = [np.asarray(idxs, dtype=int) for idxs in scene_to_pos.values()]
    n_scenes = len(groups)
    ha = np.asarray(hits_a, dtype=np.float64)
    hb = np.asarray(hits_b, dtype=np.float64)

    scene_n = np.array([len(g) for g in groups], dtype=np.float64)
    scene_dh = np.array([(ha[g] - hb[g]).sum() for g in groups], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx_draw = rng.integers(0, n_scenes, size=(int(n_boot), n_scenes))
    tot_q = scene_n[idx_draw].sum(axis=1)
    acc_diffs = (scene_dh[idx_draw].sum(axis=1) / tot_q) * 100.0
    res = {
        'n_scenes': n_scenes,
        'acc_diff_pp': float((ha.mean() - hb.mean()) * 100.0),
        'acc_ci95': (float(np.percentile(acc_diffs, 2.5)), float(np.percentile(acc_diffs, 97.5))),
    }
    if vals_a is not None and vals_b is not None:
        va = np.asarray(vals_a, dtype=np.float64)
        vb = np.asarray(vals_b, dtype=np.float64)
        scene_dm = np.array([(va[g] - vb[g]).sum() for g in groups], dtype=np.float64)
        m_diffs = scene_dm[idx_draw].sum(axis=1) / tot_q
        res['val_diff'] = float(va.mean() - vb.mean())
        res['val_ci95'] = (float(np.percentile(m_diffs, 2.5)), float(np.percentile(m_diffs, 97.5)))
    return res


def interaction_2x2_bootstrap(anno_list, hits_00, hits_10, hits_01, hits_11, n_boot=10000, seed=42):
    """计算 2x2 析因交互风险差 (h11 - h01 - h10 + h00) 的点估计（pp）与场景聚类 95% CI。"""
    scene_to_pos = {}
    for pos, a in enumerate(anno_list):
        scene_to_pos.setdefault(str(a['scene_id']), []).append(pos)
    groups = [np.asarray(idxs, dtype=int) for idxs in scene_to_pos.values()]
    n_scenes = len(groups)
    d = (
        np.asarray(hits_11, dtype=np.float64)
        - np.asarray(hits_01, dtype=np.float64)
        - np.asarray(hits_10, dtype=np.float64)
        + np.asarray(hits_00, dtype=np.float64)
    )
    scene_n = np.array([len(g) for g in groups], dtype=np.float64)
    scene_dd = np.array([d[g].sum() for g in groups], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx_draw = rng.integers(0, n_scenes, size=(int(n_boot), n_scenes))
    tot_q = scene_n[idx_draw].sum(axis=1)
    diffs_pp = (scene_dd[idx_draw].sum(axis=1) / tot_q) * 100.0
    return {
        'interaction_pp': float(d.mean() * 100.0),
        'ci95_pp': (float(np.percentile(diffs_pp, 2.5)), float(np.percentile(diffs_pp, 97.5))),
    }


def load_jsonl_indexed(anno_list, path, box_key='pred_bbox'):
    rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    by_idx = {}
    dup_ids = []
    for r in rows:
        rid = int(r['idx'])
        if rid in by_idx:
            dup_ids.append(rid)
        by_idx[rid] = r
    planned = [int(a['idx']) for a in anno_list]
    missing = [i for i in planned if i not in by_idx]
    extra = sorted(set(by_idx.keys()) - set(planned))
    ious = []
    times = []
    status_counts = {}
    for a in anno_list:
        rid = int(a['idx'])
        rec = by_idx.get(rid)
        if rec is None:
            ious.append(0.0)
            status_counts['missing_record'] = status_counts.get('missing_record', 0) + 1
            continue
        st = str(rec.get('status', 'ok'))
        status_counts[st] = status_counts.get(st, 0) + 1
        pb = rec.get(box_key)
        ious.append(iou_3d_exact(a['gt_bbox'], pb))
        t_v = rec.get('elapsed_s', rec.get('seconds'))
        if t_v is not None:
            times.append(float(t_v))
    return {
        'path': path,
        'by_idx': by_idx,
        'dup_ids': dup_ids,
        'missing_ids': missing,
        'extra_ids': extra,
        'ious': ious,
        'times': times,
        'status_counts': status_counts,
    }


def _paired_summary_line(name_a, name_b, anno_list, hits_a, hits_b, vals_a=None, vals_b=None):
    b = sum(1 for ha, hb in zip(hits_a, hits_b) if ha and not hb)
    c = sum(1 for ha, hb in zip(hits_a, hits_b) if hb and not ha)
    p = mcnemar_exact(b, c)
    bt = scene_clustered_bootstrap_binary(anno_list, hits_a, hits_b, vals_a, vals_b)
    ci_s = f"[{bt['acc_ci95'][0]:+.2f}, {bt['acc_ci95'][1]:+.2f}]pp"
    m_txt = ""
    if vals_a is not None and vals_b is not None:
        m_txt = f" | mIoU diff={bt['val_diff']:+.4f} CI=[{bt['val_ci95'][0]:+.4f}, {bt['val_ci95'][1]:+.4f}]"
    return f"  {name_a} vs {name_b}: diff={bt['acc_diff_pp']:+.2f}pp (+{b}/-{c}), McNemar p={p:.4f} | scene-boot CI={ci_s}{m_txt}"


def match_nr3d_id(pred_bbox, scene_bboxes):
    if not is_valid_bbox(pred_bbox):
        return -1
    pb = np.asarray(pred_bbox, dtype=np.float64).reshape(6)
    pred_id, max_iou = -1, 0.0
    for idx_b, bbox in enumerate(scene_bboxes):
        v = iou_3d_exact(pb, bbox)
        if v > max_iou:
            max_iou = v
            pred_id = idx_b
    if max_iou == 0.0:
        min_d = 1e12
        for idx_b, bbox in enumerate(scene_bboxes):
            d = float(np.linalg.norm(np.asarray(bbox[:3], dtype=np.float64) - pb[:3]))
            if d < min_d:
                min_d = d
                pred_id = idx_b
    return pred_id


def audit_ablation(args):
    anno_list = json.load(open(args.anno, encoding='utf-8'))
    lines = [f"=== Suite A: Matched-Pool Causal Ablation Audit (n={len(anno_list)}) ==="]

    # 1. E2E-v6.3 Adaptive Dual-View matched-pool audit
    if args.v63_jsonl and os.path.exists(args.v63_jsonl):
        rows = {int(r['idx']): r for r in (json.loads(l) for l in open(args.v63_jsonl, encoding='utf-8') if l.strip())}
        sv_hits, dv_pre_hits, fin_hits = [], [], []
        sv_ious, dv_pre_ious, fin_ious = [], [], []
        trig_cnt, dis_cnt = 0, 0
        for a in anno_list:
            rec = rows.get(int(a['idx']), {})
            pre_v = float(rec.get('pred_iou_pre_refine') or 0.0)
            sv_raw = rec.get('pred_iou_single_view')
            sv_v = float(sv_raw) if sv_raw is not None else pre_v
            fin_v = iou_3d_exact(a['gt_bbox'], rec.get('pred_bbox'))
            sv_ious.append(sv_v)
            dv_pre_ious.append(pre_v)
            fin_ious.append(fin_v)
            sv_hits.append(sv_v >= 0.5)
            dv_pre_hits.append(pre_v >= 0.5)
            fin_hits.append(fin_v >= 0.5)
            if rec.get('dual_view_triggered'):
                trig_cnt += 1
            if rec.get('dual_view_disagreed'):
                dis_cnt += 1
        n = len(anno_list)
        lines.append("\n[A0] Matched-Pool Adaptive Dual-View Verification (E2E-v6.3):")
        lines.append(f"  Triggered={trig_cnt}/{n} | Disagreed={dis_cnt}/{n}")
        lines.append(f"  SingleView (pre-refine) : {sum(sv_hits)}/{n} ({sum(sv_hits)/n*100:.2f}%) | mIoU={np.mean(sv_ious):.4f}")
        lines.append(f"  DualView   (pre-refine) : {sum(dv_pre_hits)}/{n} ({sum(dv_pre_hits)/n*100:.2f}%) | mIoU={np.mean(dv_pre_ious):.4f}")
        lines.append(f"  DualView + CoreRefine   : {sum(fin_hits)}/{n} ({sum(fin_hits)/n*100:.2f}%) | mIoU={np.mean(fin_ious):.4f}")
        lines.append(_paired_summary_line("DualView(pre)", "SingleView(pre)", anno_list, dv_pre_hits, sv_hits, dv_pre_ious, sv_ious))
        lines.append(_paired_summary_line("DualView+Core", "DualView(pre)", anno_list, fin_hits, dv_pre_hits, fin_ious, dv_pre_ious))

    # 2. 2x2 Backend Matched-Pool Ablation
    arm_paths = {
        'world_notbl': args.world_notbl or (os.path.join(args.ablation_dir, 'results_world_notbl.jsonl') if args.ablation_dir else ''),
        'hbev_notbl': args.hbev_notbl or (os.path.join(args.ablation_dir, 'results_hbev_notbl.jsonl') if args.ablation_dir else ''),
        'world_tbl': args.world_tbl or (os.path.join(args.ablation_dir, 'results_world_tbl.jsonl') if args.ablation_dir else ''),
        'hbev_tbl': args.hbev_tbl or (os.path.join(args.ablation_dir, 'results_hbev_tbl.jsonl') if args.ablation_dir else ''),
    }
    loaded = {}
    for arm, p in arm_paths.items():
        if p and os.path.exists(p):
            loaded[arm] = load_jsonl_indexed(anno_list, p)

    if loaded:
        dir_mask = [is_directional_query(a['description']) for a in anno_list]
        n = len(anno_list)
        n_dir = sum(dir_mask)
        lines.append(f"\n[A1] Matched-Pool 2x2 Backend Ablation (directional queries={n_dir}/{n}):")
        for arm in ('world_notbl', 'hbev_notbl', 'world_tbl', 'hbev_tbl'):
            if arm not in loaded:
                lines.append(f"  [MISSING] {arm}")
                continue
            d = loaded[arm]
            ious = d['ious']
            h50 = [x >= 0.5 for x in ious]
            h25 = [x >= 0.25 for x in ious]
            dir_acc = (sum(h for h, m in zip(h50, dir_mask) if m) / n_dir * 100.0) if n_dir > 0 else 0.0
            non_acc = (sum(h for h, m in zip(h50, dir_mask) if not m) / max(1, n - n_dir) * 100.0)
            lines.append(
                f"  {arm:12s}: @0.5={sum(h50)}/{n} ({sum(h50)/n*100:.2f}%) | @0.25={sum(h25)/n*100:.2f}% | "
                f"mIoU={np.mean(ious):.4f} | dir@0.5={dir_acc:.2f}% | non-dir@0.5={non_acc:.2f}% | miss={len(d['missing_ids'])}"
            )
        if all(k in loaded for k in ('world_notbl', 'hbev_notbl', 'world_tbl', 'hbev_tbl')):
            h00 = [x >= 0.5 for x in loaded['world_notbl']['ious']]
            h10 = [x >= 0.5 for x in loaded['hbev_notbl']['ious']]
            h01 = [x >= 0.5 for x in loaded['world_tbl']['ious']]
            h11 = [x >= 0.5 for x in loaded['hbev_tbl']['ious']]
            lines.append(_paired_summary_line("hbev_notbl", "world_notbl", anno_list, h10, h00, loaded['hbev_notbl']['ious'], loaded['world_notbl']['ious']))
            lines.append(_paired_summary_line("world_tbl", "world_notbl", anno_list, h01, h00, loaded['world_tbl']['ious'], loaded['world_notbl']['ious']))
            lines.append(_paired_summary_line("hbev_tbl", "world_tbl", anno_list, h11, h01, loaded['hbev_tbl']['ious'], loaded['world_tbl']['ious']))
            lines.append(_paired_summary_line("hbev_tbl", "hbev_notbl", anno_list, h11, h10, loaded['hbev_tbl']['ious'], loaded['hbev_notbl']['ious']))
            lines.append(_paired_summary_line("hbev_tbl", "world_notbl", anno_list, h11, h00, loaded['hbev_tbl']['ious'], loaded['world_notbl']['ious']))
            inter = interaction_2x2_bootstrap(anno_list, h00, h10, h01, h11)
            lines.append(
                f"  2x2 Interaction (Heading x Table) = {inter['interaction_pp']:+.2f}pp | "
                f"scene-boot 95% CI=[{inter['ci95_pp'][0]:+.2f}, {inter['ci95_pp'][1]:+.2f}]pp"
            )

    # 3. Matched-Mask Frontend Clustering Ablation
    if args.cluster_jsonl and os.path.exists(args.cluster_jsonl):
        rows = {int(r['idx']): r for r in (json.loads(l) for l in open(args.cluster_jsonl, encoding='utf-8') if l.strip())}
        ab_ors, vc_ors, ab_nc, vc_nc = [], [], [], []
        for a in anno_list:
            rec = rows.get(int(a['idx']), {})
            ab_b = [iou_3d_exact(a['gt_bbox'], b) for b in rec.get('aabb_top14_bboxes', [])]
            vc_b = [iou_3d_exact(a['gt_bbox'], b) for b in rec.get('vc_top14_bboxes', [])]
            ab_ors.append(max(ab_b) if ab_b else 0.0)
            vc_ors.append(max(vc_b) if vc_b else 0.0)
            ab_nc.append(int(rec.get('aabb_n_clusters', 0)))
            vc_nc.append(int(rec.get('vc_n_clusters', 0)))
        n = len(anno_list)
        ab_h50 = [x >= 0.5 for x in ab_ors]
        vc_h50 = [x >= 0.5 for x in vc_ors]
        lines.append(f"\n[A2] Matched-Mask Frontend Clustering Ablation (AABB-Union vs View-Consensus, n={n}):")
        lines.append(f"  AABB-Union    : Oracle@0.5={sum(ab_h50)}/{n} ({sum(ab_h50)/n*100:.2f}%) | Oracle@0.25={sum(x>=0.25 for x in ab_ors)/n*100:.2f}% | Oracle mIoU={np.mean(ab_ors):.4f} | mean_clusters={np.mean(ab_nc):.2f}")
        lines.append(f"  View-Consensus: Oracle@0.5={sum(vc_h50)}/{n} ({sum(vc_h50)/n*100:.2f}%) | Oracle@0.25={sum(x>=0.25 for x in vc_ors)/n*100:.2f}% | Oracle mIoU={np.mean(vc_ors):.4f} | mean_clusters={np.mean(vc_nc):.2f}")
        lines.append(_paired_summary_line("View-Consensus", "AABB-Union", anno_list, vc_h50, ab_h50, vc_ors, ab_ors))

    return "\n".join(lines)


def _format_run_metrics(label, anno_list, loaded):
    n = len(anno_list)
    ious = loaded['ious']
    h50 = [x >= 0.5 for x in ious]
    h25 = [x >= 0.25 for x in ious]
    u_idx = [i for i, a in enumerate(anno_list) if a.get('type') == 'unique']
    m_idx = [i for i, a in enumerate(anno_list) if a.get('type') == 'multiple']
    u50 = (sum(h50[i] for i in u_idx) / len(u_idx) * 100.0) if u_idx else 0.0
    m50 = (sum(h50[i] for i in m_idx) / len(m_idx) * 100.0) if m_idx else 0.0
    times = loaded['times']
    t_str = (
        f"mean={np.mean(times):.1f}s p50={np.median(times):.1f}s p95={np.percentile(times, 95):.1f}s"
        if times else "N/A"
    )
    return (
        f"  [{label}] n={n} dup={len(loaded['dup_ids'])} miss={len(loaded['missing_ids'])} extra={len(loaded['extra_ids'])} | "
        f"@0.5={sum(h50)}/{n} ({sum(h50)/n*100:.2f}%) | @0.25={sum(h25)}/{n} ({sum(h25)/n*100:.2f}%) | "
        f"mIoU={np.mean(ious):.4f} | unique={u50:.2f}% | multiple={m50:.2f}% | speed=({t_str})"
    ), h50, ious, u50, m50


def audit_holdout(args):
    anno_list = json.load(open(args.anno, encoding='utf-8'))
    dev_anno = json.load(open(args.dev_anno, encoding='utf-8'))
    ho_scenes = {str(a['scene_id']) for a in anno_list}
    dev_scenes = {str(a['scene_id']) for a in dev_anno}
    overlap = sorted(ho_scenes & dev_scenes)
    if overlap:
        raise RuntimeError(f"SCENE OVERLAP VIOLATION between holdout and dev: {overlap}")

    lines = [
        f"=== Suite B: Scene-Disjoint ScanRefer Holdout Audit (n={len(anno_list)}, holdout_scenes={len(ho_scenes)}, dev_scenes={len(dev_scenes)}, overlap=0) ===",
        f"Reference TAB-Official (dev-250): @0.5={TAB_OFFICIAL_SR['acc50']:.2f}% | @0.25={TAB_OFFICIAL_SR['acc25']:.2f}% | mIoU={TAB_OFFICIAL_SR['miou']:.4f} | unique={TAB_OFFICIAL_SR['unique50']:.2f}% | multiple={TAB_OFFICIAL_SR['multiple50']:.2f}%",
        f"Reference TAB-Base     (dev-250): @0.5={TAB_BASE_SR['acc50']:.2f}% | @0.25={TAB_BASE_SR['acc25']:.2f}% | mIoU={TAB_BASE_SR['miou']:.4f} | unique={TAB_BASE_SR['unique50']:.2f}% | multiple={TAB_BASE_SR['multiple50']:.2f}% | speed={TAB_BASE_SR['speed']:.1f}s/q",
    ]
    e2e_d = load_jsonl_indexed(anno_list, args.e2e_jsonl) if (args.e2e_jsonl and os.path.exists(args.e2e_jsonl)) else None
    base_d = load_jsonl_indexed(anno_list, args.base_jsonl) if (args.base_jsonl and os.path.exists(args.base_jsonl)) else None

    if base_d:
        txt, b_h50, b_ious, _, _ = _format_run_metrics("TAB-Base (Holdout)", anno_list, base_d)
        lines.append(txt)
    if e2e_d:
        txt, e_h50, e_ious, eu, em = _format_run_metrics("E2E-Frozen (Holdout)", anno_list, e2e_d)
        lines.append(txt)
        e_acc50 = sum(e_h50) / len(anno_list) * 100.0
        e_acc25 = sum(x >= 0.25 for x in e_ious) / len(anno_list) * 100.0
        e_miou = float(np.mean(e_ious))
        lines.append(
            f"  vs TAB-Official (dev-250 ref): @0.5={e_acc50 - TAB_OFFICIAL_SR['acc50']:+.2f}pp | "
            f"@0.25={e_acc25 - TAB_OFFICIAL_SR['acc25']:+.2f}pp | mIoU={e_miou - TAB_OFFICIAL_SR['miou']:+.4f} | "
            f"unique={eu - TAB_OFFICIAL_SR['unique50']:+.2f}pp | multiple={em - TAB_OFFICIAL_SR['multiple50']:+.2f}pp"
        )
        lines.append(
            f"  vs TAB-Base (dev-250 ref)    : @0.5={e_acc50 - TAB_BASE_SR['acc50']:+.2f}pp | "
            f"@0.25={e_acc25 - TAB_BASE_SR['acc25']:+.2f}pp | mIoU={e_miou - TAB_BASE_SR['miou']:+.4f} | "
            f"unique={eu - TAB_BASE_SR['unique50']:+.2f}pp | multiple={em - TAB_BASE_SR['multiple50']:+.2f}pp"
        )
    if e2e_d and base_d:
        lines.append(_paired_summary_line("E2E-Frozen", "TAB-Base(Holdout)", anno_list, e_h50, b_h50, e_ious, b_ious))
        # Unique & multiple paired breakdown
        for sub_t in ('unique', 'multiple'):
            sub_idx = [i for i, a in enumerate(anno_list) if a.get('type') == sub_t]
            if sub_idx:
                sa = [e_h50[i] for i in sub_idx]
                sb = [b_h50[i] for i in sub_idx]
                sub_anno = [anno_list[i] for i in sub_idx]
                lines.append(_paired_summary_line(f"E2E({sub_t})", f"Base({sub_t})", sub_anno, sa, sb))
    return "\n".join(lines)


def audit_nr3d(args):
    nr3d_gt = json.load(open(args.nr3d_gt, encoding='utf-8'))
    nr3d_raw = json.load(open(args.nr3d_raw, encoding='utf-8')) if (args.nr3d_raw and os.path.exists(args.nr3d_raw)) else []
    dev_anno = json.load(open(args.dev_anno, encoding='utf-8')) if (args.dev_anno and os.path.exists(args.dev_anno)) else []
    dev_scenes = {str(a['scene_id']) for a in dev_anno}

    # Missing scene disclosure
    gt_orig_idxs = {int(x.get('orig_idx', x['idx'])) for x in nr3d_gt}
    missing_raw = [x for i, x in enumerate(nr3d_raw) if i not in gt_orig_idxs] if nr3d_raw else []
    lines = [
        f"=== Suite C: Nr3D Zero-Tuning Cross-Dataset Audit (evaluated n={len(nr3d_gt)}, raw_total={len(nr3d_raw) or len(nr3d_gt)}, missing_raw={len(missing_raw)}) ===",
        f"Reference ScanRefer TAB-Official: @0.5={TAB_OFFICIAL_SR['acc50']:.2f}% | @0.25={TAB_OFFICIAL_SR['acc25']:.2f}% | mIoU={TAB_OFFICIAL_SR['miou']:.4f}",
        f"Reference ScanRefer TAB-Base    : @0.5={TAB_BASE_SR['acc50']:.2f}% | @0.25={TAB_BASE_SR['acc25']:.2f}% | mIoU={TAB_BASE_SR['miou']:.4f}",
    ]
    if missing_raw:
        miss_sc = sorted({x['scene_id'] for x in missing_raw})
        lines.append(f"  [DISCLOSURE] Missing scenes ({len(miss_sc)}): {miss_sc[:10]} | easy={sum(x.get('easy_or_hard')=='easy' for x in missing_raw)} hard={sum(x.get('easy_or_hard')=='hard' for x in missing_raw)}")

    scene_bboxes_map = {}
    if args.scene_dir and os.path.isdir(args.scene_dir):
        from datasets.nr3d import load_bboxes, read_axis_alignment
        for x in nr3d_gt:
            sc = x['scene_id']
            if sc not in scene_bboxes_map and os.path.isdir(os.path.join(args.scene_dir, sc)):
                sc_p = os.path.join(args.scene_dir, sc)
                axis = read_axis_alignment(os.path.join(sc_p, f'{sc}.txt'))
                _, bboxes = load_bboxes(
                    os.path.join(sc_p, f'{sc}_vh_clean_2.ply'),
                    os.path.join(sc_p, f'{sc}_vh_clean_2.0.010000.segs.json'),
                    os.path.join(sc_p, f'{sc}.aggregation.json'),
                    axis,
                )
                scene_bboxes_map[sc] = bboxes

    # Align TAB-Official Nr3D reference JSON by (scene_id, object_id, normalized description)
    off_map = {}
    if args.official_json and os.path.exists(args.official_json):
        nro = json.load(open(args.official_json, encoding='utf-8'))
        by_key = {}
        for x in nro:
            k_exact = (str(x['scene_id']), int(x['object_id']), str(x['query']).strip())
            k_norm = (str(x['scene_id']), int(x['object_id']), re.sub(r'\s+', ' ', str(x['query']).strip().lower()))
            by_key[k_exact] = x
            by_key.setdefault(('norm',) + k_norm, x)
        for a in nr3d_gt:
            k_exact = (str(a['scene_id']), int(a['object_id']), str(a['description']).strip())
            k_norm = ('norm', str(a['scene_id']), int(a['object_id']), re.sub(r'\s+', ' ', str(a['description']).strip().lower()))
            rec_o = by_key.get(k_exact) or by_key.get(k_norm)
            if rec_o is not None:
                off_map[int(a['idx'])] = rec_o

    def _eval_nr3d_run(label, loaded_or_map, is_official=False):
        n = len(nr3d_gt)
        ious, h50, h25, match_hits = [], [], [], []
        sub_h50 = {'easy': [], 'hard': [], 'dep': [], 'indep': [], 'dev_overlap': [], 'unseen': []}
        sub_m = {'easy': [], 'hard': [], 'dep': [], 'indep': [], 'dev_overlap': [], 'unseen': []}
        for a in nr3d_gt:
            rid = int(a['idx'])
            rec = loaded_or_map.get(rid) if is_official else loaded_or_map['by_idx'].get(rid)
            pb = rec.get('pred_bbox') if rec else None
            v_iou = iou_3d_exact(a['gt_bbox'], pb)
            ious.append(v_iou)
            i50 = (v_iou >= 0.5)
            h50.append(i50)
            h25.append(v_iou >= 0.25)
            sc = str(a['scene_id'])
            if sc in scene_bboxes_map:
                pid = match_nr3d_id(pb, scene_bboxes_map[sc])
                hm = (pid == int(a['object_id']))
            elif is_official and rec is not None:
                hm = float(rec.get('matched_gt_iou', 0.0)) >= 0.99
            else:
                hm = i50
            match_hits.append(hm)
            sc_tag = 'dev_overlap' if sc in dev_scenes else 'unseen'
            for k in (a.get('easy_or_hard', 'unknown'), a.get('dep_or_indep', 'unknown'), sc_tag):
                if k in sub_h50:
                    sub_h50[k].append(i50)
                    sub_m[k].append(hm)
        match_mode = 'ReferIt3D-Mesh-ID' if len(scene_bboxes_map) == len({a['scene_id'] for a in nr3d_gt}) else 'Partial/Fallback'
        lines.append(
            f"  [{label}] n={n} match_mode={match_mode} | OfficialMatch={sum(match_hits)}/{n} ({np.mean(match_hits)*100:.2f}%) | "
            f"@0.5={sum(h50)}/{n} ({np.mean(h50)*100:.2f}%) | @0.25={np.mean(h25)*100:.2f}% | mIoU={np.mean(ious):.4f}"
        )
        lines.append(
            "    Match sub: "
            + " ".join(f"{k}={np.mean(sub_m[k])*100:.1f}%(n={len(sub_m[k])})" for k in ('easy', 'hard', 'dep', 'indep', 'dev_overlap', 'unseen') if sub_m[k])
        )
        lines.append(
            "    IoU50 sub: "
            + " ".join(f"{k}={np.mean(sub_h50[k])*100:.1f}%" for k in ('easy', 'hard', 'dep', 'indep', 'dev_overlap', 'unseen') if sub_h50[k])
        )
        return h50, ious, match_hits

    if off_map:
        lines.append(f"  [INFO] Matched TAB-Official Nr3D rows: {len(off_map)}/{len(nr3d_gt)}")
        o_h50, o_ious, o_match = _eval_nr3d_run("TAB-Official (Nr3D)", off_map, is_official=True)
    else:
        o_h50 = o_ious = o_match = None

    b_h50 = b_ious = b_match = None
    if args.base_jsonl and os.path.exists(args.base_jsonl):
        base_d = load_jsonl_indexed(nr3d_gt, args.base_jsonl)
        b_h50, b_ious, b_match = _eval_nr3d_run("TAB-Base (Nr3D)", base_d)

    if args.e2e_jsonl and os.path.exists(args.e2e_jsonl):
        e2e_d = load_jsonl_indexed(nr3d_gt, args.e2e_jsonl)
        e_h50, e_ious, e_match = _eval_nr3d_run("E2E-Frozen (Nr3D)", e2e_d)
        if b_h50 is not None:
            lines.append(_paired_summary_line("E2E(OfficialMatch)", "TAB-Base(OfficialMatch)", nr3d_gt, e_match, b_match))
            lines.append(_paired_summary_line("E2E(IoU@0.5)", "TAB-Base(IoU@0.5)", nr3d_gt, e_h50, b_h50, e_ious, b_ious))
        if o_h50 is not None:
            lines.append(_paired_summary_line("E2E(OfficialMatch)", "TAB-Official(OfficialMatch)", nr3d_gt, e_match, o_match))
            lines.append(_paired_summary_line("E2E(IoU@0.5)", "TAB-Official(IoU@0.5)", nr3d_gt, e_h50, o_h50, e_ious, o_ious))

    return "\n".join(lines)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True, choices=['ablation', 'holdout', 'nr3d'])
    ap.add_argument('--anno', default=os.path.join(base_dir, 'anno_250_with_gt.json'))
    ap.add_argument('--dev_anno', default=os.path.join(base_dir, 'anno_250_with_gt.json'))
    ap.add_argument('--ablation_dir', default='')
    ap.add_argument('--world_notbl', default='')
    ap.add_argument('--hbev_notbl', default='')
    ap.add_argument('--world_tbl', default='')
    ap.add_argument('--hbev_tbl', default='')
    ap.add_argument('--v63_jsonl', default='')
    ap.add_argument('--cluster_jsonl', default='')
    ap.add_argument('--e2e_jsonl', default='')
    ap.add_argument('--base_jsonl', default='')
    ap.add_argument('--nr3d_gt', default=os.path.join(base_dir, 'data_nr3d', 'nr3d_250_with_gt.json'))
    ap.add_argument('--nr3d_raw', default=os.path.join(base_dir, 'data_nr3d', 'nr3d_val_250_refined.json'))
    ap.add_argument('--official_json', default=os.path.join(os.path.dirname(base_dir), 'TAB-Agent', 'results', 'nr3d_results.json'))
    ap.add_argument('--scene_dir', default='')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    if args.suite == 'ablation':
        report = audit_ablation(args)
    elif args.suite == 'holdout':
        report = audit_holdout(args)
    else:
        report = audit_nr3d(args)

    print(report)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(report + '\n')
        print(f'\n[audit] Saved report -> {args.out}')


if __name__ == '__main__':
    main()
