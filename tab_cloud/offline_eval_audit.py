# -*- coding: utf-8 -*-
"""独立全精度离线 CPU 审计与重算脚本：
严格按 anno_250_with_gt.json 的稳定 idx 左连接，从原始 pred_bbox 与 gt_bbox 以 float64 全精度重算 3D IoU，
核查缺行/重行/scene_id 一致性/4位小数舍入边界翻转，并计算精确双侧 McNemar p 值与场景聚类 Bootstrap 95% CI。
"""
import argparse
import json
import math
import os
import sys

import numpy as np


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


def scene_clustered_bootstrap_ci(anno_list, ious_a, ious_b, n_boot=10000, seed=42):
    """按 scene_id 聚类有放回重采样计算 Acc@0.5 差值（pp）与 mIoU 差值（A - B）的 95% 置信区间。"""
    scene_to_pos = {}
    for pos, a in enumerate(anno_list):
        scene_to_pos.setdefault(a['scene_id'], []).append(pos)
    groups = [np.asarray(idxs, dtype=int) for idxs in scene_to_pos.values()]
    n_scenes = len(groups)

    hit_a = np.asarray([1.0 if x >= 0.5 else 0.0 for x in ious_a], dtype=np.float64)
    hit_b = np.asarray([1.0 if x >= 0.5 else 0.0 for x in ious_b], dtype=np.float64)
    val_a = np.asarray(ious_a, dtype=np.float64)
    val_b = np.asarray(ious_b, dtype=np.float64)

    scene_n = np.array([len(g) for g in groups], dtype=np.float64)
    scene_dh = np.array([(hit_a[g] - hit_b[g]).sum() for g in groups], dtype=np.float64)
    scene_dm = np.array([(val_a[g] - val_b[g]).sum() for g in groups], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx_draw = rng.integers(0, n_scenes, size=(int(n_boot), n_scenes))
    tot_q = scene_n[idx_draw].sum(axis=1)
    acc_diffs = (scene_dh[idx_draw].sum(axis=1) / tot_q) * 100.0
    miou_diffs = scene_dm[idx_draw].sum(axis=1) / tot_q

    return {
        'n_scenes': n_scenes,
        'acc_ci95': (float(np.percentile(acc_diffs, 2.5)), float(np.percentile(acc_diffs, 97.5))),
        'miou_ci95': (float(np.percentile(miou_diffs, 2.5)), float(np.percentile(miou_diffs, 97.5))),
    }


def load_and_audit_run(anno_list, path, logged_key='pred_iou', box_key='pred_bbox'):
    rows_raw = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    by_idx = {}
    dup_ids = []
    for r in rows_raw:
        rid = int(r['idx'])
        if rid in by_idx:
            dup_ids.append(rid)
        by_idx[rid] = r

    planned_ids = [int(a['idx']) for a in anno_list]
    missing_ids = [i for i in planned_ids if i not in by_idx]
    extra_ids = sorted(set(by_idx.keys()) - set(planned_ids))
    scene_mismatch = []
    invalid_boxes = []
    recomputed_ious = []
    logged_ious = []
    flips_50 = []
    flips_25 = []
    times = []

    for a in anno_list:
        rid = int(a['idx'])
        rec = by_idx.get(rid)
        if rec is None:
            recomputed_ious.append(0.0)
            logged_ious.append(0.0)
            continue
        if rec.get('scene_id') != a['scene_id']:
            scene_mismatch.append((rid, rec.get('scene_id'), a['scene_id']))
        pb = rec.get(box_key)
        if pb is not None and not is_valid_bbox(pb):
            invalid_boxes.append((rid, pb))
        ex_iou = iou_3d_exact(a['gt_bbox'], pb)
        lg_iou = float(rec.get(logged_key) or 0.0)
        recomputed_ious.append(ex_iou)
        logged_ious.append(lg_iou)
        if (ex_iou >= 0.5) != (lg_iou >= 0.5):
            flips_50.append((rid, lg_iou, ex_iou))
        if (ex_iou >= 0.25) != (lg_iou >= 0.25):
            flips_25.append((rid, lg_iou, ex_iou))
        t_val = rec.get('elapsed_s', rec.get('seconds'))
        if t_val is not None:
            times.append(float(t_val))

    return {
        'path': path,
        'n_planned': len(anno_list),
        'n_rows': len(rows_raw),
        'dup_ids': dup_ids,
        'missing_ids': missing_ids,
        'extra_ids': extra_ids,
        'scene_mismatch': scene_mismatch,
        'invalid_boxes': invalid_boxes,
        'flips_50': flips_50,
        'flips_25': flips_25,
        'ious': recomputed_ious,
        'logged_ious': logged_ious,
        'by_idx': by_idx,
        'mean_s': float(np.mean(times)) if times else None,
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--anno', default=os.path.join(base_dir, 'anno_250_with_gt.json'))
    ap.add_argument('--results_dir', default='')
    ap.add_argument('--out', default=os.path.join(base_dir, 'e2e_results', 'audit_full250_cpu_replay.txt'))
    args = ap.parse_args()

    anno_list = json.load(open(args.anno, encoding='utf-8'))
    anno_list.sort(key=lambda a: int(a['idx']))
    n = len(anno_list)
    n_scenes = len({a['scene_id'] for a in anno_list})
    e2e_dir = args.results_dir if args.results_dir else os.path.join(base_dir, 'e2e_results')

    runs_spec = [
        ('TAB-Base', os.path.join(base_dir, 'results_full250', 'results.jsonl'), 'iou', 'pred_bbox'),
        ('E2E-v2.1', os.path.join(e2e_dir, 'results_e2e_full250_v21.jsonl'), 'pred_iou', 'pred_bbox'),
        ('E2E-v4.3', os.path.join(e2e_dir, 'results_e2e_full250_v43.jsonl'), 'pred_iou', 'pred_bbox'),
        ('E2E-v5.2', os.path.join(e2e_dir, 'results_e2e_full250_v52.jsonl'), 'pred_iou', 'pred_bbox'),
        ('E2E-v6.0', os.path.join(e2e_dir, 'results_e2e_full250_v60.jsonl'), 'pred_iou', 'pred_bbox'),
        ('E2E-v6.1', os.path.join(e2e_dir, 'results_e2e_full250_v61.jsonl'), 'pred_iou', 'pred_bbox'),
        ('E2E-v6.2', os.path.join(e2e_dir, 'results_e2e_full250_v62.jsonl'), 'pred_iou', 'pred_bbox'),
        ('E2E-v6.3', os.path.join(e2e_dir, 'results_e2e_full250_v63.jsonl'), 'pred_iou', 'pred_bbox'),
        ('E2E-v6.4', os.path.join(e2e_dir, 'results_e2e_full250_v64.jsonl'), 'pred_iou', 'pred_bbox'),
    ]

    lines = []
    def emit(s=''):
        lines.append(s)
        print(s)

    emit(f"=== Offline Full-Precision CPU Replay Audit (n={n}, scenes={n_scenes}) ===")
    emit(f"Manifest: {args.anno}\n")

    audited = {}
    if all('paper_iou' in a for a in anno_list):
        off_ious = [float(a['paper_iou']) for a in anno_list]
        audited['TAB-Official'] = {
            'path': 'anno:paper_iou',
            'n_planned': n,
            'n_rows': n,
            'dup_ids': [],
            'missing_ids': [],
            'extra_ids': [],
            'scene_mismatch': [],
            'invalid_boxes': [],
            'flips_50': [],
            'flips_25': [],
            'ious': off_ious,
            'logged_ious': off_ious,
            'by_idx': {int(a['idx']): a for a in anno_list},
            'mean_s': None,
        }
        oh5 = sum(x >= 0.5 for x in off_ious)
        oh25 = sum(x >= 0.25 for x in off_ious)
        omiou = float(np.mean(off_ious))
        ou_ious = [off_ious[i] for i, a in enumerate(anno_list) if a.get('type') == 'unique']
        om_ious = [off_ious[i] for i, a in enumerate(anno_list) if a.get('type') == 'multiple']
        ouh5 = sum(x >= 0.5 for x in ou_ious)
        omh5 = sum(x >= 0.5 for x in om_ious)
        emit(f"[TAB-Official] rows={n}/{n} (paper_iou from released scanref_results.json)")
        emit(
            f"               @0.5={oh5}/{n} ({oh5/n*100:.2f}%) | @0.25={oh25}/{n} ({oh25/n*100:.2f}%) | "
            f"mIoU={omiou:.4f} | unique={ouh5}/{len(ou_ious)} ({ouh5/len(ou_ious)*100:.2f}%) | "
            f"multiple={omh5}/{len(om_ious)} ({omh5/len(om_ious)*100:.2f}%)"
        )

    for name, path, lkey, bkey in runs_spec:
        if not os.path.exists(path):
            emit(f"[MISSING FILE] {name}: {path}")
            continue
        res = load_and_audit_run(anno_list, path, logged_key=lkey, box_key=bkey)
        audited[name] = res
        ious = res['ious']
        h5 = sum(x >= 0.5 for x in ious)
        h25 = sum(x >= 0.25 for x in ious)
        miou = float(np.mean(ious))
        u_ious = [ious[i] for i, a in enumerate(anno_list) if a.get('type') == 'unique']
        m_ious = [ious[i] for i, a in enumerate(anno_list) if a.get('type') == 'multiple']
        uh5 = sum(x >= 0.5 for x in u_ious)
        mh5 = sum(x >= 0.5 for x in m_ious)
        t_str = f"{res['mean_s']:.1f}s/q" if res['mean_s'] is not None else "N/A"
        emit(
            f"[{name:8s}] rows={res['n_rows']}/{n} dup={len(res['dup_ids'])} miss={len(res['missing_ids'])} "
            f"extra={len(res['extra_ids'])} scene_err={len(res['scene_mismatch'])} inv_box={len(res['invalid_boxes'])} "
            f"flip50={len(res['flips_50'])} flip25={len(res['flips_25'])}"
        )
        emit(
            f"           @0.5={h5}/{n} ({h5/n*100:.2f}%) | @0.25={h25}/{n} ({h25/n*100:.2f}%) | "
            f"mIoU={miou:.4f} | unique={uh5}/{len(u_ious)} ({uh5/len(u_ious)*100:.1f}%) | "
            f"multiple={mh5}/{len(m_ious)} ({mh5/len(m_ious)*100:.1f}%) | speed={t_str}"
        )
        if res['flips_50']:
            emit(f"           [BOUNDARY FLIPS @0.5] {res['flips_50']}")

    emit("\n=== Paired Comparisons (Exact float64 @0.5 + Scene-Clustered Bootstrap 95% CI, B=10000) ===")
    pairs = [
        ('E2E-v6.4', 'TAB-Official'),
        ('E2E-v6.4', 'TAB-Base'),
        ('E2E-v6.4', 'E2E-v6.3'),
        ('E2E-v6.4', 'E2E-v6.1'),
        ('E2E-v6.4', 'E2E-v5.2'),
        ('E2E-v6.3', 'TAB-Official'),
        ('E2E-v6.3', 'TAB-Base'),
        ('E2E-v6.3', 'E2E-v6.1'),
        ('E2E-v6.3', 'E2E-v6.2'),
        ('E2E-v6.3', 'E2E-v5.2'),
        ('E2E-v6.2', 'TAB-Official'),
        ('E2E-v6.2', 'TAB-Base'),
        ('E2E-v6.2', 'E2E-v6.1'),
        ('E2E-v6.2', 'E2E-v5.2'),
        ('E2E-v6.1', 'TAB-Official'),
        ('E2E-v6.1', 'TAB-Base'),
        ('E2E-v6.1', 'E2E-v5.2'),
        ('E2E-v6.1', 'E2E-v6.0'),
        ('E2E-v6.0', 'TAB-Official'),
        ('E2E-v5.2', 'TAB-Official'),
        ('TAB-Base', 'TAB-Official'),
        ('E2E-v6.0', 'E2E-v5.2'),
        ('E2E-v6.0', 'E2E-v2.1'),
        ('E2E-v6.0', 'E2E-v4.3'),
        ('E2E-v6.0', 'TAB-Base'),
        ('E2E-v5.2', 'E2E-v2.1'),
        ('E2E-v5.2', 'E2E-v4.3'),
        ('E2E-v5.2', 'TAB-Base'),
        ('E2E-v4.3', 'E2E-v2.1'),
        ('E2E-v4.3', 'TAB-Base'),
    ]
    for a_name, b_name in pairs:
        if a_name not in audited or b_name not in audited:
            continue
        ia, ib = audited[a_name]['ious'], audited[b_name]['ious']
        w = sum(x >= 0.5 and y < 0.5 for x, y in zip(ia, ib))
        l = sum(x < 0.5 and y >= 0.5 for x, y in zip(ia, ib))
        both1 = sum(x >= 0.5 and y >= 0.5 for x, y in zip(ia, ib))
        both0 = sum(x < 0.5 and y < 0.5 for x, y in zip(ia, ib))
        p_mc = mcnemar_exact(w, l)
        ci = scene_clustered_bootstrap_ci(anno_list, ia, ib)
        da = (sum(x >= 0.5 for x in ia) - sum(y >= 0.5 for y in ib)) / n * 100.0
        dm = float(np.mean(ia) - np.mean(ib))
        emit(
            f"{a_name} vs {b_name}: diff={da:+.2f}pp (+{w}/-{l}, 11={both1}, 00={both0}), "
            f"McNemar exact p={p_mc:.4f} | scene-boot Acc@0.5 CI=[{ci['acc_ci95'][0]:+.2f}, {ci['acc_ci95'][1]:+.2f}]pp | "
            f"mIoU diff={dm:+.4f} CI=[{ci['miou_ci95'][0]:+.4f}, {ci['miou_ci95'][1]:+.4f}]"
        )

    if 'E2E-v5.2' in audited:
        emit("\n=== E2E-v5.2 Stage Error Breakdown (Split by unique n=92 / multiple n=158) ===")
        by_idx = audited['E2E-v5.2']['by_idx']
        ex_ious = audited['E2E-v5.2']['ious']
        for sp in ('unique', 'multiple'):
            sub_pos = [i for i, a in enumerate(anno_list) if a.get('type') == sp]
            bkt = {'hit': 0, 'be_or_ref_miss': 0, 'truncated': 0, 'raw_mid': 0, 'raw_low': 0, 'zero_cluster': 0}
            for i in sub_pos:
                rid = int(anno_list[i]['idx'])
                rec = by_idx[rid]
                pi = ex_ious[i]
                oi = float(rec.get('oracle_iou') or 0.0)
                ro = float(rec.get('raw_oracle_iou') or 0.0)
                nc = int(rec.get('n_clusters') or 0)
                if pi >= 0.5:
                    bkt['hit'] += 1
                elif oi >= 0.5:
                    bkt['be_or_ref_miss'] += 1
                elif ro >= 0.5:
                    bkt['truncated'] += 1
                elif nc == 0:
                    bkt['zero_cluster'] += 1
                elif ro >= 0.25:
                    bkt['raw_mid'] += 1
                else:
                    bkt['raw_low'] += 1
            emit(f"  [{sp:8s} n={len(sub_pos):3d}] {bkt}")

        if 'TAB-Base' in audited:
            tab_ious = audited['TAB-Base']['ious']
            emit("\n=== UNIQUE misses in E2E-v5.2 where TAB-Base >= 0.50 ===")
            for i, a in enumerate(anno_list):
                if a.get('type') == 'unique' and ex_ious[i] < 0.5 and tab_ious[i] >= 0.5:
                    rec = by_idx[int(a['idx'])]
                    emit(
                        f"  idx={a['idx']:3d} cls={str(rec.get('target_cls','')):14s} gt={a.get('object_name',''):14s} "
                        f"nc={rec.get('n_clusters',0):2d}/{rec.get('n_raw_clusters',0):2d} "
                        f"raw={rec.get('raw_oracle_iou',0):.3f} or={rec.get('oracle_iou',0):.3f} "
                        f"v52={ex_ious[i]:.3f} tab={tab_ious[i]:.3f} | {a['description'][:70]}"
                    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"\nSaved audit report -> {args.out}")


if __name__ == '__main__':
    main()
