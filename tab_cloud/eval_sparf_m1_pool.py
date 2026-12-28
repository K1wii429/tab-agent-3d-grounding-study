# -*- coding: utf-8 -*-
"""SPARF-3D Milestone 1: Zero-GPU Matched-Pool Evaluator & Offline Audit Bridge.

Operates on a strictly frozen 3D candidate pool (default: tab_cloud/e2e_results/frozen_pool_dev250)
with physical GT isolation during inference:
  - --dry_run_offline: Pure CPU (0 API calls, lazy-imports NO torch/transformers).
      Runs Pillar III-A 3D Spatial Factor Graph across all planned queries, optionally
      renders canonical BEV + 3D finalist strip + cropped gallery for spot inspection,
      and reports latency + frame distribution.
  - --run_vlm: Calls Client(args.model) ONCE per non-empty query (0 Pass-1 calls;
      includes N=1 mandatory verification while retaining pred_bbox on N=1 in M1).
      Directly assigns TAB_* env vars from CLI args, guards --thinking 1 max_tokens >= 4096,
      writes manifest-checked resumable JSONL compatible with offline_eval_audit.py.
  - --audit_only: Independent offline float64 audit reusing offline_eval_audit.py math
      (iou_3d_exact, mcnemar_exact, scene_clustered_bootstrap_ci) with ZERO false flip50
      alarms on GT-isolated JSONLs, printing mandatory comparison against TAB-Official
      (45.20% / 71.20% / 0.4213 / 56.52% / 38.61%) and TAB-Base (41.20% / 65.20% / 0.3977).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CLOUD_DIR = os.path.dirname(os.path.abspath(__file__))
TAB_DIR = os.environ.get('TAB_DIR', os.path.abspath(os.path.join(CLOUD_DIR, '..', 'TAB-Agent')))
if TAB_DIR not in sys.path:
    sys.path.insert(0, TAB_DIR)
REPO_ROOT = os.path.abspath(os.path.join(CLOUD_DIR, '..'))
for _p in (CLOUD_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from our_method.sparf_factor_graph import (  # noqa: E402
    build_reference_frame,
    extract_spatial_cues,
    format_canonical_metric_table,
    score_candidates_factor_graph,
)
from our_method.sparf_canonical_view import (  # noqa: E402
    build_canonical_prompt,
    crop_finalist_gallery,
    parse_canonical_response,
    render_canonical_bev,
    render_finalist_strip,
)

PROMPT_VERSION = 'sparf_m1_canon_v1'


def configure_vlm_env(
    thinking: int,
    max_tokens: int,
    img_max_side: int,
    temperature: float,
    usage_log: str,
) -> Dict[str, Any]:
    """Directly assign TAB_* env vars from CLI args with --thinking 1 truncation guard."""
    eff_max_tokens = int(max_tokens)
    if int(thinking) == 1 and eff_max_tokens < 4096:
        print(
            f'[sparf_m1] WARN: --thinking 1 with --max_tokens={eff_max_tokens} risks <think> truncation; '
            f'auto-raising TAB_API_MAX_TOKENS to 4096.',
            flush=True,
        )
        eff_max_tokens = 4096

    os.environ['TAB_THINKING'] = str(int(thinking))
    os.environ['TAB_API_MAX_TOKENS'] = str(eff_max_tokens)
    os.environ['TAB_IMG_MAX_SIDE'] = str(int(img_max_side))
    os.environ['TAB_GEN_TEMPERATURE'] = str(float(temperature))
    if usage_log:
        os.makedirs(os.path.dirname(os.path.abspath(usage_log)), exist_ok=True)
        os.environ['TAB_USAGE_LOG'] = os.path.abspath(usage_log)

    return {
        'thinking': int(thinking),
        'max_tokens': eff_max_tokens,
        'img_max_side': int(img_max_side),
        'temperature': float(temperature),
    }


def load_pool_item(pool_dir: str, idx: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    jpath = os.path.join(pool_dir, f'pool_q{int(idx):03d}.json')
    if not os.path.exists(jpath):
        raise FileNotFoundError(f'Missing pool json: {jpath}')
    with open(jpath, encoding='utf-8') as fj:
        meta = json.load(fj)
    npath = os.path.join(pool_dir, meta.get('npz_file', f'pool_q{int(idx):03d}.npz'))
    if not os.path.exists(npath):
        raise FileNotFoundError(f'Missing pool npz: {npath}')
    with np.load(npath, allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    return meta, arrays


def _extract_pool_arrays(meta: Dict[str, Any], arrays: Dict[str, np.ndarray]):
    pts_scene = arrays.get('pts_scene', np.zeros((0, 3), dtype=np.float32))
    cols_scene = arrays.get('cols_scene', None)
    T_best = arrays.get('T_best', None)
    axis = arrays.get('axis', None)
    cmeta = meta.get('clusters_meta') or []
    ameta = meta.get('anchors_meta') or []
    cpts = [arrays.get(f'c_{k}_pts', np.zeros((0, 3), dtype=np.float32)) for k in range(len(cmeta))]
    apts = [arrays.get(f'a_{k}_pts', np.zeros((0, 3), dtype=np.float32)) for k in range(len(ameta))]
    return pts_scene, cols_scene, T_best, axis, cmeta, cpts, ameta, apts


def build_run_id(planned_sig: list, cfg: Dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps({'planned': planned_sig, 'cfg': cfg}, sort_keys=True).encode('utf-8')
    ).hexdigest()[:16]


def run_audit_report(anno_path: str, pred_jsonl_path: str, base_jsonl_path: str = '', v63_jsonl_path: str = '') -> Dict[str, Any]:
    """Independent float64 audit reusing offline_eval_audit.py math (zero false flip50 on GT-isolated runs)."""
    from offline_eval_audit import (
        iou_3d_exact,
        is_valid_bbox,
        mcnemar_exact,
        scene_clustered_bootstrap_ci,
    )

    with open(anno_path, encoding='utf-8') as fa:
        anno_list = json.load(fa)
    anno_list.sort(key=lambda a: int(a['idx']))
    n = len(anno_list)

    with open(pred_jsonl_path, encoding='utf-8') as fp:
        rows = [json.loads(l) for l in fp if l.strip()]
    by_idx = {}
    dup_ids = []
    for r in rows:
        rid = int(r['idx'])
        if rid in by_idx:
            dup_ids.append(rid)
        by_idx[rid] = r

    planned_ids = [int(a['idx']) for a in anno_list]
    missing_ids = [i for i in planned_ids if i not in by_idx]
    scene_mismatch = []
    invalid_boxes = []
    ious = []
    times = []
    fg_times = []
    verdict_counts = Counter()

    for a in anno_list:
        rid = int(a['idx'])
        rec = by_idx.get(rid)
        if rec is None:
            ious.append(0.0)
            continue
        if str(rec.get('scene_id')) != str(a['scene_id']):
            scene_mismatch.append((rid, rec.get('scene_id'), a['scene_id']))
        pb = rec.get('pred_bbox')
        if pb is not None and not is_valid_bbox(pb):
            invalid_boxes.append((rid, pb))
        ious.append(iou_3d_exact(a['gt_bbox'], pb))
        if rec.get('elapsed_s') is not None:
            times.append(float(rec['elapsed_s']))
        if rec.get('fg_elapsed_ms') is not None:
            fg_times.append(float(rec['fg_elapsed_ms']))
        verdict_counts[str(rec.get('attr_verdict', 'none'))] += 1

    hits50 = sum(1 for v in ious if v >= 0.50)
    hits25 = sum(1 for v in ious if v >= 0.25)
    miou = float(np.mean(ious))
    u_ious = [v for a, v in zip(anno_list, ious) if a.get('type') == 'unique']
    m_ious = [v for a, v in zip(anno_list, ious) if a.get('type') != 'unique']
    u50 = (sum(1 for v in u_ious if v >= 0.50) / max(1, len(u_ious))) * 100.0
    m50 = (sum(1 for v in m_ious if v >= 0.50) / max(1, len(m_ious))) * 100.0

    summary = {
        'n': n,
        'present': len(by_idx),
        'missing_ids': missing_ids,
        'dup_ids': dup_ids,
        'scene_mismatch': scene_mismatch,
        'invalid_boxes': invalid_boxes,
        'flips_50': [],  # GT-isolated inference logs no pred_iou -> zero false flip alarms
        'acc50': round(hits50 / max(1, n) * 100.0, 2),
        'hits50': hits50,
        'acc25': round(hits25 / max(1, n) * 100.0, 2),
        'hits25': hits25,
        'miou': round(miou, 4),
        'unique50': round(u50, 2),
        'multiple50': round(m50, 2),
        'mean_elapsed_s': round(float(np.mean(times)), 2) if times else None,
        'mean_fg_ms': round(float(np.mean(fg_times)), 2) if fg_times else None,
        'attr_verdicts': dict(verdict_counts),
        'comparisons': {},
    }

    print(f'=== SPARF-3D M1 Independent float64 Audit (n={n}, present={len(by_idx)}, missing={len(missing_ids)}, invalid_boxes={len(invalid_boxes)}) ===')
    print(
        f"  SPARF-M1 : Acc@0.5={summary['acc50']:.2f}% ({hits50}/{n}) | Acc@0.25={summary['acc25']:.2f}% ({hits25}/{n}) | "
        f"mIoU={summary['miou']:.4f} | unique={summary['unique50']:.2f}% | multiple={summary['multiple50']:.2f}% | "
        f"mean_s={summary['mean_elapsed_s']}s (fg={summary['mean_fg_ms']}ms)"
    )

    def _compare(name: str, ref_ious: Sequence[float]):
        r50 = sum(1 for v in ref_ious if v >= 0.50) / max(1, n) * 100.0
        r25 = sum(1 for v in ref_ious if v >= 0.25) / max(1, n) * 100.0
        rm = float(np.mean(ref_ious))
        ru = sum(1 for a, v in zip(anno_list, ref_ious) if a.get('type') == 'unique' and v >= 0.50) / max(1, len(u_ious)) * 100.0
        rmul = sum(1 for a, v in zip(anno_list, ref_ious) if a.get('type') != 'unique' and v >= 0.50) / max(1, len(m_ious)) * 100.0
        b_w = sum(1 for x, y in zip(ious, ref_ious) if x >= 0.50 and y < 0.50)
        c_w = sum(1 for x, y in zip(ious, ref_ious) if x < 0.50 and y >= 0.50)
        p_val = mcnemar_exact(b_w, c_w)
        boot = scene_clustered_bootstrap_ci(anno_list, ious, ref_ious)
        summary['comparisons'][name] = {
            'diff_acc50_pp': round(summary['acc50'] - r50, 2),
            'diff_acc25_pp': round(summary['acc25'] - r25, 2),
            'diff_miou': round(miou - rm, 4),
            'diff_unique50_pp': round(u50 - ru, 2),
            'diff_multiple50_pp': round(m50 - rmul, 2),
            'wins_losses': [b_w, c_w],
            'mcnemar_p': round(p_val, 4),
            'acc50_ci95_pp': [round(boot['acc_ci95'][0], 2), round(boot['acc_ci95'][1], 2)],
        }
        print(
            f"  vs {name:12s}: dAcc@0.5={summary['acc50']-r50:+.2f}pp (+{b_w}/-{c_w}, p={p_val:.4f}, CI95=[{boot['acc_ci95'][0]:+.2f},{boot['acc_ci95'][1]:+.2f}]) | "
            f"dAcc@0.25={summary['acc25']-r25:+.2f}pp | dmIoU={miou-rm:+.4f} | dUniq={u50-ru:+.2f}pp | dMult={m50-rmul:+.2f}pp"
        )

    if all('paper_iou' in a for a in anno_list):
        _compare('TAB-Official', [float(a['paper_iou']) for a in anno_list])
    for name, path, bkey in [
        ('TAB-Base', base_jsonl_path, 'pred_bbox'),
        ('E2E-v6.3', v63_jsonl_path, 'pred_bbox'),
    ]:
        if path and os.path.exists(path):
            rmap = {int(json.loads(l)['idx']): json.loads(l) for l in open(path, encoding='utf-8') if l.strip()}
            ref_ious = [iou_3d_exact(a['gt_bbox'], rmap[int(a['idx'])].get(bkey)) if int(a['idx']) in rmap else 0.0 for a in anno_list]
            _compare(name, ref_ious)

    return summary


def main():
    ap = argparse.ArgumentParser(description='SPARF-3D M1 zero-GPU matched-pool evaluator.')
    ap.add_argument('--pool_dir', default=os.path.join(CLOUD_DIR, 'e2e_results', 'frozen_pool_dev250'))
    ap.add_argument('--anno', default=os.path.join(CLOUD_DIR, 'anno_250_with_gt.json'))
    ap.add_argument('--out_dir', default=os.path.join(CLOUD_DIR, 'e2e_results', 'sparf_m1_dev250'))
    ap.add_argument('--out', default='')
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    ap.add_argument('--only_idx', default='')
    ap.add_argument('--top_m', type=int, default=5)
    ap.add_argument('--thinking', type=int, default=0)
    ap.add_argument('--max_tokens', type=int, default=512)
    ap.add_argument('--img_max_side', type=int, default=1024)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--dry_run_offline', action='store_true')
    ap.add_argument('--render_samples', type=int, default=12)
    ap.add_argument('--run_vlm', action='store_true')
    ap.add_argument('--audit_only', action='store_true')
    ap.add_argument('--base_jsonl', default=os.path.join(CLOUD_DIR, 'results_full250', 'results.jsonl'))
    ap.add_argument('--v63_jsonl', default=os.path.join(CLOUD_DIR, 'e2e_results', 'results_e2e_full250_v63.jsonl'))
    args = ap.parse_args()

    out_path = args.out or os.path.join(args.out_dir, 'results_sparf_m1.jsonl')
    if args.audit_only:
        run_audit_report(args.anno, out_path, args.base_jsonl, args.v63_jsonl)
        return

    if not args.dry_run_offline and not args.run_vlm:
        ap.error('Specify one of --dry_run_offline, --run_vlm, or --audit_only.')

    # Physical GT isolation: ONLY load idx, scene_id, description into inference loop!
    anno_raw = json.load(open(args.anno, encoding='utf-8'))
    anno_safe = [
        {'idx': int(a['idx']), 'scene_id': str(a['scene_id']), 'description': str(a['description'])}
        for a in anno_raw
    ]
    all_idx_set = {a['idx'] for a in anno_safe}
    if len(all_idx_set) != len(anno_safe):
        raise ValueError('Duplicate idx in annotation file')
    if args.only_idx:
        keep = {int(x) for x in args.only_idx.replace(' ', '').split(',') if x.strip()}
        unknown = sorted(keep - all_idx_set)
        if unknown:
            raise ValueError(f'--only_idx contains unknown ids: {unknown[:10]}')
        anno_safe = [a for a in anno_safe if a['idx'] in keep]
    anno_safe.sort(key=lambda a: int(a['idx']))

    os.makedirs(args.out_dir, exist_ok=True)
    render_dir = os.path.join(args.out_dir, 'rendered_panels')
    os.makedirs(render_dir, exist_ok=True)

    if args.dry_run_offline:
        fg_ms_list = []
        frame_counts = Counter()
        rendered = 0
        empty_count = 0
        vis_zero_count = 0
        gal_cropped_count = 0
        dry_records = []
        for a in anno_safe:
            idx = a['idx']
            meta, arrays = load_pool_item(args.pool_dir, idx)
            pts_scene, cols_scene, T_best, axis, cmeta, cpts, ameta, apts = _extract_pool_arrays(meta, arrays)
            exp_anc = meta.get('explicit_anchors') or []
            t0 = time.perf_counter()
            cues = extract_spatial_cues(a['description'], meta.get('target_cls', ''), explicit_anchors=exp_anc)
            ref_frame = build_reference_frame(
                pts_scene, ameta, apts, cues,
                clusters_pts=cpts, explicit_anchors=exp_anc, T_best=T_best, axis=axis,
            )
            fg = score_candidates_factor_graph(
                cmeta, cpts, ameta, apts, pts_scene, cues, ref_frame,
                explicit_anchors=exp_anc, top_m=args.top_m,
            )
            fg_ms = (time.perf_counter() - t0) * 1000.0
            fg_ms_list.append(fg_ms)
            frame_counts[ref_frame['mode']] += 1
            if fg['n_candidates'] == 0:
                empty_count += 1
            dry_records.append({
                'idx': idx,
                'scene_id': a['scene_id'],
                'n_clusters': fg['n_candidates'],
                'finalist_ids': fg['finalist_ids'],
                'frame_mode': ref_frame['mode'],
                'margin_top1_top2': fg['margin_top1_top2'],
                'fg_elapsed_ms': round(fg_ms, 2),
            })

            if rendered < int(args.render_samples) and fg['n_candidates'] > 0:
                fids = fg['finalist_ids']
                fins = [fg['per_candidate'][cid] for cid in fids]
                fpts = [cpts[cid - 1] for cid in fids]
                bev_p = os.path.join(render_dir, f'q{idx:03d}_canon_bev.jpg')
                strip_p = os.path.join(render_dir, f'q{idx:03d}_finalist_strip.jpg')
                gal_crop_p = os.path.join(render_dir, f'q{idx:03d}_gal_crop.jpg')
                render_canonical_bev(
                    pts_scene, cols_scene, fins, ameta, ref_frame, bev_p,
                    active_anchor_indices=fg['active_anchor_orig_indices'],
                )
                _, vis_map = render_finalist_strip(pts_scene, cols_scene, fins, fpts, ameta, ref_frame, strip_p)
                if any(v <= 0 for v in vis_map.values()):
                    vis_zero_count += 1
                gal_rel = meta.get('gal_img')
                gal_abs = os.path.join(args.pool_dir, gal_rel) if gal_rel else None
                if crop_finalist_gallery(gal_abs, len(cmeta), fids, gal_crop_p) is not None:
                    gal_cropped_count += 1
                rendered += 1

        summary_path = os.path.join(args.out_dir, 'dry_run_summary.json')
        dry_summary = {
            'n_queries': len(anno_safe),
            'empty_pools': empty_count,
            'mean_fg_ms': round(float(np.mean(fg_ms_list)), 2) if fg_ms_list else 0.0,
            'p95_fg_ms': round(float(np.percentile(fg_ms_list, 95.0)), 2) if fg_ms_list else 0.0,
            'frame_mode_counts': dict(frame_counts),
            'rendered_samples': rendered,
            'vis_zero_panels': vis_zero_count,
            'gal_cropped_samples': gal_cropped_count,
        }
        with open(summary_path, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(dry_summary, f, ensure_ascii=False, indent=2)
        with open(os.path.join(args.out_dir, 'dry_run_records.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
            for r in dry_records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f'[sparf_m1] DRY_RUN DONE: {json.dumps(dry_summary, ensure_ascii=False)}', flush=True)
        return

    # --- VLM Run Mode (lazy-import Client AFTER configuring TAB_* env vars!) ---
    usage_log = os.path.join(args.out_dir, 'usage_sparf_m1.jsonl')
    vlm_cfg = configure_vlm_env(
        thinking=args.thinking,
        max_tokens=args.max_tokens,
        img_max_side=args.img_max_side,
        temperature=args.temperature,
        usage_log=usage_log,
    )
    planned_sig = [
        [a['idx'], hashlib.sha256(a['description'].encode('utf-8')).hexdigest()]
        for a in anno_safe
    ]
    cfg_sig = {
        'suite': 'sparf_m1_matched_pool',
        'prompt_version': PROMPT_VERSION,
        'model': args.model,
        'top_m': int(args.top_m),
        **vlm_cfg,
    }
    run_id = build_run_id(planned_sig, cfg_sig)
    mf_path = out_path + '.manifest.json'
    if os.path.exists(mf_path):
        mf = json.load(open(mf_path, encoding='utf-8'))
        if mf.get('run_id') != run_id:
            raise RuntimeError(f'Manifest run_id mismatch ({mf.get("run_id")} vs {run_id}) for {out_path}')
    elif os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        raise RuntimeError(f'Output exists without manifest: {out_path}')
    else:
        with open(mf_path, 'w', encoding='utf-8', newline='\n') as fmf:
            json.dump({'run_id': run_id, 'planned_ids': [a['idx'] for a in anno_safe], 'cfg': cfg_sig}, fmf, ensure_ascii=False, indent=2)

    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding='utf-8') as fin:
            for l_no, line in enumerate(fin, 1):
                if not line.strip():
                    continue
                rec_old = json.loads(line)
                if rec_old.get('run_id') != run_id:
                    raise RuntimeError(f'{out_path}:{l_no} run_id mismatch')
                done.add(int(rec_old['idx']))

    from agent.client import Client  # Lazy import so --dry_run_offline / unit tests avoid torch/transformers!
    client = Client(args.model)
    print(f'[sparf_m1] run_id={run_id} planned={len(anno_safe)} resume_done={len(done)} cfg={cfg_sig}', flush=True)

    fout = open(out_path, 'a', encoding='utf-8', newline='\n')
    try:
        for step_i, a in enumerate(anno_safe, 1):
            idx = a['idx']
            if idx in done:
                continue
            t_q0 = time.time()
            meta, arrays = load_pool_item(args.pool_dir, idx)
            pts_scene, cols_scene, T_best, axis, cmeta, cpts, ameta, apts = _extract_pool_arrays(meta, arrays)
            exp_anc = meta.get('explicit_anchors') or []

            t_fg0 = time.perf_counter()
            cues = extract_spatial_cues(a['description'], meta.get('target_cls', ''), explicit_anchors=exp_anc)
            ref_frame = build_reference_frame(
                pts_scene, ameta, apts, cues,
                clusters_pts=cpts, explicit_anchors=exp_anc, T_best=T_best, axis=axis,
            )
            fg = score_candidates_factor_graph(
                cmeta, cpts, ameta, apts, pts_scene, cues, ref_frame,
                explicit_anchors=exp_anc, top_m=args.top_m,
            )
            fg_ms = (time.perf_counter() - t_fg0) * 1000.0

            if fg['n_candidates'] == 0:
                rec = {
                    'idx': idx, 'scene_id': a['scene_id'], 'status': 'no_clusters',
                    'n_clusters': 0, 'finalist_ids': [], 'pick_orig_id': None, 'pred_bbox': None,
                    'frame_mode': ref_frame['mode'], 'attr_verdict': 'mismatch', 'rel_verdict': 'mismatch',
                    'margin_top1_top2': 0.0, 'fg_elapsed_ms': round(fg_ms, 2),
                    'elapsed_s': round(time.time() - t_q0, 2), 'run_id': run_id,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            fids = fg['finalist_ids']
            fins = [fg['per_candidate'][cid] for cid in fids]
            fpts = [cpts[cid - 1] for cid in fids]
            bev_p = os.path.join(render_dir, f'q{idx:03d}_canon_bev.jpg')
            strip_p = os.path.join(render_dir, f'q{idx:03d}_finalist_strip.jpg')
            gal_crop_p = os.path.join(render_dir, f'q{idx:03d}_gal_crop.jpg')

            render_canonical_bev(
                pts_scene, cols_scene, fins, ameta, ref_frame, bev_p,
                active_anchor_indices=fg['active_anchor_orig_indices'],
            )
            render_finalist_strip(pts_scene, cols_scene, fins, fpts, ameta, ref_frame, strip_p)
            gal_rel = meta.get('gal_img')
            gal_abs = os.path.join(args.pool_dir, gal_rel) if gal_rel else None
            gal_out = crop_finalist_gallery(gal_abs, len(cmeta), fids, gal_crop_p)

            table_txt = format_canonical_metric_table(fg, cues, ref_frame)
            prompt = build_canonical_prompt(
                a['description'], meta.get('target_cls', 'object'), table_txt, fids,
                has_cropped_gallery=(gal_out is not None),
                has_fp_overview=False,
            )

            content = [
                {'type': 'image', 'image': bev_p},
                {'type': 'image', 'image': strip_p},
            ]
            if gal_out is not None:
                content.append({'type': 'image', 'image': gal_out})
            content.append({'type': 'text', 'text': prompt})

            status = 'ok'
            parsed = {'pick': None, 'valid': False, 'attr_verdict': 'uncertain', 'rel_verdict': 'uncertain', 'reason': '', 'parse_mode': 'error'}
            err_msg = ''
            for attempt in range(2):
                try:
                    raw_out = client.response([{'role': 'user', 'content': content}])
                    parsed = parse_canonical_response(raw_out, fids)
                    if parsed['valid']:
                        break
                except Exception as exc:
                    err_msg = str(exc)[:200]
                    if attempt == 0:
                        time.sleep(2)

            if len(fids) == 1:
                # M1 rule: on N=1 always retain clusters_meta[0]['bbox'] while logging attr/rel verdicts for Pillar IV!
                chosen_id = fids[0]
            elif parsed['valid']:
                chosen_id = int(parsed['pick'])
            else:
                # Deterministic fallback to top-1 factor graph candidate when VLM returns unparseable text
                chosen_id = fids[0]
                status = 'fallback_fg_top1'

            pred_bbox = cmeta[chosen_id - 1]['bbox']
            rec = {
                'idx': idx,
                'scene_id': a['scene_id'],
                'status': status,
                'n_clusters': len(cmeta),
                'finalist_ids': fids,
                'pick_orig_id': chosen_id,
                'pred_bbox': pred_bbox,
                'frame_mode': ref_frame['mode'],
                'attr_verdict': parsed['attr_verdict'],
                'rel_verdict': parsed['rel_verdict'],
                'parse_mode': parsed['parse_mode'],
                'reason': parsed['reason'],
                'margin_top1_top2': fg['margin_top1_top2'],
                'fg_elapsed_ms': round(fg_ms, 2),
                'elapsed_s': round(time.time() - t_q0, 2),
                'run_id': run_id,
            }
            if err_msg:
                rec['error'] = err_msg
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(
                f"[sparf_m1] {step_i}/{len(anno_safe)} idx={idx:3d} st={status} mode={ref_frame['mode']:16s} "
                f"fins={fids} pick=#{chosen_id} attr={parsed['attr_verdict']} {rec['elapsed_s']:.1f}s (fg={fg_ms:.1f}ms)",
                flush=True,
            )
    finally:
        fout.close()


if __name__ == '__main__':
    main()
