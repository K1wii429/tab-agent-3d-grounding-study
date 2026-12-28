# -*- coding: utf-8 -*-
"""Stage E-2 Pure-CPU Offline Ablation Evaluator on sparf_pool_v2 (0 GPU cost).

Hardened per CODEX_REVIEW_sparf_stage_e2_backend.md (A4):
  - Full VLM env controls (--thinking, --thinking_budget, --max_tokens, --img_max_side, --usage_log)
    hashed directly into run_id (B1 parity).
  - Incremental line-by-line flush + safe --resume (run_id verification, corrupt trailing-line trim,
    duplicate/unexpected idx rejection) + per-query exception isolation.
  - Mandatory delta table vs TAB-Official / TAB-Base / E2E-v6.3 / SPARF-3D v2 (M4).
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

import numpy as np

CLOUD_DIR = Path(__file__).resolve().parent
TAB_DIR = CLOUD_DIR.parent / 'TAB-Agent'
for _p in (str(TAB_DIR), str(CLOUD_DIR), str(CLOUD_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from our_method.sparf_backend_v3 import (  # noqa: E402
    _get_dual_bboxes,
    adjudicate_sparf_v3_from_state,
    box_iou_3d,
    select_finalists_adaptive_mmr,
)
from our_method.sparf_pool_v2 import load_sparf_pool_v2_query  # noqa: E402


REF_BASELINES = {
    'TAB-Official (released)': {'acc50': 45.20, 'acc25': 71.20, 'miou': 0.4213, 'unique': 56.52, 'multiple': 38.61},
    'TAB-Base (repro)':        {'acc50': 41.20, 'acc25': 65.20, 'miou': 0.3977, 'unique': 57.61, 'multiple': 31.65},
    'E2E-v6.3 (frozen)':       {'acc50': 42.40, 'acc25': 58.00, 'miou': 0.3547, 'unique': 51.09, 'multiple': 37.34},
    'SPARF-3D v2 (M4)':        {'acc50': 38.00, 'acc25': 53.20, 'miou': 0.3415, 'unique': 55.43, 'multiple': 27.85},
}


def compute_stage_e_run_id(cfg: Dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()[:16]


def configure_stage_e_env(args: argparse.Namespace) -> Dict[str, Any]:
    """Configure VLM environment variables deterministically and return signature dict."""
    eff_max_tokens = int(args.max_tokens)
    if int(args.thinking) == 1 and eff_max_tokens < 2048 and int(args.thinking_budget) <= 0:
        eff_max_tokens = 4096
    os.environ['TAB_THINKING'] = str(int(args.thinking))
    os.environ['TAB_API_MAX_TOKENS'] = str(eff_max_tokens)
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
        'max_tokens': eff_max_tokens,
        'img_max_side': int(args.img_max_side),
        'temperature': float(args.temperature),
    }


def load_resumable_rows(out_p: Path, run_id: str, planned_ids: List[int]) -> Tuple[List[Dict[str, Any]], set]:
    """Validate manifest run_id, trim truncated trailing JSONL line, and reject duplicates/unexpected idx."""
    mf_p = Path(str(out_p) + '.manifest.json')
    if mf_p.exists():
        mf = json.loads(mf_p.read_text(encoding='utf-8'))
        if mf.get('run_id') != run_id:
            raise ValueError(f"[stage_e] Resume run_id mismatch: existing={mf.get('run_id')} != expected={run_id}")
    if not out_p.exists():
        return [], set()

    raw_lines = out_p.read_text(encoding='utf-8').splitlines()
    valid_lines: List[str] = []
    rows: List[Dict[str, Any]] = []
    seen = set()
    planned_set = set(planned_ids)

    for li, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            if li == len(raw_lines) - 1:
                # Trim interrupted partial last line cleanly
                continue
            raise ValueError(f'[stage_e] Corrupt non-trailing JSONL line {li + 1} in {out_p}')
        r_idx = int(rec['idx'])
        if r_idx in seen:
            raise ValueError(f'[stage_e] Duplicate idx={r_idx} detected in {out_p}')
        if r_idx not in planned_set:
            raise ValueError(f'[stage_e] Unexpected idx={r_idx} outside planned_ids in {out_p}')
        if rec.get('run_id') and rec.get('run_id') != run_id:
            raise ValueError(f"[stage_e] Row idx={r_idx} run_id={rec.get('run_id')} != {run_id}")
        seen.add(r_idx)
        rows.append(rec)
        valid_lines.append(line)

    if len(valid_lines) != len([l for l in raw_lines if l.strip()]):
        out_p.write_bytes(('\n'.join(valid_lines) + ('\n' if valid_lines else '')).encode('utf-8'))
    return rows, seen


def summarize_stage_e_results(rows: List[Dict[str, Any]], label: str = 'SPARF-E2') -> Dict[str, Any]:
    """Compute independent float64 metrics + flip classes + mandatory deltas."""
    n = len(rows)
    if n == 0:
        return {'n': 0}
    ious = [float(r.get('pred_iou', 0.0)) for r in rows]
    acc50 = 100.0 * sum(1 for x in ious if x >= 0.50) / n
    acc25 = 100.0 * sum(1 for x in ious if x >= 0.25) / n
    miou = float(np.mean(ious))
    u_rows = [r for r in rows if r.get('type') == 'unique']
    m_rows = [r for r in rows if r.get('type') == 'multiple']
    uniq = 100.0 * sum(1 for r in u_rows if float(r.get('pred_iou', 0.0)) >= 0.50) / max(len(u_rows), 1)
    mult = 100.0 * sum(1 for r in m_rows if float(r.get('pred_iou', 0.0)) >= 0.50) / max(len(m_rows), 1)

    p2_const = sum(1 for r in rows if r.get('p2_flip_class') == 'constructive')
    p2_destr = sum(1 for r in rows if r.get('p2_flip_class') == 'destructive')
    ext_const = sum(1 for r in rows if r.get('extent_flip_class') == 'constructive')
    ext_destr = sum(1 for r in rows if r.get('extent_flip_class') == 'destructive')
    n_err = sum(1 for r in rows if r.get('status') == 'error')

    summary = {
        'label': label,
        'n': n,
        'errors': n_err,
        'acc50': round(acc50, 2),
        'acc25': round(acc25, 2),
        'miou': round(miou, 4),
        'unique': round(uniq, 2),
        'multiple': round(mult, 2),
        'p2_flips_constructive': p2_const,
        'p2_flips_destructive': p2_destr,
        'extent_flips_constructive': ext_const,
        'extent_flips_destructive': ext_destr,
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


def run_stage_e_eval(args: argparse.Namespace, client: Any = None) -> Dict[str, Any]:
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

    e2a = bool(args.e2a or args.all_e2)
    e2b = bool(args.e2b or args.all_e2)
    e2c = bool(args.e2c or args.all_e2)
    e2d = bool(args.e2d or args.all_e2)

    env_cfg = configure_stage_e_env(args) if not args.dry_run_geometry else {'dry_run_geometry': True}
    cfg = {
        'schema': 'stage_e2_v3.1',
        'pool_dir': str(pool_dir.name),
        'model': str(args.model),
        'e2a': e2a, 'e2b': e2b, 'e2c': e2c, 'e2d': e2d,
        'top_m_base': int(args.top_m_base),
        'top_m_dense': int(args.top_m_dense),
        'dense_n_thresh': int(args.dense_n_thresh),
        'mmr_lambda': float(args.mmr_lambda),
        'nms_iou': float(args.nms_iou),
        'dry_run_geometry': bool(args.dry_run_geometry),
        'env': env_cfg,
        'q_ids': q_ids,
    }
    run_id = compute_stage_e_run_id(cfg)

    out_p = Path(args.out) if args.out else None
    out_rows: List[Dict[str, Any]] = []
    done_ids: set = set()
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if args.resume:
            out_rows, done_ids = load_resumable_rows(out_p, run_id, q_ids)
        elif out_p.exists():
            out_p.unlink()
        mf_p = Path(str(out_p) + '.manifest.json')
        mf_p.write_bytes(
            (json.dumps({'run_id': run_id, 'cfg': cfg, 'planned_ids': q_ids}, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
        )

    if not args.dry_run_geometry and client is None:
        from agent.client import Client
        client = Client(model_id=args.model)

    img_dir = Path(args.img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    def _append_row(row: Dict[str, Any]) -> None:
        out_rows.append(row)
        if out_p is not None:
            with open(out_p, 'ab') as fout:
                fout.write((json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8'))
                fout.flush()

    for q_idx in q_ids:
        if q_idx in done_ids:
            continue
        st = load_sparf_pool_v2_query(str(pool_dir), q_idx, verify_sha256=not args.skip_sha256)
        item = anno_by_idx[q_idx]
        gt = item.get('gt_bbox')
        q_type = str(item.get('type', 'unknown'))
        loci = st['loci']
        fg = st['fg_saved'] or {}
        ref_frame = st['ref_frame_saved'] or {}
        target_cls = str((st.get('sanitized_parse') or {}).get('target_cls', ''))
        locus_by_id = {int(c.get('cand_id', c.get('id', c.get('orig_id', k + 1)))): c for k, c in enumerate(loci)}

        if args.dry_run_geometry:
            fins, mmr_meta = (
                select_finalists_adaptive_mmr(
                    fg, top_m_base=args.top_m_base, top_m_dense=args.top_m_dense,
                    dense_n_thresh=args.dense_n_thresh, mmr_lambda=args.mmr_lambda, nms_iou=args.nms_iou,
                )
                if e2a
                else (
                    [{'orig_id': int(cid)} for cid in (fg.get('finalist_ids') or [])],
                    {'top_m_used': len(fg.get('finalist_ids') or []), 'mmr_added_ids': []},
                )
            )
            fin_ids = [int(f['orig_id']) for f in fins]
            all_ora = max((box_iou_3d(c.get('bbox'), gt) for c in loci), default=0.0) if gt else 0.0
            fin_ora = max((box_iou_3d(locus_by_id[i].get('bbox'), gt) for i in fin_ids if i in locus_by_id), default=0.0) if gt else 0.0

            def _best_ext_iou(loc):
                a_bb, c_bb, _ = _get_dual_bboxes(loc)
                return max(box_iou_3d(loc.get('bbox'), gt), box_iou_3d(a_bb, gt), box_iou_3d(c_bb, gt))

            mext_ora = max((_best_ext_iou(c) for c in loci), default=0.0) if gt else 0.0
            _append_row({
                'idx': q_idx,
                'scene_id': st['scene_id'],
                'type': q_type,
                'n_clusters': len(loci),
                'finalists': fin_ids,
                'oracle_iou': round(all_ora, 4),
                'finalist_oracle_iou': round(fin_ora, 4),
                'multi_extent_oracle_iou': round(mext_ora, 4),
                'mmr_meta': mmr_meta,
                'run_id': run_id,
            })
            continue

        t_q = time.perf_counter()
        try:
            res = adjudicate_sparf_v3_from_state(
                idx=q_idx,
                desc=st['description'],
                target_cls=target_cls,
                pts_scene=st['pts_scene'],
                cols_scene=st['cols_scene'],
                loci=loci,
                fg=fg,
                cues=st['cues'],
                ref_frame=ref_frame,
                anchors_meta=st['anchors_meta'],
                anchors_pts=st['anchors_pts'],
                active_triples=st['active_triples'],
                info=st['info'],
                axis=st['axis'],
                out_img_dir=str(img_dir),
                client=client,
                enable_e2a=e2a,
                enable_e2b=e2b,
                enable_e2c=e2c,
                enable_e2d=e2d,
                top_m_base=args.top_m_base,
                top_m_dense=args.top_m_dense,
                dense_n_thresh=args.dense_n_thresh,
                mmr_lambda=args.mmr_lambda,
                nms_iou=args.nms_iou,
                tag=f'e2_{run_id[:6]}',
            )
        except Exception as exc:
            _append_row({
                'idx': q_idx,
                'scene_id': st['scene_id'],
                'type': q_type,
                'target_cls': target_cls,
                'status': 'error',
                'error': str(exc)[:240],
                'pred_iou': 0.0,
                'run_id': run_id,
            })
            print(f"[stage_e] {len(out_rows)}/{len(q_ids)} idx={q_idx:3d} ERROR: {str(exc)[:120]}", flush=True)
            continue

        pred_iou = box_iou_3d(res.get('pred_bbox'), gt) if gt else 0.0
        p1_id = res.get('pass1_pick')
        p2_id = res.get('pass2_pick')
        p1_iou = box_iou_3d(locus_by_id[p1_id]['bbox'], gt) if (gt and p1_id in locus_by_id) else 0.0
        p2_iou = box_iou_3d(locus_by_id[p2_id]['bbox'], gt) if (gt and p2_id in locus_by_id) else p1_iou
        if p2_id is None or p2_id == p1_id:
            p2_flip = 'no_flip'
        elif p1_iou < 0.50 <= p2_iou:
            p2_flip = 'constructive'
        elif p1_iou >= 0.50 > p2_iou:
            p2_flip = 'destructive'
        else:
            p2_flip = 'neutral'

        ext_rec = res.get('extent_record') or {}
        if ext_rec.get('triggered') and res.get('pick') in locus_by_id:
            wl = locus_by_id[int(res['pick'])]
            a_bb, c_bb, _ = _get_dual_bboxes(wl)
            a_iou = box_iou_3d(a_bb, gt) if gt else 0.0
            c_iou = box_iou_3d(c_bb, gt) if gt else 0.0
            if ext_rec.get('chosen') == 'complete':
                ext_flip = 'constructive' if (a_iou < 0.50 <= c_iou) else ('destructive' if (a_iou >= 0.50 > c_iou) else 'neutral')
            else:
                ext_flip = 'kept_atomic'
        else:
            ext_flip = 'not_triggered'

        _append_row({
            'idx': q_idx,
            'scene_id': st['scene_id'],
            'type': q_type,
            'target_cls': target_cls,
            'pred_iou': round(pred_iou, 4),
            'p1_pick_iou': round(p1_iou, 4),
            'p2_pick_iou': round(p2_iou, 4),
            'p2_flip_class': p2_flip,
            'extent_flip_class': ext_flip,
            'elapsed_s': round(time.perf_counter() - t_q, 2),
            'run_id': run_id,
            **res,
        })
        if not args.quiet:
            print(
                f"[stage_e] {len(out_rows):3d}/{len(q_ids)} idx={q_idx:3d} [{q_type[:4]}] "
                f"M={len(res.get('finalists') or [])} p1={p1_id} p2={p2_id}({p2_flip[:4]}) "
                f"ext={res.get('extent_selected','atom')[:4]}({ext_flip[:4]}) "
                f"IoU={pred_iou:.3f} {time.perf_counter() - t_q:.1f}s",
                flush=True,
            )

    elapsed = round(time.perf_counter() - t_start, 2)
    if out_p is not None:
        mf_p = Path(str(out_p) + '.manifest.json')
        mf_p.write_bytes(
            (json.dumps({'run_id': run_id, 'cfg': cfg, 'planned_ids': q_ids, 'n_rows': len(out_rows), 'elapsed_s': elapsed}, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
        )

    if args.dry_run_geometry:
        n_ora50 = sum(1 for r in out_rows if r['oracle_iou'] >= 0.50)
        n_fin50 = sum(1 for r in out_rows if r['finalist_oracle_iou'] >= 0.50)
        n_mext50 = sum(1 for r in out_rows if r['multi_extent_oracle_iou'] >= 0.50)
        return {
            'mode': 'dry_run_geometry',
            'run_id': run_id,
            'n': len(out_rows),
            'ora50': n_ora50,
            'finalist_ora50': n_fin50,
            'finalist_rec50': round(100.0 * n_fin50 / max(n_ora50, 1), 2),
            'mext50': n_mext50,
            'elapsed_s': elapsed,
        }
    return summarize_stage_e_results(out_rows, label=f'SPARF-E2({run_id[:6]})')


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Stage E-2 Pure-CPU Offline Ablation Evaluator on sparf_pool_v2')
    p.add_argument('--pool_dir', required=True)
    p.add_argument('--anno', required=True)
    p.add_argument('--out', default='')
    p.add_argument('--img_dir', default='tmp_stage_e_imgs')
    p.add_argument('--only_idx', default='')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--e2a', action='store_true')
    p.add_argument('--e2b', action='store_true')
    p.add_argument('--e2c', action='store_true')
    p.add_argument('--e2d', action='store_true')
    p.add_argument('--all_e2', action='store_true')
    p.add_argument('--model', default='api:qwen3.5-35b-a3b')
    p.add_argument('--top_m_base', type=int, default=5)
    p.add_argument('--top_m_dense', type=int, default=8)
    p.add_argument('--dense_n_thresh', type=int, default=8)
    p.add_argument('--mmr_lambda', type=float, default=0.10)
    p.add_argument('--nms_iou', type=float, default=0.45)
    p.add_argument('--thinking', type=int, default=1)
    p.add_argument('--thinking_budget', type=int, default=1024)
    p.add_argument('--max_tokens', type=int, default=1536)
    p.add_argument('--img_max_side', type=int, default=1280)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--usage_log', default='')
    p.add_argument('--dry_run_geometry', action='store_true')
    p.add_argument('--skip_sha256', action='store_true')
    p.add_argument('--quiet', action='store_true')
    return p


if __name__ == '__main__':
    res = run_stage_e_eval(build_arg_parser().parse_args())
    print(json.dumps(res, indent=2, ensure_ascii=False))
