# -*- coding: utf-8 -*-
"""Suite A-1：零 SAM 消耗、同候选池 2x2 后端因果消融评测脚本。

在完全冻结的前端 3D 候选池（--pool_dir）上，严格控制输入图像（Image 1 第一人称、Image 2 BEV、
Image 3 原色特写拼图）、提示模板、模型与解码参数完全一致，仅切换 2x2 析因双因素：
  - BEV 坐标系：World-Frame（world）vs Camera Heading-Up（hbev）
  - 3D 空间表：无表（notbl，仅中性 ID 列表）vs 显式 3D 空间关系表（tbl）

推理过程物理隔离 GT（绝不读取 gt_bbox / object_id / type）。
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
sys.path.insert(0, TAB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gt_b4_harness import (  # noqa: E402
    ask_b4_ablation,
    build_spatial_table,
    render_heading_bev,
)

ARM_SPECS = {
    'world_notbl': ('world', False),
    'hbev_notbl': ('heading', False),
    'world_tbl': ('world', True),
    'hbev_tbl': ('heading', True),
}


def load_pool_item(pool_dir, idx):
    """Load frozen GT-free pool metadata and point clouds for query idx."""
    jpath = os.path.join(pool_dir, f'pool_q{int(idx):03d}.json')
    if not os.path.exists(jpath):
        raise FileNotFoundError(f'Missing pool json: {jpath}')
    meta = json.load(open(jpath, encoding='utf-8'))
    npath = os.path.join(pool_dir, meta.get('npz_file', f'pool_q{int(idx):03d}.npz'))
    if not os.path.exists(npath):
        raise FileNotFoundError(f'Missing pool npz: {npath}')
    npz = np.load(npath, allow_pickle=False)
    return meta, npz


def _build_inst_from_pool(meta, npz):
    """Reconstruct inst_dict and candidate order 1..N from dumped pool arrays."""
    clusters_meta = meta.get('clusters_meta', [])
    anchors_meta = meta.get('anchors_meta', [])
    inst_dict = {}
    order = []
    for k, cm in enumerate(clusters_meta):
        cid = k + 1
        pts = np.asarray(npz[f'c_{k}_pts'], dtype=np.float32) if f'c_{k}_pts' in npz else np.zeros((0, 3), dtype=np.float32)
        inst_dict[cid] = {'label': meta.get('target_cls', 'object'), 'pts_aligned': pts, 'bbox': cm['bbox']}
        order.append(cid)
    next_id = 100
    for k, am in enumerate(anchors_meta):
        pts = np.asarray(npz[f'a_{k}_pts'], dtype=np.float32) if f'a_{k}_pts' in npz else np.zeros((0, 3), dtype=np.float32)
        if len(pts) > 0:
            inst_dict[next_id] = {'label': am['label'], 'pts_aligned': pts, 'bbox': am['bbox']}
            next_id += 1
    return inst_dict, order


def _arm_run_id(arm, bev_mode, use_table, planned_sig, model_name, thinking):
    cfg = {
        'suite': 'suite_a_2x2_backend',
        'arm': arm,
        'bev_mode': bev_mode,
        'use_table': bool(use_table),
        'model': model_name,
        'thinking': int(thinking),
    }
    return hashlib.sha256(
        json.dumps({'planned': planned_sig, 'cfg': cfg}, sort_keys=True).encode('utf-8')
    ).hexdigest()[:16], cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool_dir', required=True)
    ap.add_argument('--anno', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--arm', default='all', choices=['all', 'world_notbl', 'hbev_notbl', 'world_tbl', 'hbev_tbl'])
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    ap.add_argument('--only_idx', default='')
    ap.add_argument('--thinking', type=int, default=1)
    args = ap.parse_args()

    os.environ['TAB_THINKING'] = str(int(args.thinking))
    os.environ.setdefault('TAB_IMG_MAX_SIDE', '1024')
    os.environ.setdefault('TAB_API_MAX_TOKENS', '4096')
    os.environ.setdefault('TAB_GEN_TEMPERATURE', '0')

    anno_raw = json.load(open(args.anno, encoding='utf-8'))
    # 物理隔离 GT：仅提取 idx, scene_id, description 用于对齐校验与纯文本推理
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
    anno_safe.sort(key=lambda a: (a['scene_id'], a['idx']))

    arms = list(ARM_SPECS.keys()) if args.arm == 'all' else [args.arm]
    os.makedirs(args.out_dir, exist_ok=True)
    bev_cache_dir = os.path.join(args.out_dir, 'tmp_bev')
    os.makedirs(bev_cache_dir, exist_ok=True)

    planned_sig = [
        [a['idx'], hashlib.sha256(a['description'].encode('utf-8')).hexdigest()]
        for a in anno_safe
    ]

    arm_state = {}
    for arm in arms:
        bev_mode, use_table = ARM_SPECS[arm]
        run_id, cfg_sig = _arm_run_id(arm, bev_mode, use_table, planned_sig, args.model, args.thinking)
        out_path = os.path.join(args.out_dir, f'results_{arm}.jsonl')
        mf_path = out_path + '.manifest.json'
        if os.path.exists(mf_path):
            mf = json.load(open(mf_path, encoding='utf-8'))
            if mf.get('run_id') != run_id:
                raise RuntimeError(f'Manifest mismatch for {out_path}: {mf.get("run_id")} vs {run_id}')
        elif os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            raise RuntimeError(f'Output exists without manifest: {out_path}')
        else:
            with open(mf_path, 'w', encoding='utf-8') as fmf:
                json.dump({'run_id': run_id, 'planned_ids': [a['idx'] for a in anno_safe], 'cfg': cfg_sig}, fmf, ensure_ascii=False, indent=2)

        done = set()
        if os.path.exists(out_path):
            with open(out_path, encoding='utf-8') as f_in:
                for l_no, line in enumerate(f_in, 1):
                    if not line.strip():
                        continue
                    try:
                        rec_old = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec_old.get('run_id') != run_id:
                        raise RuntimeError(f'{out_path}:{l_no} run_id mismatch')
                    done.add(int(rec_old['idx']))
        arm_state[arm] = {
            'bev_mode': bev_mode,
            'use_table': use_table,
            'run_id': run_id,
            'out_path': out_path,
            'done': done,
            'fout': open(out_path, 'a', encoding='utf-8'),
        }
        print(f'[ablate:{arm}] run_id={run_id} planned={len(anno_safe)} skipped_done={len(done)}', flush=True)

    from agent.client import Client
    client = Client(args.model)

    need_world = any(ARM_SPECS[a][0] == 'world' for a in arms)
    need_heading = any(ARM_SPECS[a][0] == 'heading' for a in arms)
    need_table = any(ARM_SPECS[a][1] for a in arms)

    for n_q, item in enumerate(anno_safe, 1):
        idx = item['idx']
        scene_id = item['scene_id']
        desc = item['description']
        pending_arms = [a for a in arms if idx not in arm_state[a]['done']]
        if not pending_arms:
            continue

        meta, npz = load_pool_item(args.pool_dir, idx)
        try:
            if meta.get('scene_id') != scene_id:
                raise RuntimeError(f'Pool scene mismatch idx={idx}: {meta.get("scene_id")} vs {scene_id}')
            clusters_meta = meta.get('clusters_meta', [])
            n_clusters = len(clusters_meta)

            if n_clusters == 0:
                for arm in pending_arms:
                    rec = {
                        'idx': idx, 'scene_id': scene_id, 'arm': arm, 'run_id': arm_state[arm]['run_id'],
                        'status': 'no_clusters', 'n_clusters': 0, 'pick': 0, 'pred_bbox': None, 'why': '', 'elapsed_s': 0.0,
                    }
                    arm_state[arm]['fout'].write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
                    arm_state[arm]['fout'].flush()
                continue

            if n_clusters == 1:
                for arm in pending_arms:
                    rec = {
                        'idx': idx, 'scene_id': scene_id, 'arm': arm, 'run_id': arm_state[arm]['run_id'],
                        'status': 'ok', 'n_clusters': 1, 'pick': 1, 'pred_bbox': clusters_meta[0]['bbox'],
                        'why': 'single_cluster', 'elapsed_s': 0.0,
                    }
                    arm_state[arm]['fout'].write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
                    arm_state[arm]['fout'].flush()
                continue

            inst_dict, order = _build_inst_from_pool(meta, npz)
            pts_scene = np.asarray(npz['pts_scene'], dtype=np.float32) if 'pts_scene' in npz else np.zeros((0, 3), dtype=np.float32)
            cols_scene = np.asarray(npz['cols_scene'], dtype=np.uint8) if 'cols_scene' in npz else np.zeros((0, 3), dtype=np.uint8)
            axis = np.asarray(npz['axis'], dtype=np.float64)
            T_best = np.asarray(npz['T_best'], dtype=np.float64)
        finally:
            npz.close()
        info = meta.get('info', {})
        target_cls = meta.get('target_cls', 'object')
        fp_path = os.path.join(args.pool_dir, meta['fp_img']) if meta.get('fp_img') else None
        gal_path = os.path.join(args.pool_dir, meta['gal_img']) if meta.get('gal_img') else None
        if not (fp_path and os.path.exists(fp_path)):
            raise FileNotFoundError(f'Missing pool FP image for idx={idx}: {fp_path}')

        wbev_path = os.path.join(bev_cache_dir, f'q{idx:03d}_wbev.jpg')
        hbev_path = os.path.join(bev_cache_dir, f'q{idx:03d}_hbev.jpg')
        if need_world and not os.path.exists(wbev_path):
            img_w = render_heading_bev(
                pts_scene, cols_scene, inst_dict, order, target_cls, T_best, axis,
                size=800, info=info, world_frame=True,
            )
            img_w.save(wbev_path, quality=92)
        if need_heading and not os.path.exists(hbev_path):
            img_h = render_heading_bev(
                pts_scene, cols_scene, inst_dict, order, target_cls, T_best, axis,
                size=800, info=info, world_frame=False,
            )
            img_h.save(hbev_path, quality=92)

        spatial_tbl = ''
        if need_table:
            spatial_tbl = build_spatial_table(pts_scene, inst_dict, order, target_cls, T_best, axis, info=info)

        for arm in pending_arms:
            bev_mode, use_table = ARM_SPECS[arm]
            bev_path = wbev_path if bev_mode == 'world' else hbev_path
            t_q0 = time.time()
            pick, why, last_err = 0, '', None
            for _att in range(3):
                try:
                    pick, why = ask_b4_ablation(
                        client, fp_path, bev_path, spatial_tbl, desc, len(order),
                        gallery_path=gal_path, bev_mode=bev_mode, use_table=use_table,
                    )
                    break
                except Exception as e:
                    last_err = e
                    print(f'[ablate:{arm}] idx={idx} attempt={_att+1} err: {e}', flush=True)
                    time.sleep(5)
            elapsed = round(time.time() - t_q0, 2)
            if 1 <= int(pick) <= n_clusters:
                rec = {
                    'idx': idx, 'scene_id': scene_id, 'arm': arm, 'run_id': arm_state[arm]['run_id'],
                    'status': 'ok', 'n_clusters': n_clusters, 'pick': int(pick),
                    'pred_bbox': clusters_meta[int(pick) - 1]['bbox'], 'why': why, 'elapsed_s': elapsed,
                }
            elif last_err is not None:
                rec = {
                    'idx': idx, 'scene_id': scene_id, 'arm': arm, 'run_id': arm_state[arm]['run_id'],
                    'status': 'runtime_error', 'n_clusters': n_clusters, 'pick': 0,
                    'pred_bbox': None, 'error': str(last_err)[:240], 'why': '', 'elapsed_s': elapsed,
                }
            else:
                rec = {
                    'idx': idx, 'scene_id': scene_id, 'arm': arm, 'run_id': arm_state[arm]['run_id'],
                    'status': 'invalid_prediction', 'n_clusters': n_clusters, 'pick': int(pick),
                    'pred_bbox': None, 'error': 'invalid_id', 'why': why, 'elapsed_s': elapsed,
                }
            arm_state[arm]['fout'].write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
            arm_state[arm]['fout'].flush()
            print(f'[ablate:{arm}] {n_q}/{len(anno_safe)} idx={idx} nc={n_clusters} pick={rec["pick"]} st={rec["status"]} {elapsed}s', flush=True)

        if n_q > 8:
            for p_rm in (wbev_path, hbev_path):
                if os.path.exists(p_rm):
                    try:
                        os.remove(p_rm)
                    except Exception:
                        pass

    for arm in arms:
        arm_state[arm]['fout'].close()
        print(f'[ablate:{arm}] DONE -> {arm_state[arm]["out_path"]}', flush=True)


if __name__ == '__main__':
    main()
