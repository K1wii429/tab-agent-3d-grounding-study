"""
ScanRefer 250 条全量评测驱动（云端 4090D 版）
- 逐条复刻 main.py 的单例流程（含 getitem 真值计算）
- 每条结果独立保存 res_qXXX.json -> results.jsonl，中断后重跑自动跳过已完成条目
- 单条失败（Abort/解析失败/异常）记 iou=0 继续，不中断整体
- SAM3 粗筛持久缓存（TAB_MASK_CACHE_DIR），同场景同类目标的查询直接复用

运行见 README-云端运行手册.md（须先启动 vLLM 服务）
"""
import os
import sys
import re
import gc
import json
import time
import shutil
import argparse
import traceback

import numpy as np
import torch
import open3d as o3d

REPO = "/root/autodl-tmp/tab-agent"
sys.path.insert(0, REPO)
sys.path.append(REPO)

from datasets.scanref import *      # noqa: F401,F403  read_axis_alignment/load_bboxes/align_axis
from mm_utils.utils import *        # noqa: F401,F403  init_seeds/copy_and_clean/save_json/load_json/calculate_iou_3d
from pcd.pcd_loader import load_o3d_pcd


def getitem(item, anno_path):
    """与 main.py 完全一致的真值构建逻辑"""
    scene_id = item["scene_id"]
    object_id = int(item["object_id"])
    object_name = item["object_name"].replace('_', ' ')
    description = item["description"].strip()

    ply_path = os.path.join(anno_path, scene_id, scene_id + '_vh_clean_2.ply')
    segs_path = os.path.join(anno_path, scene_id, scene_id + '_vh_clean_2.0.010000.segs.json')
    agg_path = os.path.join(anno_path, scene_id, scene_id + '.aggregation.json')
    axisAlignment = read_axis_alignment(os.path.join(anno_path, scene_id, scene_id + '.txt'))

    labels, bboxes = load_bboxes(ply_path, segs_path, agg_path, axisAlignment)
    cnt = labels.count(object_name)
    assert len(labels) == len(bboxes)
    labels = [labels[object_id]]
    bboxes = [bboxes[object_id]]

    point_cloud = load_o3d_pcd(ply_path)
    points = np.asarray(point_cloud.points)
    points_aligned = align_axis(points, axisAlignment)
    point_cloud.points = o3d.utility.Vector3dVector(points_aligned)

    data_dict = {'bbox': []}
    for label, bbox in zip(labels, bboxes):
        data_dict['bbox'].append(bbox)
    data_dict['bbox'] = torch.tensor(np.array(data_dict['bbox']))
    data_dict['scene_id'] = scene_id
    data_dict['point_cloud'] = point_cloud
    data_dict['object_name'] = labels
    data_dict['object_id'] = object_id
    data_dict['description'] = description
    data_dict['axisAlignment'] = axisAlignment
    data_dict['type'] = 'multiple' if cnt > 1 else 'unique'
    return data_dict


def parse_pred_bbox(cache_dir):
    """逆序扫描 chat_history 提取最后一个 6 元预测框（容错格式重写与科学计数法）"""
    try:
        from mm_utils.utils import load_json
        chat_history = load_json(os.path.join(cache_dir, 'chat_history.json'))
        _num_re = r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?"
        for _msg in reversed(chat_history):
            _content = _msg.get('content', '')
            if isinstance(_content, list):
                _text = " ".join(c.get('text', '') for c in _content if isinstance(c, dict))
            else:
                _text = str(_content)
            _m_list = re.search(r"\[([^\[\]]+)\]", _text)
            _nums = re.findall(_num_re, _m_list.group(1) if _m_list else _text)
            if len(_nums) == 6:
                return np.array(_nums, dtype=float)
        return None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anno', default='/root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json')
    ap.add_argument('--scannet_video_path', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--scannet_info_path', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--sam_path', default='/root/autodl-tmp/models/sam3')
    ap.add_argument('--client_id', default='api:qwen3-vl-32b-awq')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--cache_dir', default='/root/autodl-tmp/eval_workspace')
    ap.add_argument('--out_dir', default='/root/autodl-tmp/results')
    ap.add_argument('--seed', type=int, default=3407)
    ap.add_argument('--max_steps', type=int, default=20)
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 条（冒烟测试用），0=全量')
    ap.add_argument('--start', type=int, default=0, help='从第 N 条开始（配合断点，一般不用手动给）')
    ap.add_argument('--only_idx', type=str, default='', help='只跑指定下标，逗号分隔，如 "9,17,31"（消歧 A/B 用）')
    args = ap.parse_args()
    only = None
    if getattr(args, 'only_idx', ''):
        only = {int(x) for x in str(args.only_idx).replace(' ', '').split(',') if x != ''}
        print(f'[bench] 仅跑指定下标 {len(only)} 条: {sorted(only)}')

    with open(args.anno, 'r', encoding='utf-8') as f:
        anno = json.load(f)
    if isinstance(anno, dict):
        for k in ("scanrefer", "annotations", "data", "items"):
            if k in anno:
                anno = anno[k]
                break
    if args.limit > 0:
        anno = anno[:args.limit]
    n_total = len(anno)
    print(f"[bench] 共 {n_total} 条查询")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    results_path = os.path.join(args.out_dir, 'results.jsonl')

    from agent.loop import AgentLoop

    t_start = time.time()
    done_before = 0
    for idx in range(args.start, n_total):
        if only is not None and idx not in only:
            continue
        q = anno[idx]
        res_file = os.path.join(args.out_dir, f'res_q{idx:03d}.json')
        if os.path.exists(res_file):
            done_before += 1
            continue

        scene_id = q['scene_id']
        t0 = time.time()
        print(f"\n{'='*60}\n[query {idx+1}/{n_total}] {scene_id} | {q['object_name']}\n{q['description'][:100]}...")

        status, iou, pred_list = 'ok', 0.0, []
        item = None
        cache_dir = os.path.join(args.cache_dir, f'q{idx:03d}')
        agent = None
        try:
            init_seeds(args.seed)
            if os.path.exists(cache_dir):
                shutil.rmtree(cache_dir)

            item = getitem(q, args.scannet_info_path)

            agent = AgentLoop(
                client_id=args.client_id,
                sam_path=args.sam_path,
                cache_dir=cache_dir,
                scannet_video_path=args.scannet_video_path,
                scannet_info_path=args.scannet_info_path,
                max_steps=args.max_steps,
            )
            agent.to(args.device)

            agent._make_cache_dir()
            copy_and_clean(os.path.join(args.scannet_video_path, item['scene_id']), cache_dir)
            o3d.io.write_point_cloud(os.path.join(cache_dir, 'scene_pcd.ply'), item['point_cloud'])

            task_success = agent.run(f"The scene_id is {item['scene_id']}. The query is: {item['description']}")

            pred = parse_pred_bbox(cache_dir)
            if pred is None:
                status, pred_list = 'no_bbox', []
                print(f"[query {idx}] ⚠️ 未解析到预测框（Abort 或格式异常）")
            else:
                gt_bbox = item['bbox'][0].cpu().numpy()
                iou = float(calculate_iou_3d(gt_bbox, pred))
                pred_list = pred.tolist()
                if not task_success:
                    status = 'finished_with_error'
        except Exception:
            status = 'exception'
            traceback.print_exc()
        finally:
            # 逐条清理，防显存/内存累积
            if agent is not None:
                try:
                    del agent
                except Exception:
                    pass
            gc.collect()
            torch.cuda.empty_cache()

        gt_bbox_out = []
        try:
            gt_bbox_out = item['bbox'][0].cpu().numpy().tolist()
        except Exception:
            pass

        res = {
            'idx': idx,
            'scene_id': scene_id,
            'object_id': q.get('object_id'),
            'object_name': q.get('object_name'),
            'query': q['description'],
            'type': item['type'] if item is not None else 'unknown',
            'gt_bbox': gt_bbox_out,
            'pred_bbox': pred_list,
            'iou': iou,
            'status': status,
            'seconds': round(time.time() - t0, 1),
        }
        save_json(res, res_file)
        with open(results_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(res, ensure_ascii=False) + '\n')

        elapsed = time.time() - t_start
        n_done = done_before + (idx - args.start + 1)
        eta_h = elapsed / n_done * (n_total - n_done) / 3600
        print(f"[query {idx}] {status} iou={iou:.4f} 用时 {res['seconds']}s | ETA {eta_h:.1f}h")

    print(f"\n[bench] 全部完成。结果在 {args.out_dir}")
    print("[bench] 运行 summarize_results.py 生成 acc@0.25 / acc@0.5 汇总")


if __name__ == '__main__':
    main()
