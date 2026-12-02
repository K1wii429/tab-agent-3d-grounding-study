# -*- coding: utf-8 -*-
"""E1：消除提示词混淆——用 pipeline 自己的 query_parse 类别名重做候选诊断

背景（验证评审 D2）：
  之前的候选级实验一律用 ScanNet 数据集标签（如 "chair"）作 SAM3 提示，
  而真实 pipeline 用 query_parse 解析出的短语（如 "black office chair"）。
  在 20 条成功样本上两者平均 IoU 为 0.315 vs 0.511，说明提示词会大幅改变掩码质量。
  => "VLM 选不出正确物体"的结论因此不可靠，必须先消除这个混淆。

本脚本：
  1. 对每条查询调用仓库原生的 QueryParseTool，拿到 target_class（pipeline 行为）
  2. 用该 target_class 跑 24 帧 SAM3，收集候选并反投影
  3. 记录：最佳候选 IoU、最佳候选在 SAM 分数里的排名、候选数
  4. 同时记录数据集标签作对照，便于事后比较

不跑 agent、不做选择、不调第二次 VLM。成本：54 次 query_parse ≈ ¥1。
"""
import glob
import json
import os
import sys

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
SAM_PATH = os.environ.get('SAM_PATH', '/root/autodl-tmp/models/sam3')
OUT = os.environ.get('E1_OUT', '/root/e1/results.jsonl')
PARSED_OUT = os.environ.get('E1_PARSED', '/root/e1/parsed.jsonl')

K_FRAMES = int(os.environ.get('E1_K', '24'))
THRESH = float(os.environ.get('E1_THRESH', '0.5'))

sys.path.insert(0, TAB)
from PIL import Image  # noqa: E402
import cv2  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np  # noqa: E402


def iou3(g, p):
    g = np.asarray(g, float); p = np.asarray(p, float)
    gmn, gmx = g[:3] - g[3:] / 2, g[:3] + g[3:] / 2
    pmn, pmx = p[:3] - p[3:] / 2, p[:3] + p[3:] / 2
    inter = np.maximum(0, np.minimum(gmx, pmx) - np.maximum(gmn, pmn))
    vi = float(inter.prod())
    if vi <= 0:
        return 0.0
    vg, vp = float(g[3:].prod()), float(p[3:].prod())
    den = vg + vp - vi
    return vi / den if den > 0 else 0.0


def dataset_label(scene, object_id):
    """ScanNet 数据集标签（对照组）"""
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[object_id] if 0 <= object_id < len(labels) else None


def scan_with_class(proc, model, scene, gt, cls, info, frames):
    """用给定类别名跑 K 帧，返回 (best_iou, rank_of_best_by_sam, n_cand, best_sam)"""
    if not cls:
        return 0.0, -1, 0, 0.0
    step = max(1, len(frames) // K_FRAMES)
    picked = frames[::step][:K_FRAMES]
    cands = []
    for f in picked:
        try:
            img = Image.open(f).convert('RGB')
            _, results = segment_mask(proc, model, img, cls, THRESH)
            masks = results.get('masks') if isinstance(results, dict) else None
            if masks is None or len(masks) == 0:
                continue
            scores = results.get('scores')
            fp = _frame_points(f, info, DATA, scene)
            if fp is None:
                continue
            pts_w, ui, vi, ch, cw = fp
            for sid in range(len(masks)):
                m = _mask_to_np(masks[sid])
                if m is None or m.sum() == 0:
                    continue
                if m.shape[0] != ch or m.shape[1] != cw:
                    m = cv2.resize(m.astype(np.uint8), (cw, ch),
                                   interpolation=cv2.INTER_NEAREST) > 0
                pts = pts_w[m[vi, ui]]
                if pts.shape[0] < 10:
                    continue
                mn, mx = pts.min(axis=0), pts.max(axis=0)
                box = np.concatenate([(mn + mx) / 2, mx - mn])
                try:
                    sam = float(scores[sid]) if scores is not None and len(scores) > sid else 0.5
                except Exception:
                    sam = 0.5
                cands.append((iou3(gt, box), sam))
        except Exception:
            continue
    if not cands:
        return 0.0, -1, 0, 0.0
    cands.sort(key=lambda x: -x[1])
    ious = [c[0] for c in cands]
    best = max(ious)
    rank = int(np.argmax(ious))          # 在 SAM 降序榜里的位置
    return float(best), rank, len(cands), float(cands[0][1])


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    import torch
    from transformers import Sam3Processor, Sam3Model

    # 只有需要 query_parse 时才构造 VLM Client（跳过模式下不依赖 API Key）
    qp = None
    if os.environ.get('E1_SKIP_PARSE', '0') != '1':
        from agent.client import Client
        from agent.tools.base import ToolContext
        from agent.tools.grounding import QueryParseTool

        client = Client(os.environ.get('E1_MODEL', 'api:qwen3.5-35b-a3b'))
        ctx = ToolContext(client=client, sam_processor=None, sam_model=None,
                          cache_dir='/root/e1/tmp', scannet_video_path=FRAMES_ROOT,
                          scannet_info_path=DATA)
        qp = QueryParseTool(ctx)
        os.makedirs('/root/e1/tmp', exist_ok=True)

    print('[e1] 加载 SAM3 ...', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')
    fpar = open(PARSED_OUT, 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, gt, desc = a['scene_id'], int(a['object_id']), a['gt_bbox'], a['description']

            # 1) pipeline 自己的解析
            pclass = None
            if os.environ.get('E1_SKIP_PARSE', '0') == '1':
                # 跳过 query_parse，直接与数据集标签相同（用于批量扫描命中样本）
                try:
                    dcls0 = dataset_label(scene, oid)
                except Exception:
                    dcls0 = None
                b0, r0, n0, s0 = scan_with_class(proc, model, scene, gt, dcls0, info0 if False else _load_info(os.path.join(DATA, scene, scene + '.txt')), sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg'))))
                rec0 = {'idx': idx, 'scene': scene, 'parsed_class': dcls0, 'dataset_class': dcls0,
                        'par_best_iou': round(b0, 4), 'par_rank': r0, 'par_n': n0, 'par_sam': round(s0, 3),
                        'dat_best_iou': round(b0, 4), 'dat_rank': r0, 'dat_n': n0, 'dat_sam': round(s0, 3)}
                fout.write(json.dumps(rec0, ensure_ascii=False) + "\n")
                fout.flush()
                print(f'[e1] {n}/{len(idx_list)} idx={idx} 跳过解析 类别={dcls0} IoU={b0:.3f}(rank{r0})', flush=True)
                continue
            try:
                raw = qp.run(f'Description: {desc}')
                pq = json.loads(raw)
                pclass = str(pq.get('target_class', '')).strip() or None
                fpar.write(json.dumps({'idx': idx, 'parsed_query': pq}, ensure_ascii=False) + '\n')
                fpar.flush()
            except Exception as e:
                print(f'[e1] idx={idx} query_parse 失败: {e}', flush=True)

            # 2) 数据集标签（对照）
            try:
                dclass = dataset_label(scene, oid)
            except Exception:
                dclass = None

            info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
            frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            if not frames:
                continue

            b_par, r_par, n_par, s_par = scan_with_class(proc, model, scene, gt, pclass, info, frames)
            # 数据集标签那一路默认跳过（我们已有历史结果，可离线 join），省一半 GPU
            if os.environ.get('E1_WITH_DATASET', '0') == '1':
                b_dat, r_dat, n_dat, s_dat = scan_with_class(proc, model, scene, gt, dclass, info, frames)
            else:
                b_dat, r_dat, n_dat, s_dat = -1.0, -1, -1, -1.0

            rec = {'idx': idx, 'scene': scene,
                   'parsed_class': pclass, 'dataset_class': dclass,
                   'par_best_iou': round(b_par, 4), 'par_rank': r_par, 'par_n': n_par, 'par_sam': round(s_par, 3),
                   'dat_best_iou': round(b_dat, 4), 'dat_rank': r_dat, 'dat_n': n_dat, 'dat_sam': round(s_dat, 3)}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[e1] {n}/{len(idx_list)} idx={idx} 解析='{pclass}' 数据='{dclass}' "
                  f"parIoU={b_par:.3f}(rank{r_par}) datIoU={b_dat:.3f}(rank{r_dat})", flush=True)
        except Exception as e:
            import traceback
            print(f'[e1] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()

    fout.close()
    fpar.close()
    print('[e1] DONE', flush=True)


if __name__ == '__main__':
    main()
