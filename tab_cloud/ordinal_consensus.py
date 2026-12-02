# -*- coding: utf-8 -*-
"""Idea 2 完整机制：每帧序数求解 + 跨帧 3D 共识

依据上一轮诊断：
  * "从右数"= 观察者右（相机右轴），实测 GT 排名中位数 2，明显优于场景轴
  * 单帧天花板低（0.141），所以要把**多帧的序数答案**做 3D 共识

流程（每条查询）：
  1. 扫 K 帧，每帧切同类候选
  2. 每帧内：沿相机右轴排序（方向由描述决定），取第 k 个 -> 一个 3D 框
  3. 把这些"第 k 个"的框按 3D IoU>=0.3 聚类，取最大簇
  4. 簇内取中位数框 -> 最终答案
  5. 与 GT 算 IoU，并与单帧神谕对比

与之前所有方案的区别：
  * 不吸收候选（避免"吞错物体"）
  * 不下采样点（避免框失真）
  * 每帧的判断是确定性的，跨帧只做"哪一个 3D 位置被最多帧支持"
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
OUT = os.environ.get('OC_OUT', '/root/or/results_consensus.jsonl')

K_FRAMES = int(os.environ.get('OC_K', '24'))
THRESH = float(os.environ.get('OC_THRESH', '0.5'))
CLUSTER_IOU = float(os.environ.get('OC_CLUSTER', '0.3'))

sys.path.insert(0, TAB)
from PIL import Image  # noqa: E402
import cv2  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask, load_extrinsics  # noqa: E402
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


def true_class(scene, object_id):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[object_id] if 0 <= object_id < len(labels) else None


def parse_ordinal(desc):
    d = desc.lower()
    k = None
    if 'last' in d:
        k = -1
    for w, v in (('second', 2), ('third', 3), ('fourth', 4), ('fifth', 5)):
        if w in d:
            k = v
            break
    if k is None:
        return None
    from_right = ('right' in d) and ('left' not in d)
    if 'left' in d and 'right' in d:
        from_right = d.find('right') < d.find('left')
    return k, from_right, (k == -1)


def cam_right(f):
    ext = f.replace('.jpg', '.txt')
    if not os.path.exists(ext):
        return None
    T = load_extrinsics(ext)
    if hasattr(T, 'cpu'):
        T = T.cpu().numpy()
    T = np.asarray(T, float)
    if not np.isfinite(T).all():
        return None
    r = T[:3, 0]
    n = np.linalg.norm(r)
    return r / n if n > 1e-6 else None


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    import torch
    from transformers import Sam3Processor, Sam3Model
    print(f'[oc] 每帧序数 + 跨帧共识 K={K_FRAMES} cluster_iou>={CLUSTER_IOU}', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, gt, desc = a['scene_id'], int(a['object_id']), a['gt_bbox'], a['description']
            po = parse_ordinal(desc)
            cls = true_class(scene, oid)
            if not cls or not po:
                continue
            k, from_right, is_last = po
            info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
            frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            if not frames:
                continue
            step = max(1, len(frames) // K_FRAMES)
            picked = frames[::step][:K_FRAMES]

            per_frame_boxes = []      # 每帧的第 k 个
            all_boxes = []
            for f in picked:
                try:
                    r = cam_right(f)
                    if r is None:
                        continue
                    img = Image.open(f).convert('RGB')
                    _, results = segment_mask(proc, model, img, cls, THRESH)
                    masks = results.get('masks') if isinstance(results, dict) else None
                    if masks is None or len(masks) < 2:
                        continue
                    fp = _frame_points(f, info, DATA, scene)
                    if fp is None:
                        continue
                    pts_w, ui, vi, ch, cw = fp
                    boxes = []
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
                        boxes.append(np.concatenate([(mn + mx) / 2, mx - mn]))
                    if len(boxes) < 2:
                        continue
                    all_boxes.extend(boxes)
                    proj = np.array([float(np.dot(b[:3], r)) for b in boxes])
                    order = np.argsort(proj)
                    if not from_right:
                        order = order[::-1]
                    kk = len(order) if is_last else k
                    if kk > len(order):
                        continue
                    per_frame_boxes.append((f, boxes[order[kk - 1]]))
                except Exception:
                    continue

            if not per_frame_boxes:
                fout.write(json.dumps({'idx': idx, 'n': 0}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            # 跨帧共识：按 3D IoU 聚类"第 k 个"
            groups = []
            for f, b in per_frame_boxes:
                placed = False
                for g in groups:
                    if iou3(g['rep'], b) >= CLUSTER_IOU:
                        g['m'].append(b); placed = True; break
                if not placed:
                    groups.append({'rep': b, 'm': [b]})
            best = max(groups, key=lambda g: len(g['m']))
            fused = np.median(np.array(best['m']), axis=0)
            cons_iou = iou3(gt, fused)

            # 对照
            single_best = max((iou3(gt, b) for _, b in per_frame_boxes), default=0.0)
            oracle = max((iou3(gt, b) for b in all_boxes), default=0.0)

            rec = {'idx': idx, 'cls': cls, 'k': k, 'n_frames_ok': len(per_frame_boxes),
                   'n_groups': len(groups), 'votes': len(best['m']),
                   'consensus_iou': round(float(cons_iou), 4),
                   'best_single_iou': round(float(single_best), 4),
                   'oracle': round(float(oracle), 4)}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[oc] {n}/{len(idx_list)} idx={idx} k={k} 帧={len(per_frame_boxes)} "
                  f"簇={len(groups)} 票={len(best['m'])} "
                  f"共识={cons_iou:.3f} 单帧最佳={single_best:.3f} 神谕={oracle:.3f}", flush=True)
        except Exception as e:
            import traceback
            print(f'[oc] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()

    fout.close()
    print('[oc] DONE', flush=True)


if __name__ == '__main__':
    main()
