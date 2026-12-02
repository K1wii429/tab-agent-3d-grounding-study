# -*- coding: utf-8 -*-
"""Idea 2 诊断：序数排序在三维里是否成立？

不做任何调参、不吸收、不下采样。只回答一个问题：

  在"同类候选最全的那一帧"里，把候选沿某个轴排序，
  **GT 物体排在第几？** 与描述里要求的第 k 个是否一致？

测三种参考系：
  cam_right : 该帧相机右轴（观察者视角，"从右数"最直接的理解）
  cam_right_neg : 相机左轴
  room_x    : 场景坐标 x 轴（对齐后，Dataset 的惯用"左右"）
  room_z    : 场景坐标 z 轴

指标：
  rank_hit  : GT 物体沿该轴的排名 == k（方向按描述里的 left/right 决定）
  top1_iou  : 若直接取"该轴上的第 k 个"，得到的框与 GT 的 IoU
  oracle    : 该帧内所有候选的最佳 IoU（排序再好也超不过它）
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
OUT = os.environ.get('OR_OUT', '/root/or/results.jsonl')

K_FRAMES = int(os.environ.get('OR_K', '12'))
THRESH = float(os.environ.get('OR_THRESH', '0.5'))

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
    """返回 (k, from_right, is_last)"""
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


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    import torch
    from transformers import Sam3Processor, Sam3Model
    print(f'[or] 序数诊断 K={K_FRAMES}', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')
    hits = {'cam_right': 0, 'cam_right_neg': 0, 'room_x': 0, 'room_z': 0}
    tot = 0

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

            # 逐帧收集候选，选"候选最多"的那一帧
            best_frame = None
            for f in picked:
                try:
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
                    if best_frame is None or len(boxes) > len(best_frame['boxes']):
                        ext = f.replace('.jpg', '.txt')
                        right = None
                        if os.path.exists(ext):
                            T = load_extrinsics(ext)
                            if hasattr(T, 'cpu'):
                                T = T.cpu().numpy()
                            right = np.asarray(T, float)[:3, 0]
                        best_frame = {'f': f, 'boxes': boxes, 'right': right}
                except Exception:
                    continue
            if best_frame is None:
                continue

            boxes = best_frame['boxes']
            ious = [iou3(gt, b) for b in boxes]
            oracle = max(ious)
            gt_ci = int(np.argmax(ious))

            axes = {'room_x': np.array([1.0, 0, 0]), 'room_z': np.array([0, 0, 1.0])}
            if best_frame['right'] is not None:
                axes['cam_right'] = best_frame['right']
                axes['cam_right_neg'] = -best_frame['right']

            res = {}
            for name, ax in axes.items():
                proj = np.array([float(np.dot(b[:3], ax)) for b in boxes])
                order = np.argsort(proj)          # 沿轴从小到大
                # 描述说"从右数" -> 取轴的正方向（投影大的一侧）为起点
                if not from_right:
                    order = order[::-1]
                kk = len(boxes) if is_last else k
                if kk > len(order):
                    res[name] = {'rank': -1, 'hit': False, 'iou': 0.0}
                    continue
                chosen = order[kk - 1]
                rank = int(np.where(order == gt_ci)[0][0]) + 1
                res[name] = {'rank': rank, 'hit': bool(chosen == gt_ci),
                             'iou': round(float(ious[chosen]), 4)}
                if chosen == gt_ci:
                    hits[name] += 1
            tot += 1

            rec = {'idx': idx, 'cls': cls, 'k': k, 'is_last': is_last,
                   'from_right': from_right, 'n_cand': len(boxes),
                   'oracle': round(float(oracle), 4), 'gt_ci': gt_ci,
                   'axes': res}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[or] {n}/{len(idx_list)} idx={idx} k={k} n={len(boxes)} oracle={oracle:.3f} | "
                  + ' '.join(f"{nm}:rank{v['rank']}{'✅' if v['hit'] else ''}" for nm, v in res.items()), flush=True)
        except Exception as e:
            import traceback
            print(f'[or] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()

    fout.close()
    print('[or] DONE', flush=True)
    print(f'[or] 命中统计（选中即 GT）：{hits}，共 {tot} 条', flush=True)


if __name__ == '__main__':
    main()
