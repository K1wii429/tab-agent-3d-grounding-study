# -*- coding: utf-8 -*-
"""混合方案：视频追踪给「身份」，图像模型给「掩码质量」

依据（上午实测）：
    图像模型掩码好（IoU 0.6）但没有跨帧身份
    视频模型身份稳（连续跟 20 帧）但掩码差（IoU 0.1）

流程（每条查询，连续窗口 N 帧）：
  1. 视频追踪 -> 每帧 {track_id: mask_v}
  2. 图像模型 -> 每帧 {mask_i}（高质量）
  3. 每帧内，对每个 track_id 找与之 2D IoU 最高的图像掩码（>=0.3 才接受）
  4. 每个 track 聚合被接受的图像掩码 -> 3D 点云 -> 框
  5. 报告：可用 track 数、最佳 track 的 3D IoU、以及"只用图像掩码"的上界
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
SAM_PATH = os.environ.get('SAM_PATH', '/root/autodl-tmp/models/sam3')
OUT = os.environ.get('HY_OUTDIR', '/root/hy')
N = int(os.environ.get('HY_N', '20'))
MATCH_IOU = float(os.environ.get('HY_MATCH', '0.3'))
THRESH = float(os.environ.get('HY_THRESH', '0.5'))

sys.path.insert(0, TAB)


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


def iou2(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def to_np(x):
    import torch
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    if isinstance(x, (list, tuple)):
        if len(x) == 1:
            return to_np(x[0])
        return [to_np(v) for v in x]
    return np.asarray(x)


def main():
    import torch
    import cv2
    from PIL import Image
    from transformers import (Sam3VideoModel, Sam3VideoProcessor, Sam3Processor, Sam3Model)
    from datasets.scanref import load_bboxes, read_axis_alignment
    from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np
    from agent.tools.sub_tools import load_extrinsics

    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno = {a['idx']: a for a in json.load(open('/root/anno_250_with_gt.json', encoding='utf-8'))}

    def true_class(scene, oid):
        ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
        segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
        agg = os.path.join(DATA, scene, scene + '.aggregation.json')
        axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
        labels, _ = load_bboxes(ply, segs, agg, axis)
        return labels[oid] if 0 <= oid < len(labels) else None

    vproc = Sam3VideoProcessor.from_pretrained(SAM_PATH)
    vmodel = Sam3VideoModel.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0').eval()
    iproc = Sam3Processor.from_pretrained(SAM_PATH)
    imodel = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0').eval()

    os.makedirs(OUT, exist_ok=True)
    fout = open(os.path.join(OUT, 'hybrid.jsonl'), 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, gt = a['scene_id'], int(a['object_id']), a['gt_bbox']
            cls = true_class(scene, oid)
            if not cls:
                continue
            jpgs = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            if not jpgs:
                continue
            info = _load_info(os.path.join(DATA, scene, scene + '.txt'))

            # 连续窗口：先将 axis-aligned gt_c 逆变换回未对齐世界系，再投影找目标居中且距离适中的帧
            axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
            axis_inv = np.linalg.inv(np.asarray(axis, float))
            gt_c_unaligned = axis_inv @ np.array([gt[0], gt[1], gt[2], 1.0], dtype=float)
            W_img, H_img = float(info['colorWidth']), float(info['colorHeight'])
            best_i, best_score = 0, -1.0
            for i in range(0, len(jpgs), max(1, len(jpgs) // 40)):
                ext = jpgs[i].replace('.jpg', '.txt')
                if not os.path.exists(ext):
                    continue
                try:
                    T = load_extrinsics(ext)
                    if hasattr(T, 'cpu'):
                        T = T.cpu().numpy()
                    T = np.asarray(T, float)
                    if not np.isfinite(T).all():
                        continue
                    pc = np.linalg.inv(T) @ gt_c_unaligned
                    z = pc[2]
                    if z <= 0.6 or z > 6.0:
                        continue
                    u = pc[0] * float(info['fx_color']) / z + float(info['mx_color'])
                    v = pc[1] * float(info['fy_color']) / z + float(info['my_color'])
                    if not (0 <= u < W_img and 0 <= v < H_img):
                        continue
                    # 偏向图像居中且距离在 1.5-3.0m 的清晰全景视角
                    center_pen = ((u / W_img - 0.5) ** 2 + (v / H_img - 0.5) ** 2) ** 0.5
                    dist_score = 1.0 / (1.0 + abs(z - 2.2))
                    score = dist_score * (1.0 - 0.8 * center_pen)
                    if score > best_score:
                        best_score, best_i = score, i
                except Exception:
                    continue
            lo = max(0, best_i - N // 2)
            picked = jpgs[lo:lo + N]
            imgs = [Image.open(f).convert('RGB') for f in picked]
            print(f'[hy] {n}/{len(idx_list)} idx={idx} scene={scene} 帧={len(imgs)} cls={cls}', flush=True)

            # 1) 视频追踪
            sess = vproc.init_video_session(video=imgs, inference_device='cuda:0',
                                            video_storage_device='cpu', dtype=torch.float16)
            vproc.add_text_prompt(sess, text=cls)
            track_masks = defaultdict(dict)      # id -> {frame_i: mask}
            for i in range(len(imgs)):
                try:
                    with torch.no_grad():
                        out = vmodel(inference_session=sess, frame_idx=i)
                    res = vproc.postprocess_outputs(sess, out,
                                                    original_sizes=[[imgs[i].height, imgs[i].width]])
                    ms = to_np(res.get('masks') if isinstance(res, dict) else getattr(res, 'masks', None))
                    ids = to_np(res.get('object_ids') if isinstance(res, dict) else getattr(res, 'object_ids', None))
                    if ms is None:
                        continue
                    if isinstance(ms, list):
                        ms = ms[0]
                    if ids is None:
                        ids = np.arange(len(ms))
                    if isinstance(ids, list):
                        ids = ids[0]
                    for k in range(len(ms)):
                        m = np.asarray(ms[k]).astype(bool)
                        if m.sum() >= 50:
                            track_masks[int(ids[k])][i] = m
                except Exception:
                    continue

            # 2) 图像模型（每帧）
            img_masks = {}       # frame_i -> [(mask, sam_score, box3d, pts)]
            for i, f in enumerate(picked):
                try:
                    fp = _frame_points(f, info, DATA, scene)
                    if fp is None:
                        continue
                    pts_w, ui, vi, ch, cw = fp
                    _, results = segment_mask_img(iproc, imodel, imgs[i], cls)
                    ms = results.get('masks') if isinstance(results, dict) else None
                    if ms is None:
                        continue
                    sc = results.get('scores')
                    lst = []
                    for sid in range(len(ms)):
                        m = _mask_to_np(ms[sid])
                        if m is None or m.sum() < 50:
                            continue
                        if m.shape[0] != ch or m.shape[1] != cw:
                            m = cv2.resize(m.astype(np.uint8), (cw, ch),
                                           interpolation=cv2.INTER_NEAREST) > 0
                        sel = m[vi, ui]
                        if sel.sum() < 10:
                            continue
                        pts = pts_w[sel]
                        mn, mx = pts.min(axis=0), pts.max(axis=0)
                        box = np.concatenate([(mn + mx) / 2, mx - mn])
                        try:
                            s = float(sc[sid]) if sc is not None and len(sc) > sid else 0.5
                        except Exception:
                            s = 0.5
                        lst.append((m, s, box, pts))
                    img_masks[i] = lst
                except Exception:
                    continue

            if not track_masks or not img_masks:
                fout.write(json.dumps({'idx': idx, 'error': 'no_masks',
                                       'n_track': len(track_masks), 'n_frames_img': len(img_masks)},
                                      ensure_ascii=False) + '\n')
                fout.flush()
                print('   ❌ 掩码缺失', flush=True)
                continue

            # 3) 把 track id 贴到图像掩码上
            assigned = defaultdict(list)     # id -> [(frame_i, img_entry)]
            for tid, frames in track_masks.items():
                for fi, mv in frames.items():
                    if fi not in img_masks:
                        continue
                    best, best_ov = None, MATCH_IOU
                    for ent in img_masks[fi]:
                        ov = iou2(mv, ent[0])
                        if ov > best_ov:
                            best, best_ov = ent, ov
                    if best is not None:
                        assigned[tid].append((fi, best))

            # 4) 每个 track 的 3D 框
            tid_boxes = {}
            for tid, lst in assigned.items():
                pts = np.concatenate([e[3] for _, e in lst], axis=0)
                mn, mx = pts.min(axis=0), pts.max(axis=0)
                tid_boxes[tid] = (np.concatenate([(mn + mx) / 2, mx - mn]), len(lst))

            ious = {t: iou3(gt, b[0]) for t, b in tid_boxes.items()}
            best_tid = max(ious, key=ious.get) if ious else -1
            # 上界：只用图像掩码（不分组）
            single_best = 0.0
            for fi, lst in img_masks.items():
                for ent in lst:
                    single_best = max(single_best, iou3(gt, ent[2]))

            rec = {'idx': idx, 'cls': cls,
                   'n_track': len(track_masks), 'n_assigned': len(assigned),
                   'n_boxes': len(tid_boxes),
                   'best_iou': round(float(ious[best_tid]), 4) if ious else 0.0,
                   'best_tracks_frames': tid_boxes[best_tid][1] if best_tid >= 0 else 0,
                   'img_only_best': round(float(single_best), 4),
                   'hit05': bool(ious and ious[best_tid] >= 0.5)}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"   追踪={len(track_masks)} 匹配成功={len(assigned)} 出框={len(tid_boxes)} "
                  f"混合最佳={rec['best_iou']:.3f} | 仅图像掩码最佳={rec['img_only_best']:.3f}", flush=True)
        except Exception as e:
            import traceback
            print(f'[hy] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()

    fout.close()
    print('[hy] DONE', flush=True)


def segment_mask_img(iproc, imodel, img, cls):
    from agent.tools.sub_tools import segment_mask
    return segment_mask(iproc, imodel, img, cls, THRESH)


if __name__ == '__main__':
    main()
