# -*- coding: utf-8 -*-
"""实验 E：掩码统计能否预测"哪一帧有好掩码"？

动机（来自 idx 107 的观察）：
    杂乱视角 -> SAM3 输出 20+ 个碎片掩码，最佳 IoU 0.000
    干净视角 -> 只输出 4~5 个完整掩码，最佳 IoU 0.608
    => 掩码数量/面积/SAM 分数可能是"视角质量"的免费信号

做法：对 54 条零分样本，扫 24 帧，逐帧记录
    n_mask, max_area, mean_area, max_sam, mean_sam, 最佳 IoU
然后离线分析：用每种统计量给帧排序，看选出的那一帧能拿到多少 IoU。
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
OUT = os.environ.get('FE_OUT', '/root/fe/frames.jsonl')

K_FRAMES = int(os.environ.get('FE_K', '24'))
THRESH = float(os.environ.get('FE_THRESH', '0.5'))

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


def main():
    import torch
    import cv2
    from PIL import Image
    from transformers import Sam3Processor, Sam3Model
    from datasets.scanref import load_bboxes, read_axis_alignment
    from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np
    from agent.tools.sub_tools import segment_mask

    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno = {a['idx']: a for a in json.load(open('/root/anno_250_with_gt.json', encoding='utf-8'))}

    def true_class(scene, oid):
        ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
        segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
        agg = os.path.join(DATA, scene, scene + '.aggregation.json')
        axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
        labels, _ = load_bboxes(ply, segs, agg, axis)
        return labels[oid] if 0 <= oid < len(labels) else None

    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0').eval()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, gt = a['scene_id'], int(a['object_id']), a['gt_bbox']
            cls = true_class(scene, oid)
            if not cls:
                continue
            info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
            jpgs = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            if not jpgs:
                continue
            step = max(1, len(jpgs) // K_FRAMES)
            picked = jpgs[::step][:K_FRAMES]

            for f in picked:
                try:
                    fp = _frame_points(f, info, DATA, scene)
                    img = Image.open(f).convert('RGB')
                    _, res = segment_mask(proc, model, img, cls, THRESH)
                    ms = res.get('masks') if isinstance(res, dict) else None
                    sc = res.get('scores')
                    if ms is None or len(ms) == 0:
                        continue
                    if fp is None:
                        continue
                    pts_w, ui, vi, ch, cw = fp
                    areas, sams, best_iou = [], [], 0.0
                    for sid in range(len(ms)):
                        m = _mask_to_np(ms[sid])
                        if m is None or m.sum() < 50:
                            continue
                        if m.shape[0] != ch or m.shape[1] != cw:
                            m = cv2.resize(m.astype(np.uint8), (cw, ch),
                                           interpolation=cv2.INTER_NEAREST) > 0
                        areas.append(int(m.sum()))
                        try:
                            sams.append(float(sc[sid]) if sc is not None and len(sc) > sid else 0.5)
                        except Exception:
                            sams.append(0.5)
                        sel = m[vi, ui]
                        if sel.sum() < 10:
                            continue
                        pts = pts_w[sel]
                        mn, mx = pts.min(axis=0), pts.max(axis=0)
                        best_iou = max(best_iou, iou3(gt, np.concatenate([(mn + mx) / 2, mx - mn])))
                    if not areas:
                        continue
                    rec = {'idx': idx, 'frame': os.path.basename(f),
                           'n_mask': len(areas),
                           'max_area': int(max(areas)), 'mean_area': float(np.mean(areas)),
                           'max_sam': float(max(sams)), 'mean_sam': float(np.mean(sams)),
                           'best_iou': round(float(best_iou), 4)}
                    fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    fout.flush()
                except Exception:
                    continue
            print(f'[fe] {n}/{len(idx_list)} idx={idx} 完成', flush=True)
        except Exception as e:
            print(f'[fe] idx={idx} 异常: {e}', flush=True)

    fout.close()
    print('[fe] DONE', flush=True)


if __name__ == '__main__':
    main()
