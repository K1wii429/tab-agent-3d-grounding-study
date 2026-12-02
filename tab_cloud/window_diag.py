# -*- coding: utf-8 -*-
"""诊断：idx 107 的连续窗口是否拍到了目标？

对两批帧分别用图像模型算掩码 3D IoU：
  A. 均匀采样 24 帧（已知能到 0.608）
  B. 混合脚本选出的连续窗口 20 帧
打印每帧的最佳 IoU，判断窗口选择是否是问题所在。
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
    from agent.tools.sub_tools import segment_mask, load_extrinsics

    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 107
    anno = {a['idx']: a for a in json.load(open('/root/anno_250_with_gt.json', encoding='utf-8'))}
    a = anno[idx]
    scene, oid, gt = a['scene_id'], int(a['object_id']), a['gt_bbox']

    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    cls = labels[oid]
    print(f'idx={idx} scene={scene} cls={cls}', flush=True)

    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0').eval()
    info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
    jpgs = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
    print(f'总帧数 {len(jpgs)}', flush=True)

    def eval_frames(frames, tag):
        best_all, rows = 0.0, []
        for f in frames:
            try:
                fp = _frame_points(f, info, DATA, scene)
                if fp is None:
                    rows.append((os.path.basename(f), -1, 0)); continue
                pts_w, ui, vi, ch, cw = fp
                img = Image.open(f).convert('RGB')
                _, res = segment_mask(proc, model, img, cls, 0.5)
                ms = res.get('masks') if isinstance(res, dict) else None
                if ms is None:
                    rows.append((os.path.basename(f), 0.0, 0)); continue
                bf = 0.0
                for sid in range(len(ms)):
                    m = _mask_to_np(ms[sid])
                    if m is None or m.sum() < 50:
                        continue
                    if m.shape[0] != ch or m.shape[1] != cw:
                        m = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                    sel = m[vi, ui]
                    if sel.sum() < 10:
                        continue
                    pts = pts_w[sel]
                    mn, mx = pts.min(axis=0), pts.max(axis=0)
                    bf = max(bf, iou3(gt, np.concatenate([(mn + mx) / 2, mx - mn])))
                rows.append((os.path.basename(f), bf, len(ms)))
                best_all = max(best_all, bf)
            except Exception:
                continue
        print(f'\n=== {tag}：{len(frames)} 帧，最佳 {best_all:.3f} ===', flush=True)
        for name, v, nm in rows:
            flag = ' ***' if v >= 0.3 else ''
            print(f'  {name}  IoU={v:.3f}  掩码数={nm}{flag}', flush=True)
        return best_all

    step = max(1, len(jpgs) // 24)
    eval_frames(jpgs[::step][:24], 'A 均匀采样 24 帧')

    # B：混合脚本的窗口（以"最近"帧为中心）
    gt_c = np.asarray(gt[:3], float)
    best_i, best_area = 0, -1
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
            pc = np.linalg.inv(T) @ np.array([gt_c[0], gt_c[1], gt_c[2], 1.0])
            z = pc[2]
            if z <= 0.1:
                continue
            u = pc[0] * float(info['fx_color']) / z + float(info['mx_color'])
            v = pc[1] * float(info['fy_color']) / z + float(info['my_color'])
            if not (0 <= u < int(info['colorWidth']) and 0 <= v < int(info['colorHeight'])):
                continue
            if 1.0 / z > best_area:
                best_area, best_i = 1.0 / z, i
        except Exception:
            continue
    lo = max(0, best_i - 10)
    print(f'\n窗口中心帧={best_i}（按 1/z 最大选取），窗口=[{lo},{lo+20})', flush=True)
    eval_frames(jpgs[lo:lo + 20], 'B 连续窗口 20 帧')


if __name__ == '__main__':
    main()
