# -*- coding: utf-8 -*-
"""杠杆①验证：给 D 组样本更多帧，SAM3 能否切出目标？

不调用 VLM、不花 API 额度，只跑 SAM3 + 深度反投影。

对每条样本：
  * 用 **GT 的真实类别名**（从场景 aggregation 里取，而不是猜）作为 SAM3 提示
  * 在 N 帧上跑 SAM3，把每个候选掩码反投影成 3D 框，与 GT 算 IoU
  * 记录每条样本的「最佳候选 IoU」以及它在第几帧出现

判读：
  最佳 IoU ≥ 0.5  -> 帧覆盖是有效杠杆（多扫帧就能找到好候选）
  最佳 IoU < 0.25 -> SAM3 本身切不出，多扫帧也没用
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
OUT = os.environ.get('SCAN_OUT', '/root/scan/results.jsonl')
N_FRAMES = int(os.environ.get('SCAN_FRAMES', '25'))
THRESH = float(os.environ.get('SCAN_THRESH', '0.5'))

sys.path.insert(0, TAB)

from PIL import Image  # noqa: E402

from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np, _iou_3d  # noqa: E402


def true_class(scene, object_id):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[object_id] if 0 <= object_id < len(labels) else None


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    import torch
    from transformers import Sam3Processor, Sam3Model
    print('[scan] loading SAM3 ...', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        a = anno[idx]
        scene, oid, gt = a['scene_id'], int(a['object_id']), a['gt_bbox']
        try:
            cls = true_class(scene, oid)
        except Exception as e:
            print(f'[scan] idx={idx} 取类别失败: {e}', flush=True)
            cls = a.get('object_name')
        if not cls:
            print(f'[scan] idx={idx} 无类别，跳过', flush=True)
            continue

        info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
        frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
        if not frames:
            continue
        step = max(1, len(frames) // N_FRAMES)
        picked = frames[::step][:N_FRAMES]

        best, best_frame, best_seg, n_masks_tot = 0.0, None, None, 0
        for f in picked:
            try:
                img = Image.open(f).convert('RGB')
                _, results = segment_mask(proc, model, img, cls, THRESH)
                masks = results.get('masks') if isinstance(results, dict) else None
                if masks is None or len(masks) == 0:
                    continue
                n_masks_tot += len(masks)
                fp = _frame_points(f, info, DATA, scene)
                if fp is None:
                    continue
                pts_w, ui, vi, ch, cw = fp
                for sid in range(len(masks)):
                    m = _mask_to_np(masks[sid])
                    if m is None or m.sum() == 0:
                        continue
                    if m.shape[0] != ch or m.shape[1] != cw:
                        import cv2
                        m = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                    sel = m[vi, ui]
                    p = pts_w[sel]
                    if p.shape[0] < 10:
                        continue
                    mn, mx = p.min(axis=0), p.max(axis=0)
                    box = list((mn + mx) / 2.0) + list(mx - mn)
                    v = _iou_3d(gt, box)
                    if v > best:
                        best, best_frame, best_seg = v, os.path.basename(f), sid
            except Exception as e:
                print(f'[scan] idx={idx} 帧 {os.path.basename(f)} 异常: {e}', flush=True)

        rec = {'idx': idx, 'scene': scene, 'class': cls, 'n_frames': len(picked),
               'n_masks': n_masks_tot, 'best_iou': round(best, 4),
               'best_frame': best_frame, 'best_seg': best_seg}
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fout.flush()
        print(f"[scan] {n}/{len(idx_list)} idx={idx} cls={cls} 帧={len(picked)} "
              f"候选={n_masks_tot} 最佳IoU={best:.3f}", flush=True)

    fout.close()
    print('[scan] DONE', flush=True)


if __name__ == '__main__':
    main()
