# -*- coding: utf-8 -*-
"""提示词消融：同一批帧、同一批 SAM3，只改文本提示，看召回差异。

目的：验证「VLM 解析出的长类别名（如 black office chair）是否拖累了 SAM3 召回」。

对每条样本构造三种提示：
  P1 = 原始类别名（ScanNet 标签，如 "chair"）
  P2 = 1 个属性 + 类别（如 "black chair"）
  P3 = 2 个属性 + 类别（如 "black padded chair"，更接近 VLM 的 target_class）

在相同的 N 帧上分别跑，记录每种提示的最佳候选 IoU。
"""
import glob
import json
import os
import re
import sys

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
SAM_PATH = os.environ.get('SAM_PATH', '/root/autodl-tmp/models/sam3')
OUT = os.environ.get('PA_OUT', '/root/prompt_ab/results.jsonl')
N_FRAMES = int(os.environ.get('PA_FRAMES', '25'))
THRESH = float(os.environ.get('PA_THRESH', '0.5'))

sys.path.insert(0, TAB)
from PIL import Image  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np, _iou_3d  # noqa: E402

ATTRS = ("black", "white", "gray", "grey", "brown", "blue", "red", "green", "yellow",
         "wooden", "wood", "metal", "metallic", "leather", "glass", "padded",
         "round", "square", "rectangular", "small", "large", "big", "tall", "long", "short")


def true_class(scene, object_id):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[object_id] if 0 <= object_id < len(labels) else None


def build_prompts(label, desc):
    d = desc.lower()
    attrs = [a for a in ATTRS if re.search(r'\b' + a + r'\b', d)]
    seen, uniq = set(), []
    for a in attrs:
        if a not in seen:
            seen.add(a)
            uniq.append(a)
    p1 = label
    p2 = (uniq[0] + ' ' + label) if uniq else label
    p3 = (' '.join(uniq[:2]) + ' ' + label) if len(uniq) >= 2 else p2
    return [p1, p2, p3]


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    import torch
    import cv2
    from transformers import Sam3Processor, Sam3Model
    print('[pa] loading SAM3 ...', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        a = anno[idx]
        scene, oid, gt, desc = a['scene_id'], int(a['object_id']), a['gt_bbox'], a['description']
        try:
            label = true_class(scene, oid)
        except Exception as e:
            print(f'[pa] idx={idx} 类别失败 {e}', flush=True)
            continue
        if not label:
            continue
        prompts = build_prompts(label, desc)
        info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
        frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
        if not frames:
            continue
        step = max(1, len(frames) // N_FRAMES)
        picked = frames[::step][:N_FRAMES]

        best = [0.0, 0.0, 0.0]
        cnt = [0, 0, 0]
        for f in picked:
            try:
                img = Image.open(f).convert('RGB')
                fp = _frame_points(f, info, DATA, scene)
                if fp is None:
                    continue
                pts_w, ui, vi, ch, cw = fp
                for pi, p in enumerate(prompts):
                    try:
                        _, results = segment_mask(proc, model, img, p, THRESH)
                        masks = results.get('masks') if isinstance(results, dict) else None
                        if masks is None or len(masks) == 0:
                            continue
                        cnt[pi] += len(masks)
                        for sid in range(len(masks)):
                            m = _mask_to_np(masks[sid])
                            if m is None or m.sum() == 0:
                                continue
                            if m.shape[0] != ch or m.shape[1] != cw:
                                m = cv2.resize(m.astype(np.uint8), (cw, ch),
                                               interpolation=cv2.INTER_NEAREST) > 0
                            sel = m[vi, ui]
                            pts = pts_w[sel]
                            if pts.shape[0] < 10:
                                continue
                            mn, mx = pts.min(axis=0), pts.max(axis=0)
                            box = list((mn + mx) / 2.0) + list(mx - mn)
                            v = _iou_3d(gt, box)
                            if v > best[pi]:
                                best[pi] = v
                    except Exception as e:
                        print(f'[pa] {p!r} 异常 {e}', flush=True)
            except Exception as e:
                print(f'[pa] 帧 {os.path.basename(f)} 异常 {e}', flush=True)

        rec = {'idx': idx, 'class': label, 'prompts': prompts,
               'best': [round(x, 4) for x in best], 'n_masks': cnt, 'n_frames': len(picked)}
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fout.flush()
        print(f"[pa] {n}/{len(idx_list)} idx={idx} {' | '.join(prompts)} -> "
              f"{best[0]:.3f} / {best[1]:.3f} / {best[2]:.3f}", flush=True)

    fout.close()
    print('[pa] DONE', flush=True)


if __name__ == '__main__':
    main()
