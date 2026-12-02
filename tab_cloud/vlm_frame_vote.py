# -*- coding: utf-8 -*-
"""每帧 VLM 选 ID + 跨帧 3D 投票（复用仓库原有 vlm_identify_id，保留整帧上下文）

为什么：网格裁图丢失上下文 -> VLM 靠外观选到别的同类物体（实测 5/5 IoU=0）。
本方案改成：对每个候选帧，用**整帧标注图**让 VLM 选 ID（原机制），
再把「各帧选中的物体」按 3D 位置投票 —— 语义由 VLM 负责，稳定性由投票负责。

成本：每条 F 次 VLM 调用（F=8），54 条约 432 次 ≈ ¥5
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
SAM_PATH = os.environ.get('SAM_PATH', '/root/autodl-tmp/models/sam3')
OUT = os.environ.get('FV_OUT', '/root/vp/frame_vote.jsonl')
IMGDIR = os.environ.get('FV_IMGDIR', '/root/vp/frames')
BASELINE = os.environ.get('FV_BASE', '/root/autodl-tmp/results_full250/results.jsonl')

K_FRAMES = int(os.environ.get('FV_K', '24'))
F_TOP = int(os.environ.get('FV_F', '8'))
THRESH = float(os.environ.get('FV_THRESH', '0.5'))

sys.path.insert(0, TAB)
import cv2  # noqa: E402
from PIL import Image  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import (segment_mask, get_image_with_segment_and_marker,  # noqa: E402
                                   vlm_identify_id)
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


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}
    base = {}
    if os.path.exists(BASELINE):
        for line in open(BASELINE, encoding='utf-8'):
            if line.strip():
                r = json.loads(line)
                base[r['idx']] = r['iou']

    import torch
    from transformers import Sam3Processor, Sam3Model
    from agent.client import Client
    client = Client(os.environ.get('FV_MODEL', 'api:qwen3.5-35b-a3b'))
    print(f'[fv] 就绪 K={K_FRAMES} F={F_TOP}', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(IMGDIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, gt, desc = a['scene_id'], int(a['object_id']), a['gt_bbox'], a['description']
            cls = true_class(scene, oid)
            if not cls:
                continue
            info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
            frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            if not frames:
                continue
            step = max(1, len(frames) // K_FRAMES)
            picked = frames[::step][:K_FRAMES]

            # 每帧：SAM3 -> 候选 + 该帧最高 SAM 分
            per_frame = []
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
                    boxes = []
                    for sid in range(len(masks)):
                        m = _mask_to_np(masks[sid])
                        if m is None or m.sum() == 0:
                            boxes.append(None)
                            continue
                        if m.shape[0] != ch or m.shape[1] != cw:
                            m = cv2.resize(m.astype(np.uint8), (cw, ch),
                                           interpolation=cv2.INTER_NEAREST) > 0
                        pts = pts_w[m[vi, ui]]
                        if pts.shape[0] < 10:
                            boxes.append(None)
                            continue
                        mn, mx = pts.min(axis=0), pts.max(axis=0)
                        boxes.append(np.concatenate([(mn + mx) / 2, mx - mn]))
                    try:
                        top_sam = float(max(scores)) if scores is not None and len(scores) else 0.5
                    except Exception:
                        top_sam = 0.5
                    per_frame.append({'f': f, 'boxes': boxes, 'top_sam': top_sam})
                except Exception:
                    continue
            if not per_frame:
                fout.write(json.dumps({'idx': idx, 'n': 0}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            all_boxes = [b for pf in per_frame for b in pf['boxes'] if b is not None]
            oracle = max((iou3(gt, b) for b in all_boxes), default=0.0)

            # 选 top-F 帧（按该帧最高 SAM 分）
            per_frame.sort(key=lambda x: -x['top_sam'])
            chosen_frames = per_frame[:F_TOP]

            picks = []
            img = None
            for pf in chosen_frames:
                try:
                    img = Image.open(pf['f']).convert('RGB')
                    _, _, results = get_image_with_segment_and_marker(
                        proc, model, img, cls, threshold=THRESH, draw_mask=False, draw_id=True)
                    ip = os.path.join(IMGDIR, f'q{idx:03d}.png')
                    # 注意：上面函数返回的是 (image_with_mask, image_with_mask_box_id, results)
                    # 这里重新调用以拿到带 ID 的图
                    _, img_id, results = get_image_with_segment_and_marker(
                        proc, model, img, cls, threshold=THRESH, draw_mask=False, draw_id=True)
                    img_id.save(ip)
                    tid = vlm_identify_id(ip, client, desc, {'target_class': cls})
                    if isinstance(tid, int) and 0 <= tid < len(pf['boxes']) and pf['boxes'][tid] is not None:
                        picks.append((pf['boxes'][tid], tid))
                    try:
                        os.remove(ip)
                    except Exception:
                        pass
                except Exception as e:
                    print(f'[fv] idx={idx} 帧失败 {e}', flush=True)

            # 跨帧 3D 投票：按 IoU>0.3 分组，取票数最多的组，框取中位数
            groups = []
            for b, tid in picks:
                placed = False
                for g in groups:
                    if iou3(g['rep'], b) > 0.3:
                        g['members'].append(b); placed = True; break
                if not placed:
                    groups.append({'rep': b, 'members': [b]})
            if groups:
                best = max(groups, key=lambda g: len(g['members']))
                fused = np.median(np.array(best['members']), axis=0)
                vote_iou = iou3(gt, fused)
                votes = len(best['members'])
            else:
                vote_iou, votes = 0.0, 0

            rec = {'idx': idx, 'cls': cls, 'n_frames': len(per_frame), 'n_pick': len(picks),
                   'base': base.get(idx), 'oracle': round(float(oracle), 4),
                   'vote_iou': round(float(vote_iou), 4), 'votes': votes,
                   'groups': len(groups),
                   'pick_ious': [round(float(iou3(gt, b)), 4) for b, _ in picks]}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[fv] {n}/{len(idx_list)} idx={idx} 帧={len(per_frame)} 选={len(picks)} "
                  f"oracle={oracle:.3f} vote={vote_iou:.3f}(票{votes})", flush=True)
        except Exception as e:
            import traceback
            print(f'[fv] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[fv] DONE', flush=True)


if __name__ == '__main__':
    main()
