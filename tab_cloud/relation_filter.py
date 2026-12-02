# -*- coding: utf-8 -*-
"""显式关系推理原型（离线）：解析锚点+关系 -> 3D 几何验证 -> 筛候选

与已否定方案的区别：
  ✗ 换帧/投票/换模型：让 VLM 在图上"看"关系 —— 实测系统性选错
  ✓ 本方案：把关系**算出来**（几何），VLM 只负责外观确认

流程（每条查询）：
  1. 正则解析描述：目标类别（用数据集标签）+ 锚点类别 + 关系谓词（left/right/near/between/nearest/序数）
  2. 扫 K 帧：SAM3 分别切「目标类别」和「锚点类别」，各自反投影成 3D 框
  3. 对每个候选，在它所在帧的相机坐标系下验证关系谓词
  4. 按满足的关系数排序（tie-break 用 SAM 分数），取 top-1
  5. 与 GT 算 IoU，并与「神谕」「SAM top-1」对比
"""
import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
SAM_PATH = os.environ.get('SAM_PATH', '/root/autodl-tmp/models/sam3')
OUT = os.environ.get('RR_OUT', '/root/rr/results.jsonl')
BASELINE = os.environ.get('RR_BASE', '/root/autodl-tmp/results_full250/results.jsonl')

K_FRAMES = int(os.environ.get('RR_K', '20'))
THRESH = float(os.environ.get('RR_THRESH', '0.5'))
MAX_CAND = int(os.environ.get('RR_MAXCAND', '25'))
NEAR_M = float(os.environ.get('RR_NEAR', '1.6'))
BETWEEN_PERP = float(os.environ.get('RR_PERP', '1.0'))

sys.path.insert(0, TAB)
from PIL import Image  # noqa: E402
import cv2  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask, load_extrinsics  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np  # noqa: E402

# 常用锚点类别（ScanNet 标签词表）
ANCHOR_VOCAB = [
    "table", "desk", "chair", "sofa", "couch", "bed", "cabinet", "shelf", "bookshelf",
    "door", "window", "monitor", "screen", "tv", "lamp", "picture", "mirror", "curtain",
    "counter", "sink", "toilet", "bathtub", "fridge", "refrigerator", "oven", "stove",
    "microwave", "printer", "keyboard", "mouse", "laptop", "phone", "speaker", "clock",
    "plant", "trash", "bin", "box", "bag", "basket", "towel", "pillow", "blanket",
    "whiteboard", "board", "wall", "floor", "ceiling", "storage", "bench", "stool",
]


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


PREP_RX = r'(?:of|near|next to|beside|by|against|under|on|in|behind|front of|between|around|along|with|from|to)'


def parse_relation(desc, target_cls):
    """从描述里抽锚点 + 关系。

    锚点用「介词加权」：紧跟在空间介词后的名词算强锚点（权重 2），
    只出现的算弱锚点（权重 1）；取权重最高的两个。
    """
    d = desc.lower()
    best = {}
    first_pos = {}
    for w in ANCHOR_VOCAB:
        if w == target_cls:
            continue
        for m in re.finditer(r'\b' + w + r's?\b', d):
            pre = d[max(0, m.start() - 18):m.start()]
            strong = bool(re.search(PREP_RX + r'[ a-z]{0,6}$', pre))
            best[w] = max(best.get(w, 0), 2 if strong else 1)
            first_pos.setdefault(w, m.start())
            break
    ordered = sorted(best.items(), key=lambda kv: (-kv[1], first_pos.get(kv[0], 999)))
    anchors = [w for w, _ in ordered[:2]]
    strong = [w for w, sc in ordered if sc == 2]

    rels = []
    if re.search(r'\bleft\b', d):
        rels.append('left')
    if re.search(r'\bright\b', d):
        rels.append('right')
    if re.search(r'\b(behind|back)\b', d):
        rels.append('behind')
    if re.search(r'\b(front|in front)\b', d):
        rels.append('front')
    if re.search(r'\b(near|next to|beside|close to|against)\b', d):
        rels.append('near')
    if re.search(r'\b(closest|nearest)\b', d):
        rels.append('nearest')
    if re.search(r'\bbetween\b', d):
        rels.append('between')

    k = None
    m3 = re.search(r'\b(second|third|fourth|fifth)\b', d)
    if m3:
        k = {'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5}[m3.group(1)]
        if re.search(r'\bright\b', d):
            rels.append('ord_right')
        elif re.search(r'\bleft\b', d):
            rels.append('ord_left')

    return {'anchors': anchors, 'strong': strong,
            'rels': list(dict.fromkeys(rels)), 'k': k}


def cam_axes(extr_path):
    T = load_extrinsics(extr_path)
    if hasattr(T, 'cpu'):
        T = T.cpu().numpy()
    T = np.asarray(T, float)
    R = T[:3, :3]
    return R[:, 0], R[:, 1], R[:, 2]      # right, down, forward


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
    print(f'[rr] SAM3 就绪 K={K_FRAMES} 近距阈值={NEAR_M}m', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')
    stat = Counter()

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, gt, desc = a['scene_id'], int(a['object_id']), a['gt_bbox'], a['description']
            tcls = true_class(scene, oid)
            if not tcls:
                continue
            pr = parse_relation(desc, tcls)
            info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
            frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            if not frames:
                continue
            step = max(1, len(frames) // K_FRAMES)
            picked = frames[::step][:K_FRAMES]

            classes = [tcls] + pr['anchors']
            per_frame = []   # (frame_path, {cls: [box,...]}, {cls:[sam,...]}, right, fwd)
            for f in picked:
                try:
                    img = Image.open(f).convert('RGB')
                    fp = _frame_points(f, info, DATA, scene)
                    if fp is None:
                        continue
                    pts_w, ui, vi, ch, cw = fp
                    entry = {'f': f, 'cls': {}}
                    for c in classes:
                        _, results = segment_mask(proc, model, img, c, THRESH)
                        masks = results.get('masks') if isinstance(results, dict) else None
                        if masks is None or len(masks) == 0:
                            continue
                        scores = results.get('scores')
                        boxes, sams = [], []
                        for sid in range(len(masks)):
                            m = _mask_to_np(masks[sid])
                            if m is None or m.sum() == 0:
                                boxes.append(None); sams.append(0.0); continue
                            if m.shape[0] != ch or m.shape[1] != cw:
                                m = cv2.resize(m.astype(np.uint8), (cw, ch),
                                               interpolation=cv2.INTER_NEAREST) > 0
                            pts = pts_w[m[vi, ui]]
                            if pts.shape[0] < 10:
                                boxes.append(None); sams.append(0.0); continue
                            mn, mx = pts.min(axis=0), pts.max(axis=0)
                            boxes.append(np.concatenate([(mn + mx) / 2, mx - mn]))
                            try:
                                sams.append(float(scores[sid]) if scores is not None and len(scores) > sid else 0.5)
                            except Exception:
                                sams.append(0.5)
                        entry['cls'][c] = (boxes, sams)
                    per_frame.append(entry)
                except Exception:
                    continue
            if not per_frame:
                continue

            cands = []
            for pf in per_frame:
                if tcls not in pf['cls']:
                    continue
                boxes, sams = pf['cls'][tcls]
                ext = pf['f'].replace('.jpg', '.txt')
                if not os.path.exists(ext):
                    continue
                try:
                    right, down, fwd = cam_axes(ext)
                except Exception:
                    continue
                for b, s in zip(boxes, sams):
                    if b is None:
                        continue
                    cands.append({'box': b, 'sam': s, 'f': pf['f'],
                                  'right': right, 'fwd': fwd, 'pf': pf})
            if not cands:
                fout.write(json.dumps({'idx': idx, 'n': 0}, ensure_ascii=False) + '\n')
                fout.flush()
                continue
            cands.sort(key=lambda c: -c['sam'])
            cands = cands[:MAX_CAND]
            ious = [iou3(gt, c['box']) for c in cands]
            oracle = max(ious)

            # 关系验证
            def anchor_centers(c):
                out = []
                pf = c['pf']
                for ac in pr['anchors']:
                    if ac in pf['cls']:
                        for b in pf['cls'][ac][0]:
                            if b is not None:
                                out.append(b[:3])
                return out

            for c in cands:
                ctr = c['box'][:3]
                acs = anchor_centers(c)
                sat = 0.0
                if acs:
                    dists = [float(np.linalg.norm(ctr - a2)) for a2 in acs]
                    if 'left' in pr['rels'] or 'right' in pr['rels']:
                        for a2 in acs:
                            d = float(np.dot(ctr - a2, c['right']))
                            if 'left' in pr['rels'] and d < 0:
                                sat += 1; break
                            if 'right' in pr['rels'] and d > 0:
                                sat += 1; break
                    if 'behind' in pr['rels']:
                        if any(float(np.dot(ctr - a2, c['fwd'])) < 0 for a2 in acs):
                            sat += 1
                    if 'front' in pr['rels']:
                        if any(float(np.dot(ctr - a2, c['fwd'])) > 0 for a2 in acs):
                            sat += 1
                    if 'near' in pr['rels'] or 'nearest' in pr['rels'] or 'between' in pr['rels']:
                        if min(dists) <= NEAR_M:
                            sat += 1
                    if 'between' in pr['rels'] and len(acs) >= 2:
                        a1, a2 = acs[0], acs[1]
                        axis = a2 - a1
                        L = float(np.linalg.norm(axis))
                        if L > 1e-6:
                            t = float(np.dot(ctr - a1, axis)) / (L * L)
                            perp = float(np.linalg.norm((ctr - a1) - t * axis))
                            if 0.0 <= t <= 1.0 and perp <= BETWEEN_PERP:
                                sat += 1.5
                c['sat'] = sat

            # 序数：在满足关系的候选里按相机右轴排序
            if pr['k'] and ('ord_left' in pr['rels'] or 'ord_right' in pr['rels']):
                pool = [c for c in cands if c['sat'] >= 1] or cands
                pool.sort(key=lambda c: float(np.dot(c['box'][:3], c['right'])))
                if 'ord_right' in pr['rels']:
                    pool = pool[::-1]
                k = pr['k']
                if 1 <= k <= len(pool):
                    for c in cands:
                        c['sat'] += 0.5 if c is pool[k - 1] else 0

            # 选择：关系满足最多 -> SAM 分数
            best = max(cands, key=lambda c: (c['sat'], c['sam']))
            pick_iou = iou3(gt, best['box'])
            top_sam = cands[0]
            sam1_iou = iou3(gt, top_sam['box'])

            used = bool(pr['anchors']) and any(c['sat'] > 0 for c in cands)
            stat['parsed' if pr['anchors'] else 'no_anchor'] += 1
            stat['rel_used' if used else 'rel_unused'] += 1
            if pick_iou >= .5:
                stat['pick_0.5'] += 1

            rec = {'idx': idx, 'cls': tcls, 'anchors': pr['anchors'], 'rels': pr['rels'], 'k': pr['k'],
                   'n': len(cands), 'base': base.get(idx), 'oracle': round(float(oracle), 4),
                   'sam1_iou': round(float(sam1_iou), 4), 'rel_iou': round(float(pick_iou), 4),
                   'sat': best['sat'], 'used': used}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[rr] {n}/{len(idx_list)} idx={idx} 锚={pr['anchors']} 关系={pr['rels']} "
                  f"oracle={oracle:.3f} sam1={sam1_iou:.3f} rel={pick_iou:.3f}", flush=True)
        except Exception as e:
            import traceback
            print(f'[rr] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[rr] DONE', flush=True)
    print('[rr] 统计:', dict(stat), flush=True)


if __name__ == '__main__':
    main()
