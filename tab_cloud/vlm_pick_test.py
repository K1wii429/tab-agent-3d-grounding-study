# -*- coding: utf-8 -*-
"""离线测试：VLM 能否在「SAM 前 10 个候选」里选对目标？

流程（每条查询）：
  1. 24 帧 → SAM3（真实类别名）→ 候选（掩码 + 3D 框 + SAM 分数）
  2. 按 SAM 分数取前 10
  3. 每个候选渲染一张"高亮该物体"的图，问 VLM：它符不符合描述？给 0-100 分
  4. 取最高分候选 → 与 GT 算 IoU；同时记录神谕 IoU 与"最佳者在 VLM 排名里的位置"

成本：54 条 × 10 次调用 ≈ 540 次，约 ¥5-8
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
OUT = os.environ.get('VP_OUT', '/root/vp/results.jsonl')
IMGDIR = os.environ.get('VP_IMGDIR', '/root/vp/imgs')
BASELINE = os.environ.get('VP_BASE', '/root/autodl-tmp/results_full250/results.jsonl')

K_FRAMES = int(os.environ.get('VP_K', '24'))
THRESH = float(os.environ.get('VP_THRESH', '0.5'))
TOPN = int(os.environ.get('VP_TOPN', '10'))

sys.path.insert(0, TAB)
from PIL import Image, ImageDraw  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np  # noqa: E402

SYS = ("You are a careful 3D grounding verifier. "
       "The image shows exactly ONE highlighted object (blue mask overlay + red box). "
       "Judge whether it matches the description: category, attributes, and spatial relations. "
       "Be strict. Output JSON only: {\"score\": <0-100>, \"reason\": \"<short>\"}")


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


def render(frame_path, mask_u8, out_path):
    img = Image.open(frame_path).convert('RGB')
    arr = np.array(img).astype(np.float32)
    if mask_u8.shape != arr.shape[:2]:
        m = np.array(Image.fromarray(mask_u8).resize((arr.shape[1], arr.shape[0]), Image.NEAREST)) > 0
    else:
        m = mask_u8 > 0
    color = np.array([0, 120, 255], dtype=np.float32)
    arr[m] = arr[m] * 0.45 + color * 0.55
    im = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return False
    d = ImageDraw.Draw(im)
    d.rectangle([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], outline=(255, 0, 0), width=5)
    im.save(out_path, quality=95)
    return True


def ask(client, img_path, desc):
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': SYS}]},
        {'role': 'user', 'content': [
            {'type': 'image', 'image': img_path},
            {'type': 'text', 'text': f'Description: "{desc}"\n\nReturn the JSON only.'},
        ]},
    ]
    out = client.response(msgs)
    try:
        m = re.search(r'\{.*\}', out, re.S)
        d = json.loads(m.group(0)) if m else {}
        s = float(d.get('score', 0))
        return max(0.0, min(100.0, s)), str(d.get('reason', ''))[:80]
    except Exception:
        m = re.search(r'\b(\d{1,3})\b', out or '')
        return (float(m.group(1)) if m else 0.0), (out or '')[:60]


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
    import cv2
    from transformers import Sam3Processor, Sam3Model
    from agent.client import Client
    client = Client(os.environ.get('VP_MODEL', 'api:qwen3.5-35b-a3b'))
    print(f'[vp] SAM3 + VLM 就绪，K={K_FRAMES} TOPN={TOPN}', flush=True)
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
                        cands.append({'f': f, 'mask': m, 'box': box, 'sam': sam})
                except Exception:
                    continue
            if not cands:
                fout.write(json.dumps({'idx': idx, 'n': 0, 'base': base.get(idx)}, ensure_ascii=False) + '\n')
                fout.flush()
                print(f'[vp] {n}/{len(idx_list)} idx={idx} 无候选', flush=True)
                continue

            cands.sort(key=lambda c: -c['sam'])
            top = cands[:TOPN]
            ious = [iou3(gt, c['box']) for c in top]
            oracle = max(ious)

            scored = []
            for ci, c in enumerate(top):
                p = os.path.join(IMGDIR, f'q{idx:03d}_{ci}.jpg')
                if not render(c['f'], (c['mask'].astype(np.uint8) * 255), p):
                    scored.append((0.0, ci, ''))
                    continue
                s, why = ask(client, p, desc)
                scored.append((s, ci, why))
                try:
                    os.remove(p)
                except Exception:
                    pass

            order = sorted(range(len(top)), key=lambda i: -scored[i][0])
            pick = order[0]
            best_ci = int(np.argmax(ious))
            rank_best = int(order.index(best_ci))

            rec = {'idx': idx, 'cls': cls, 'n': len(cands), 'n_top': len(top),
                   'base': base.get(idx), 'oracle_top10': round(float(oracle), 4),
                   'vlm_pick_iou': round(float(ious[pick]), 4),
                   'rank_of_best_by_vlm': rank_best,
                   'vlm_scores': [round(s[0], 1) for s in scored],
                   'top_ious': [round(float(x), 4) for x in ious]}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[vp] {n}/{len(idx_list)} idx={idx} n={len(cands)} oracle={oracle:.3f} "
                  f"vlm_pick={ious[pick]:.3f} (最佳者VLM排名={rank_best})", flush=True)
        except Exception as e:
            import traceback
            print(f'[vp] idx={idx} 异常跳过: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[vp] DONE', flush=True)


if __name__ == '__main__':
    main()
