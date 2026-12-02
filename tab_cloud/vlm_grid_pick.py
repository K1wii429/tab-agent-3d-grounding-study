# -*- coding: utf-8 -*-
"""网格对比选候选：把 SAM 前 N 个候选裁图拼成一张，让 VLM 一次选出目标。

为什么这么做：
  * 绝对打分（每个候选单独问 0-100 分）实测不可判别（全是 0/20）
  * 相对对比（同屏看 10 个）更接近人类判断，且**每条只 1 次 VLM 调用**

流程：24 帧 SAM3 → 按 SAM 分数取前 N → 每个候选按掩码 bbox 裁剪（含上下文）
     → 拼成 2×5 网格并标注序号 → 一次 VLM 调用选序号 → 与 GT 算 IoU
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
OUT = os.environ.get('GP_OUT', '/root/vp/grid_results.jsonl')
IMGDIR = os.environ.get('GP_IMGDIR', '/root/vp/grids')
BASELINE = os.environ.get('GP_BASE', '/root/autodl-tmp/results_full250/results.jsonl')

K_FRAMES = int(os.environ.get('GP_K', '24'))
THRESH = float(os.environ.get('GP_THRESH', '0.5'))
TOPN = int(os.environ.get('GP_TOPN', '10'))
CELL = int(os.environ.get('GP_CELL', '256'))
PAD = float(os.environ.get('GP_PAD', '2.0'))

sys.path.insert(0, TAB)
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np  # noqa: E402

SYS = ("You are a 3D grounding verifier. The image is a grid of candidate crops, "
       "each cell shows ONE candidate object highlighted (blue overlay + red box) and labeled with its index. "
       "Exactly one cell matches the description best. Compare all cells before answering. "
       "Output JSON only: {\"pick\": <index>, \"reason\": \"<short>\"}")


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


def crop_cell(frame_path, mask, cell=CELL, pad=PAD):
    img = Image.open(frame_path).convert('RGB')
    W, H = img.size
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = max(16, x1 - x0), max(16, y1 - y0)
    half = max(w, h) * pad / 2
    box = (int(max(0, cx - half)), int(max(0, cy - half)),
           int(min(W, cx + half)), int(min(H, cy + half)))
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return None
    im = img.crop(box).resize((cell, cell), Image.BILINEAR)
    arr = np.array(im).astype(np.float32)
    m = Image.fromarray((mask * 255).astype(np.uint8)).crop(box).resize((cell, cell), Image.NEAREST)
    mm = np.array(m) > 0
    color = np.array([0, 120, 255], dtype=np.float32)
    arr[mm] = arr[mm] * 0.5 + color * 0.5
    out = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, cell - 1, cell - 1], outline=(255, 255, 255), width=2)
    return out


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
        p = d.get('pick')
        return int(p), str(d.get('reason', ''))[:80], (out or '')[:120]
    except Exception:
        m = re.search(r'\b(\d{1,2})\b', out or '')
        return (int(m.group(1)) if m else -1), '', (out or '')[:120]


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
    client = Client(os.environ.get('GP_MODEL', 'api:qwen3.5-35b-a3b'))
    print(f'[gp] SAM3+VLM 就绪 K={K_FRAMES} TOPN={TOPN} CELL={CELL}', flush=True)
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
                fout.write(json.dumps({'idx': idx, 'n': 0}, ensure_ascii=False) + '\n')
                fout.flush()
                print(f'[gp] {n}/{len(idx_list)} idx={idx} 无候选', flush=True)
                continue

            cands.sort(key=lambda c: -c['sam'])
            top = cands[:TOPN]
            cells = [crop_cell(c['f'], c['mask']) for c in top]
            keep = [i for i, c in enumerate(cells) if c is not None]
            if not keep:
                continue
            top = [top[i] for i in keep]
            cells = [cells[i] for i in keep]
            ious = [iou3(gt, c['box']) for c in top]
            oracle = max(ious)

            cols = 5 if len(cells) > 5 else len(cells)
            rows = (len(cells) + cols - 1) // cols
            canvas = Image.new('RGB', (cols * CELL, rows * CELL), (24, 24, 24))
            draw = ImageDraw.Draw(canvas)
            for i, c in enumerate(cells):
                r, cc = divmod(i, cols)
                canvas.paste(c, (cc * CELL, r * CELL))
                draw.rectangle([cc * CELL + 4, r * CELL + 4, cc * CELL + 52, r * CELL + 44],
                               fill=(0, 0, 0))
                draw.text((cc * CELL + 12, r * CELL + 10), str(i + 1), fill=(255, 255, 0))
            gpath = os.path.join(IMGDIR, f'q{idx:03d}.jpg')
            canvas.save(gpath, quality=92)

            pick, why, raw = ask(client, gpath, desc)
            ok = 1 <= pick <= len(top)
            pi = (pick - 1) if ok else -1
            best_ci = int(np.argmax(ious))
            rec = {'idx': idx, 'cls': cls, 'n': len(cands), 'n_cell': len(top),
                   'base': base.get(idx), 'oracle': round(float(oracle), 4),
                   'pick': pick, 'pick_iou': round(float(ious[pi]), 4) if pi >= 0 else 0.0,
                   'best_ci': best_ci, 'pick_ok': bool(ok and pi == best_ci),
                   'top_ious': [round(float(x), 4) for x in ious], 'why': why, 'raw': raw}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[gp] {n}/{len(idx_list)} idx={idx} n={len(cands)} oracle={oracle:.3f} "
                  f"pick={pick} iou={rec['pick_iou']:.3f}", flush=True)
            try:
                os.remove(gpath)
            except Exception:
                pass
        except Exception as e:
            import traceback
            print(f'[gp] idx={idx} 异常跳过: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[gp] DONE', flush=True)


if __name__ == '__main__':
    main()
