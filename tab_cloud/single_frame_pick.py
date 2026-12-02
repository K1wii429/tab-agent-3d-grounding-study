# -*- coding: utf-8 -*-
"""实验 D：单帧 SAM3 候选 vs GT 实例候选（同一呈现方式、同一提示）

目的：定位 3.7% -> 37.5% 的差距来源
  * 若 SAM3 单帧候选也能到 ~37%：差距来自"只看 2 帧/呈现方式"，修复成本低
  * 若仍很低：差距来自掩码质量，需要多帧整合

做法：
  1. 扫 K 帧，选**同类掩码数最多**的那一帧（候选最全）
  2. 该帧全部同类 SAM3 掩码：整帧标注（不同颜色 + 编号）
  3. 1 次 VLM 调用选一个
  4. 指标：选中掩码的 3D IoU 是否 >=0.5；以及该帧内最佳掩码的 IoU（上界）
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
OUT = os.environ.get('SD_OUT', '/root/sd/results.jsonl')
IMGDIR = os.environ.get('SD_IMGDIR', '/root/sd/imgs')

K_FRAMES = int(os.environ.get('SD_K', '16'))
THRESH = float(os.environ.get('SD_THRESH', '0.5'))

sys.path.insert(0, TAB)
from PIL import Image, ImageDraw  # noqa: E402
import cv2  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np  # noqa: E402

COLORS = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 160, 0), (200, 0, 200),
          (0, 200, 200), (255, 255, 0), (150, 80, 255), (255, 100, 100), (100, 255, 150)]

SYS = ("You are a 3D grounding verifier. The image is a single scene view with several candidate objects "
       "highlighted in DIFFERENT colors, each labeled with a number. Use the description, including any "
       "spatial relations, to decide which numbered object it refers to. "
       "Output JSON only: {\"pick\": <number>, \"reason\": \"<short>\"}")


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


def true_class(scene, oid):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[oid] if 0 <= oid < len(labels) else None


def ask(client, img_path, desc):
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': SYS}]},
        {'role': 'user', 'content': [{'type': 'image', 'image': img_path},
                                     {'type': 'text', 'text': f'Description: "{desc}"\n\nReturn the JSON only.'}]},
    ]
    out = client.response(msgs)
    try:
        m = re.search(r'\{.*\}', out, re.S)
        d = json.loads(m.group(0)) if m else {}
        return int(d.get('pick', 0)), str(d.get('reason', ''))[:60]
    except Exception:
        m = re.search(r'\b(\d{1,2})\b', out or '')
        return (int(m.group(1)) if m else 0), ''


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    import torch
    from transformers import Sam3Processor, Sam3Model
    from agent.client import Client
    client = Client(os.environ.get('SD_MODEL', 'api:qwen3.5-35b-a3b'))
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()
    print(f'[sd] 单帧 SAM3 候选 vs GT 候选，K={K_FRAMES}', flush=True)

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

            best = None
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
                    items = []
                    for sid in range(len(masks)):
                        m = _mask_to_np(masks[sid])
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
                        items.append({'m': m, 'u': ui[sel], 'v': vi[sel], 'box': box})
                    if len(items) < 2:
                        continue
                    if best is None or len(items) > len(best['items']):
                        best = {'f': f, 'items': items}
                except Exception:
                    continue
            if best is None:
                fout.write(json.dumps({'idx': idx, 'note': 'no_frame'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            items = best['items'][:10]
            ious = [iou3(gt, it['box']) for it in items]
            best_iou = max(ious)

            base = Image.open(best['f']).convert('RGB')
            over = base.copy()
            dr = ImageDraw.Draw(over)
            for i, it in enumerate(items):
                c = COLORS[i % len(COLORS)]
                for du in (-1, 0, 1):
                    for dv in (-1, 0, 1):
                        dr.point(list(zip((it['u'] + du).astype(int), (it['v'] + dv).astype(int))), fill=c)
            img = Image.blend(base, over, 0.55)
            d2 = ImageDraw.Draw(img)
            for i, it in enumerate(items):
                tx, ty = float(it['u'].mean()), float(np.percentile(it['v'], 5))
                d2.rectangle([tx - 15, ty - 15, tx + 15, ty + 15], fill=(0, 0, 0))
                d2.text((tx - 9, ty - 11), str(i + 1), fill=(255, 255, 0))
            gpath = os.path.join(IMGDIR, f'q{idx:03d}.jpg')
            img.save(gpath, quality=92)

            pick, why = ask(client, gpath, desc)
            pi = pick - 1
            pick_iou = ious[pi] if 0 <= pi < len(ious) else 0.0
            rec = {'idx': idx, 'cls': cls, 'n_cand': len(items), 'pick': pick,
                   'pick_iou': round(float(pick_iou), 4), 'best_iou': round(float(best_iou), 4),
                   'hit05': bool(pick_iou >= 0.5), 'oracle05': bool(best_iou >= 0.5), 'why': why}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[sd] {n}/{len(idx_list)} idx={idx} 候选={len(items)} 选={pick} "
                  f"IoU={pick_iou:.3f} 帧内最佳={best_iou:.3f}", flush=True)
            try:
                os.remove(gpath)
            except Exception:
                pass
        except Exception as e:
            import traceback
            print(f'[sd] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[sd] DONE', flush=True)


if __name__ == '__main__':
    main()
