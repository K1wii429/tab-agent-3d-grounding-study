# -*- coding: utf-8 -*-
"""实验 F：跨帧候选投影到同一画布 + VLM 选择

依据（实验 E）：
    好掩码只占 3% 的帧，且没有任何便宜统计量能定位它（所有选帧策略 ≈ 随机 5%）
    => 不选帧，而是把**所有帧**的候选 3D 框投影到同一张画布上，让 VLM 一次看全

流程（每条查询）：
  1. 扫 K 帧，每帧切同类候选 -> 每个候选存 (3D 点, 3D 框, SAM 分数, 来源帧)
  2. 3D 去重（框 IoU>0.5 视为同一候选，保留 SAM 高的）
  3. 选画布帧：使最多候选的 3D 中心能投影进画面
  4. 把所有候选的点投影到画布，画不同颜色 + 编号
  5. 1 次 VLM 调用选编号 -> 该候选 3D 框与 GT 算 IoU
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
OUT = os.environ.get('CF_OUT', '/root/cf/results.jsonl')
IMGDIR = os.environ.get('CF_IMGDIR', '/root/cf/imgs')

K_FRAMES = int(os.environ.get('CF_K', '20'))
THRESH = float(os.environ.get('CF_THRESH', '0.5'))
TOPK = int(os.environ.get('CF_TOPK', '10'))
DEDUP_IOU = float(os.environ.get('CF_DEDUP', '0.5'))

sys.path.insert(0, TAB)
from PIL import Image, ImageDraw  # noqa: E402
import cv2  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask, load_extrinsics  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np  # noqa: E402

COLORS = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 160, 0), (200, 0, 200),
          (0, 200, 200), (255, 255, 0), (150, 80, 255), (255, 120, 120), (120, 255, 180)]

SYS = ("You are a 3D grounding verifier. The image is one scene view. Several candidate objects are "
       "highlighted in DIFFERENT colors and numbered. Candidates were observed from various viewpoints, "
       "so a candidate may look partial; judge by its 3D location and the description, including spatial "
       "relations to other candidates. Output JSON only: {\"pick\": <number>, \"reason\": \"<short>\"}")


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


def project_pts(pts, T_d2w, info):
    """世界点 -> 画布像素 (u,v)，只保留深度>0 与画面内的点"""
    T_w2d = np.linalg.inv(np.asarray(T_d2w, float))
    ph = np.hstack([pts, np.ones((len(pts), 1))])
    pd = (T_w2d @ ph.T).T[:, :3]
    if 'colorToDepthExtrinsics' in info.keys():
        T_c2d = np.asarray(info['colorToDepthExtrinsics'], float).reshape(4, 4)
        T_d2c = np.linalg.inv(T_c2d)
    else:
        T_d2c = np.eye(4)
    pc = (T_d2c @ np.hstack([pd, np.ones((len(pd), 1))]).T).T[:, :3]
    fx, fy = float(info['fx_color']), float(info['fy_color'])
    cx, cy = float(info['mx_color']), float(info['my_color'])
    z = pc[:, 2]
    ok = z > 0.05
    u = pc[:, 0] * fx / np.where(ok, z, 1) + cx
    v = pc[:, 1] * fy / np.where(ok, z, 1) + cy
    W, H = int(info['colorWidth']), int(info['colorHeight'])
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u[ok], v[ok]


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
        return int(d.get('pick', 0)), str(d.get('reason', ''))[:70]
    except Exception:
        m = re.search(r'\b(\d{1,2})\b', out or '')
        return (int(m.group(1)) if m else 0), ''


def main():
    import torch
    from transformers import Sam3Processor, Sam3Model
    from agent.client import Client

    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno = {a['idx']: a for a in json.load(open('/root/anno_250_with_gt.json', encoding='utf-8'))}
    client = Client(os.environ.get('CF_MODEL', 'api:qwen3.5-35b-a3b'))

    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0').eval()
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
            jpgs = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            if not jpgs:
                continue
            step = max(1, len(jpgs) // K_FRAMES)
            picked = jpgs[::step][:K_FRAMES]

            cands = []
            for f in picked:
                try:
                    fp = _frame_points(f, info, DATA, scene)
                    if fp is None:
                        continue
                    pts_w, ui, vi, ch, cw = fp
                    img = Image.open(f).convert('RGB')
                    _, res = segment_mask(proc, model, img, cls, THRESH)
                    ms = res.get('masks') if isinstance(res, dict) else None
                    if ms is None:
                        continue
                    sc = res.get('scores')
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
                        cands.append({'pts': pts, 'box': box, 'sam': s, 'src': f})
                except Exception:
                    continue
            if not cands:
                fout.write(json.dumps({'idx': idx, 'note': 'no_cand'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            # 3D 去重（同一位置只留 SAM 最高的）
            cands.sort(key=lambda c: -c['sam'])
            kept = []
            for c in cands:
                if all(iou3(c['box'], k['box']) < DEDUP_IOU for k in kept):
                    kept.append(c)
                if len(kept) >= TOPK:
                    break
            if len(kept) < 2:
                fout.write(json.dumps({'idx': idx, 'note': 'too_few'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            # 选画布帧：让最多候选可见
            best_f, best_cov, best_proj = None, -1, None
            for f in picked[::max(1, len(picked) // 8)]:
                ext = f.replace('.jpg', '.txt')
                if not os.path.exists(ext):
                    continue
                T = load_extrinsics(ext)
                if hasattr(T, 'cpu'):
                    T = T.cpu().numpy()
                T = np.asarray(T, float)
                if not np.isfinite(T).all():
                    continue
                proj, cov = [], 0
                for c in kept:
                    u, v = project_pts(c['pts'], T, info)
                    proj.append((u, v))
                    if len(u) >= 20:
                        cov += 1
                if cov > best_cov:
                    best_f, best_cov, best_proj = f, cov, proj
            if best_f is None or best_cov < 2:
                fout.write(json.dumps({'idx': idx, 'note': 'no_canvas'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            # 只保留在画布上可见的候选
            vis = [(i, kept[i], best_proj[i]) for i in range(len(kept)) if len(best_proj[i][0]) >= 20]
            if len(vis) < 2:
                fout.write(json.dumps({'idx': idx, 'note': 'few_visible'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            base = Image.open(best_f).convert('RGB')
            over = base.copy()
            dr = ImageDraw.Draw(over)
            for k, (i, c, (u, v)) in enumerate(vis):
                col = COLORS[k % len(COLORS)]
                dr.point(list(zip(u.astype(int), v.astype(int))), fill=col)
                dr.rectangle([int(u.min()), int(v.min()), int(u.max()), int(v.max())], outline=col, width=3)
            img = Image.blend(base, over, 0.55)
            d2 = ImageDraw.Draw(img)
            for k, (i, c, (u, v)) in enumerate(vis):
                tx, ty = float(u.mean()), float(np.percentile(v, 5))
                d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
                d2.text((tx - 10, ty - 12), str(k + 1), fill=(255, 255, 0))
            gpath = os.path.join(IMGDIR, f'q{idx:03d}.jpg')
            img.save(gpath, quality=92)

            pick, why = ask(client, gpath, desc)
            pi = pick - 1
            ious = [iou3(gt, c['box']) for _, c, _ in vis]
            pick_iou = ious[pi] if 0 <= pi < len(ious) else 0.0
            oracle = max(ious)
            rec = {'idx': idx, 'cls': cls, 'n_kept': len(kept), 'n_vis': len(vis),
                   'pick': pick, 'pick_iou': round(float(pick_iou), 4),
                   'vis_oracle': round(float(oracle), 4), 'why': why,
                   'hit05': bool(pick_iou >= 0.5)}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[cf] {n}/{len(idx_list)} idx={idx} 去重后={len(kept)} 可见={len(vis)} "
                  f"选={pick} IoU={pick_iou:.3f} (可见池最佳={oracle:.3f})", flush=True)
            try:
                os.remove(gpath)
            except Exception:
                pass
        except Exception as e:
            import traceback
            print(f'[cf] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()

    fout.close()
    print('[cf] DONE', flush=True)


if __name__ == '__main__':
    main()
