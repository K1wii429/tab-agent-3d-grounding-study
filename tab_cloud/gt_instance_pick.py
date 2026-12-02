# -*- coding: utf-8 -*-
"""实验 B：给定「完美实例候选」，VLM 能不能选对？

目的：区分两个假设
  H1 瓶颈在候选质量（掩码碎/不全）      -> 完美实例下选择应该很准
  H2 瓶颈在 VLM 的语义区分能力          -> 完美实例下仍然选不准

做法（不需要 SAM3，纯几何 + 1 次 VLM 调用/条）：
  1. 读场景 ply + segs + aggregation -> 每个 GT 实例的 3D 点集（已对齐）
  2. 候选集 = 与目标**同类别**的所有实例（这才是真正的歧义来源）
  3. 选一帧能把所有候选都拍进去的视角
  4. 每个候选：把它的 3D 点投到该帧 -> 画高亮 + 框 + 序号 -> 裁图
  5. 拼成网格，1 次 VLM 调用选序号
  6. 统计：选中 GT 的比例（这就是 "完美候选下的选择准确率"）

如果这个准确率很高（>70%），说明只要把候选做好（Mask3D）就能大幅提升。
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
OUT = os.environ.get('RB_OUT', '/root/rb/results.jsonl')
IMGDIR = os.environ.get('RB_IMGDIR', '/root/rb/grids')
CELL = int(os.environ.get('RB_CELL', '224'))
PAD = float(os.environ.get('RB_PAD', '1.8'))

sys.path.insert(0, TAB)
from PIL import Image, ImageDraw  # noqa: E402
import open3d as o3d  # noqa: E402

SYS = ("You are a 3D grounding verifier. The image is a grid; each cell is a different candidate object, "
       "highlighted (blue points + red box) and numbered. Exactly one cell matches the description best. "
       "Compare all cells before answering. Output JSON only: {\"pick\": <index>, \"reason\": \"<short>\"}")


def load_instances(scene):
    """返回 {objectId: {'label':str, 'pts':Nx3(aligned)}}"""
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs_p = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg_p = os.path.join(DATA, scene, scene + '.aggregation.json')
    pc = o3d.io.read_point_cloud(ply)
    pts = np.asarray(pc.points)
    with open(segs_p) as f:
        seg_indices = np.array(json.load(f)['segIndices'])
    with open(agg_p) as f:
        agg = json.load(f)
    from datasets.scanref import read_axis_alignment, align_axis
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    pts = align_axis(pts, axis)
    out = {}
    for g in agg['segGroups']:
        segs = set(g.get('segments', []))
        m = np.isin(seg_indices, list(segs)) if segs else None
        if m is None or m.sum() < 20:
            continue
        out[int(g['objectId'])] = {'label': str(g.get('label', '')), 'pts': pts[m]}
    return out


def load_cam(scene):
    from agent.tools.diag_candidates import _load_info
    info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
    return info


def project(pts, T_d2w, info):
    """世界点 -> 该帧像素坐标（用 color 内参）"""
    T_w2d = np.linalg.inv(np.asarray(T_d2w, float))
    ph = np.hstack([pts, np.ones((len(pts), 1))])
    pd = (T_w2d @ ph.T).T[:, :3]
    if 'colorToDepthExtrinsics' in info.keys():
        T_c2d = np.asarray(info['colorToDepthExtrinsics'], float).reshape(4, 4)
        T_d2c = np.linalg.inv(T_c2d)
    else:
        T_d2c = np.eye(4)
    pc_ = (T_d2c @ np.hstack([pd, np.ones((len(pd), 1))]).T).T[:, :3]
    fx, fy = float(info['fx_color']), float(info['fy_color'])
    cx, cy = float(info['mx_color']), float(info['my_color'])
    z = pc_[:, 2]
    ok = z > 0.05
    u = pc_[:, 0] * fx / np.where(ok, z, 1) + cx
    v = pc_[:, 1] * fy / np.where(ok, z, 1) + cy
    W, H = int(info['colorWidth']), int(info['colorHeight'])
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u[ok], v[ok], ok.sum()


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
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    from agent.client import Client
    from agent.tools.sub_tools import load_extrinsics
    client = Client(os.environ.get('RB_MODEL', 'api:qwen3.5-35b-a3b'))

    os.makedirs(IMGDIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')
    cache = {}

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, desc = a['scene_id'], int(a['object_id']), a['description']
            cls = a.get('object_name', '')
            if scene not in cache:
                inst = load_instances(scene)
                info = load_cam(scene)
                cache[scene] = (inst, info)
                if len(cache) > 2:
                    cache.pop(next(iter(cache)))
            inst, info = cache[scene]
            if oid not in inst:
                continue
            # 候选 = 同类实例（按标签前缀匹配，宽松）
            key = inst[oid]['label'].lower().split()[0]
            cand_ids = [i for i, v in inst.items() if v['label'].lower().split()[0] == key]
            if len(cand_ids) < 2:
                fout.write(json.dumps({'idx': idx, 'n_cand': len(cand_ids), 'note': 'no_ambiguity'},
                                      ensure_ascii=False) + '\n')
                fout.flush()
                continue
            cand_ids = cand_ids[:8]

            frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            step = max(1, len(frames) // 12)
            best = None
            for f in frames[::step][:12]:
                ext = f.replace('.jpg', '.txt')
                if not os.path.exists(ext):
                    continue
                T = load_extrinsics(ext)
                if hasattr(T, 'cpu'):
                    T = T.cpu().numpy()
                T = np.asarray(T, float)
                if not np.isfinite(T).all():
                    continue
                vis, covers = 0, 0
                projs = {}
                for cid in cand_ids:
                    u, v, nvis = project(inst[cid]['pts'], T, info)
                    projs[cid] = (u, v)
                    if nvis >= 15:
                        vis += 1
                    covers += min(nvis, 500)
                if best is None or (vis, covers) > (best['vis'], best['covers']):
                    best = {'f': f, 'T': T, 'vis': vis, 'covers': covers, 'projs': projs}
            if best is None or best['vis'] < 2:
                continue

            img = Image.open(best['f']).convert('RGB')
            W, H = img.size
            cells = []
            for cid in cand_ids:
                u, v = best['projs'][cid]
                if len(u) < 15:
                    continue
                x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max()
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                half = max(x1 - x0, y1 - y0) * PAD / 2
                half = max(half, 24)
                bx = (int(max(0, cx - half)), int(max(0, cy - half)),
                      int(min(W, cx + half)), int(min(H, cy + half)))
                if bx[2] - bx[0] < 12 or bx[3] - bx[1] < 12:
                    continue
                crop = img.crop(bx).resize((CELL, CELL), Image.BILINEAR)
                arr = np.array(crop).astype(np.float32)
                sx = CELL / (bx[2] - bx[0])
                sy = CELL / (bx[3] - bx[1])
                pu = ((u - bx[0]) * sx).astype(int).clip(0, CELL - 1)
                pv = ((v - bx[1]) * sy).astype(int).clip(0, CELL - 1)
                arr[pv, pu] = arr[pv, pu] * 0.4 + np.array([0, 120, 255]) * 0.6
                c = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
                d = ImageDraw.Draw(c)
                d.rectangle([pu.min(), pv.min(), pu.max(), pv.max()], outline=(255, 0, 0), width=3)
                cells.append((cid, c))
            if len(cells) < 2:
                continue

            cols = min(4, len(cells))
            rows = (len(cells) + cols - 1) // cols
            canvas = Image.new('RGB', (cols * CELL, rows * CELL), (20, 20, 20))
            dr = ImageDraw.Draw(canvas)
            for i, (cid, c) in enumerate(cells):
                r, cc = divmod(i, cols)
                canvas.paste(c, (cc * CELL, r * CELL))
                dr.rectangle([cc * CELL + 3, r * CELL + 3, cc * CELL + 46, r * CELL + 38], fill=(0, 0, 0))
                dr.text((cc * CELL + 10, r * CELL + 8), str(i + 1), fill=(255, 255, 0))
            gpath = os.path.join(IMGDIR, f'q{idx:03d}.jpg')
            canvas.save(gpath, quality=92)

            pick, why = ask(client, gpath, desc)
            gt_pos = [i for i, (cid, _) in enumerate(cells) if cid == oid]
            ok = bool(gt_pos) and (1 <= pick <= len(cells)) and (pick - 1 == gt_pos[0])

            rec = {'idx': idx, 'cls': cls, 'n_cand': len(cells), 'pick': pick,
                   'gt_pos': (gt_pos[0] + 1) if gt_pos else -1, 'ok': ok, 'why': why}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[rb] {n}/{len(idx_list)} idx={idx} 候选={len(cells)} 选={pick} "
                  f"GT在={rec['gt_pos']} {'✅' if ok else '❌'}", flush=True)
            try:
                os.remove(gpath)
            except Exception:
                pass
        except Exception as e:
            import traceback
            print(f'[rb] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[rb] DONE', flush=True)


if __name__ == '__main__':
    main()
