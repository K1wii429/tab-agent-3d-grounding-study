# -*- coding: utf-8 -*-
"""实验 B2（修正版）：整帧标注 + 完美 GT 实例，VLM 能否选对？

修正 B1 的两个缺陷：
  1. B1 把每个候选裁成小图拼网格 -> **删掉了相对位置信息**，而描述几乎都是关系型的
  2. B1 有 5/11 条 GT 没被渲染进去（投影失败），被冤枉算成选错

B2 做法：
  * 选一帧，把**所有同类 GT 实例**同时画在同一张图上（不同颜色 + 编号）
  * 保留整帧上下文，VLM 能直接看到"谁在谁右边/旁边"
  * 只统计 GT 确实被渲染进图的样本
  * 1 次 VLM 调用/条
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
OUT = os.environ.get('RC_OUT', '/root/rb/results_full_v2.jsonl')
IMGDIR = os.environ.get('RC_IMGDIR', '/root/rb/full_v2')

sys.path.insert(0, TAB)
import open3d as o3d  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

SYS = ("You are a 3D grounding verifier. The image is a single scene view with several candidate objects "
       "highlighted in DIFFERENT colors, each labeled with a number. Use the description, including any "
       "spatial relations between candidates, to decide which numbered object it refers to. "
       "Output JSON only: {\"pick\": <number>, \"reason\": \"<short>\"}")

COLORS = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 160, 0), (200, 0, 200),
          (0, 200, 200), (255, 255, 0), (150, 80, 255)]


def load_instances(scene):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs_p = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg_p = os.path.join(DATA, scene, scene + '.aggregation.json')
    pc = o3d.io.read_point_cloud(ply)
    pts = np.asarray(pc.points)
    with open(segs_p) as f:
        seg_indices = np.array(json.load(f)['segIndices'])
    with open(agg_p) as f:
        agg = json.load(f)
    # 保持未对齐世界系，与 ScanNet 相机外参 T_d2w 坐标系一致（修复此前误用 align_axis 导致的投影偏移）
    out = {}
    for g in agg['segGroups']:
        segs = set(g.get('segments', []))
        if not segs:
            continue
        m = np.isin(seg_indices, list(segs))
        if m.sum() < 20:
            continue
        out[int(g['objectId'])] = {'label': str(g.get('label', '')), 'pts': pts[m]}
    return out


def load_cam(scene):
    from agent.tools.diag_candidates import _load_info
    return _load_info(os.path.join(DATA, scene, scene + '.txt'))


def project(pts, T_d2w, info):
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
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    from agent.client import Client
    from agent.tools.sub_tools import load_extrinsics
    client = Client(os.environ.get('RC_MODEL', 'api:qwen3.5-35b-a3b'))

    os.makedirs(IMGDIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')
    cache = {}

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, desc = a['scene_id'], int(a['object_id']), a['description']
            if scene not in cache:
                cache.clear()
                cache[scene] = (load_instances(scene), load_cam(scene))
            inst, info = cache[scene]
            if oid not in inst:
                continue
            key = inst[oid]['label'].lower().split()[0]
            siblings = [i for i, v in inst.items() if i != oid and v['label'].lower().split()[0] == key]
            cand_ids = sorted([oid] + siblings[:7])
            if len(cand_ids) < 2:
                fout.write(json.dumps({'idx': idx, 'skip': 'single_instance'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            step = max(1, len(frames) // 24)
            best = None
            for f in frames[::step][:24]:
                ext = f.replace('.jpg', '.txt')
                if not os.path.exists(ext):
                    continue
                T = load_extrinsics(ext)
                if hasattr(T, 'cpu'):
                    T = T.cpu().numpy()
                T = np.asarray(T, float)
                if not np.isfinite(T).all():
                    continue
                projs, vis = {}, 0
                tot = 0
                for cid in cand_ids:
                    u, v = project(inst[cid]['pts'], T, info)
                    projs[cid] = (u, v)
                    if len(u) >= 30:
                        vis += 1
                    tot += min(len(u), 400)
                gt_vis = 1 if len(projs[oid][0]) >= 30 else 0
                if not gt_vis:
                    continue
                if best is None or (vis, tot) > (best['vis'], best['tot']):
                    best = {'f': f, 'projs': projs, 'vis': vis, 'tot': tot}
            if best is None or best['vis'] < 2:
                fout.write(json.dumps({'idx': idx, 'skip': 'gt_not_rendered'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            base = Image.open(best['f']).convert('RGB')
            W, H = base.size
            over = base.copy()
            dr = ImageDraw.Draw(over)
            drawn, order = {}, []
            for cid in cand_ids:
                u, v = best['projs'][cid]
                if len(u) < 30:
                    continue
                order.append(cid)
                c = COLORS[(len(order) - 1) % len(COLORS)]
                for du in range(-1, 2):
                    for dv in range(-1, 2):
                        dr.point(list(zip((u + du).astype(int), (v + dv).astype(int))), fill=c)
                dr.rectangle([int(u.min()), int(v.min()), int(u.max()), int(v.max())], outline=c, width=3)
                drawn[cid] = c
            if len(order) < 2 or oid not in order:
                fout.write(json.dumps({'idx': idx, 'skip': 'gt_not_rendered'} , ensure_ascii=False) + '\n')
                fout.flush()
                continue

            img = Image.blend(base, over, 0.55)
            d2 = ImageDraw.Draw(img)
            for i, cid in enumerate(order):
                u, v = best['projs'][cid]
                tx, ty = float(u.mean()), float(np.percentile(v, 5))
                d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
                d2.text((tx - 10, ty - 12), str(i + 1), fill=(255, 255, 0))
            gpath = os.path.join(IMGDIR, f'q{idx:03d}.jpg')
            img.save(gpath, quality=92)

            pick, why = ask(client, gpath, desc)
            gt_pos = order.index(oid) + 1
            ok = (pick == gt_pos)
            rec = {'idx': idx, 'cls': inst[oid]['label'], 'anno_cls': a.get('object_name', ''),
                   'frame': os.path.basename(best['f']), 'n_cand': len(order),
                   'random_p': round(1.0 / len(order), 4),
                   'pick': pick, 'gt_pos': gt_pos, 'ok': bool(ok), 'why': why}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[rc] {n}/{len(idx_list)} idx={idx} 候选={len(order)} 选={pick} GT={gt_pos} "
                  f"{'✅' if ok else '❌'}", flush=True)
            try:
                os.remove(gpath)
            except Exception:
                pass
        except Exception as e:
            import traceback
            print(f'[rc] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[rc] DONE', flush=True)


if __name__ == '__main__':
    main()
