# -*- coding: utf-8 -*-
"""实验 C：候选质量的敏感度曲线（替代 Mask3D 安装）

问题：既然"完美实例"下 VLM 选对率 37.5%，那么实例**不完美**时会掉多少？
      这决定值不值得为 3D 实例分割投入。

做法：对 GT 实例做三档降质，模拟不同水平的实例分割器：
  L0 完美      : 原始 GT 点
  L1 良好(80%) : 随机丢 20% 点 + 混入 10% 邻近同类实例的点
  L2 中等(60%) : 丢 40% 点 + 混入 20%
  L3 粗糙(40%) : 丢 60% 点 + 混入 30%（接近我们逐帧 SAM3 的实际水平）

每档都用**整帧+全部同类候选**标注（与 B2 一致），VLM 选一次，统计准确率。
"""
import glob
import json
import os
import re
import sys

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/scannet-frames')
OUT = os.environ.get('RD_OUT', '/root/rb/results_degrade.jsonl')
IMGDIR = os.environ.get('RD_IMGDIR', '/root/rb/degrade')

sys.path.insert(0, TAB)
import open3d as o3d  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

SYS = ("You are a 3D grounding verifier. The image is a single scene view with several candidate objects "
       "highlighted in DIFFERENT colors, each labeled with a number. Use the description, including any "
       "spatial relations, to decide which numbered object it refers to. "
       "Output JSON only: {\"pick\": <number>, \"reason\": \"<short>\"}")

COLORS = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 160, 0), (200, 0, 200),
          (0, 200, 200), (255, 255, 0), (150, 80, 255)]
LEVELS = [(0.0, 0.0), (0.2, 0.1), (0.4, 0.2), (0.6, 0.3)]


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
    from datasets.scanref import read_axis_alignment, align_axis
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    pts = align_axis(pts, axis)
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


def degrade(pts, pool, drop, mix, rng):
    """丢一部分点，再从邻近同类实例混入一部分点"""
    idx = rng.permutation(len(pts))
    keep = idx[:max(20, int(len(pts) * (1 - drop)))]
    out = [pts[keep]]
    if mix > 0 and pool is not None and len(pool) > 0:
        m = rng.permutation(len(pool))[:max(1, int(len(pts) * mix))]
        out.append(pool[m])
    return np.concatenate(out, axis=0)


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
        return int(d.get('pick', 0))
    except Exception:
        m = re.search(r'\b(\d{1,2})\b', out or '')
        return (int(m.group(1)) if m else 0)


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    from agent.client import Client
    from agent.tools.sub_tools import load_extrinsics
    client = Client(os.environ.get('RD_MODEL', 'api:qwen3.5-35b-a3b'))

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
            cand_ids = [i for i, v in inst.items() if v['label'].lower().split()[0] == key][:6]
            if len(cand_ids) < 2 or oid not in cand_ids:
                continue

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
                projs, vis = {}, 0
                for cid in cand_ids:
                    u, v = project(inst[cid]['pts'], T, info)
                    projs[cid] = (u, v)
                    if len(u) >= 30:
                        vis += 1
                if best is None or vis > best['vis']:
                    best = {'f': f, 'T': T, 'projs': projs, 'vis': vis}
            if best is None or best['vis'] < len(cand_ids):
                continue        # 要求所有候选都可见

            base = Image.open(best['f']).convert('RGB')
            rng = np.random.RandomState(idx * 7 + 1)

            for li, (drop, mix) in enumerate(LEVELS):
                over = base.copy()
                dr = ImageDraw.Draw(over)
                order = []
                for cid in cand_ids:
                    pts = inst[cid]['pts']
                    others = np.concatenate([inst[o]['pts'] for o in cand_ids if o != cid]) \
                        if mix > 0 else None
                    pts_d = degrade(pts, others, drop, mix, rng)
                    u, v = project(pts_d, best['T'], info)
                    if len(u) < 20:
                        continue
                    order.append(cid)
                    c = COLORS[(len(order) - 1) % len(COLORS)]
                    dr.point(list(zip(u.astype(int), v.astype(int))), fill=c)
                    dr.rectangle([int(u.min()), int(v.min()), int(u.max()), int(v.max())], outline=c, width=3)
                if oid not in order or len(order) < 2:
                    continue
                img = Image.blend(base, over, 0.55)
                d2 = ImageDraw.Draw(img)
                for i, cid in enumerate(order):
                    u, v = best['projs'][cid]
                    if len(u) == 0:
                        continue
                    tx, ty = float(u.mean()), float(np.percentile(v, 5))
                    d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
                    d2.text((tx - 10, ty - 12), str(i + 1), fill=(255, 255, 0))
                gpath = os.path.join(IMGDIR, f'q{idx:03d}_L{li}.jpg')
                img.save(gpath, quality=90)

                pick = ask(client, gpath, desc)
                gt_pos = order.index(oid) + 1
                rec = {'idx': idx, 'level': li, 'drop': drop, 'mix': mix,
                       'n_cand': len(order), 'pick': pick, 'gt_pos': gt_pos,
                       'ok': bool(pick == gt_pos)}
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fout.flush()
                print(f"[rd] {n}/{len(idx_list)} idx={idx} L{li}(丢{int(drop*100)}%/混{int(mix*100)}%) "
                      f"候选={len(order)} 选={pick} GT={gt_pos} {'✅' if rec['ok'] else '❌'}", flush=True)
                try:
                    os.remove(gpath)
                except Exception:
                    pass
        except Exception as e:
            import traceback
            print(f'[rd] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()
    fout.close()
    print('[rd] DONE', flush=True)


if __name__ == '__main__':
    main()
