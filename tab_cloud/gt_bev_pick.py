# -*- coding: utf-8 -*-
"""实验 B3（EmbodiedBrain 启发的 BEV 视觉 Harness 验证）：
与修正版 B2-v2 严格配对（同 54 条零分样本、同候选顺序、同颜色编号、同模型 temp=0）：
  - 图 1：第一人称最佳整帧（与 B2-v2 完全一致，带颜色掩码 + 框 + 编号 1..N）
  - 图 2：场景点云正交俯视 BEV 图（去天花板 + 真实 RGB 渲染 + 同颜色同编号 1..N
         + 相机位置与朝向箭头 CAM -> + 房间主要地标文字标注）

目的：检验在消除前端分割误差后，引入 BEV 全局俯视表征能否把后端单视角 VLM 的命中率
      从 B2-v2 的 32.7%（随机 31.7%，p=0.494）显著拉升。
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
OUT = os.environ.get('B3_OUT', '/root/rb/results_b3_bev_54.jsonl')
IMGDIR = os.environ.get('B3_IMGDIR', '/root/rb/b3_bev')

sys.path.insert(0, TAB)
import open3d as o3d  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

SYS = (
    "You are a 3D grounding verifier given TWO synchronized views of the SAME indoor room:\n"
    "- Image 1: First-person RGB camera view with candidate objects highlighted in DIFFERENT colors and labeled with numbers 1..N.\n"
    "- Image 2: Top-down Bird's-Eye View (BEV) map of the same room. The SAME candidate numbers 1..N and colors correspond to the exact same 3D objects. "
    "The cyan arrow labeled 'CAM' shows the camera position and viewing direction of Image 1 (so 'left/right' from the camera's perspective is left/right of the cyan arrow). "
    "Small white labels show major room landmarks (e.g., door, window, table, bed).\n"
    "Use BOTH views together to resolve spatial relations, layout, and ordering (e.g., second from the right, next to the table, near the door), "
    "and decide which numbered candidate matches the description.\n"
    "Output JSON only: {\"pick\": <number>, \"reason\": \"<short>\"}"
)

COLORS = [
    (255, 40, 40), (0, 210, 0), (30, 140, 255), (255, 165, 0),
    (220, 0, 220), (0, 215, 215), (255, 235, 0), (160, 90, 255),
]

LANDMARK_KEYWORDS = {
    'door', 'window', 'bed', 'sofa', 'couch', 'table', 'desk', 'tv', 'television',
    'whiteboard', 'blackboard', 'refrigerator', 'fridge', 'sink', 'toilet',
    'bathtub', 'shower', 'stove', 'oven', 'kitchen', 'counter', 'bookshelf',
    'bookcase', 'cabinet', 'piano', 'wardrobe', 'closet', 'radiator',
}


def load_font(size=18):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_scene_bundle(scene):
    """返回：unaligned 原始点云/颜色、axisAlignment 矩阵、以及各实例的 unaligned + aligned 点集。"""
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs_p = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg_p = os.path.join(DATA, scene, scene + '.aggregation.json')
    txt_p = os.path.join(DATA, scene, scene + '.txt')

    pc = o3d.io.read_point_cloud(ply)
    pts_raw = np.asarray(pc.points, dtype=np.float32)
    cols_raw = np.asarray(pc.colors, dtype=np.float32)
    if cols_raw.shape != pts_raw.shape:
        cols_raw = np.full_like(pts_raw, 0.65)
    cols_u8 = np.clip(cols_raw * 255.0, 0, 255).astype(np.uint8)

    from datasets.scanref import read_axis_alignment, align_axis
    from agent.tools.diag_candidates import _load_info
    axis = np.asarray(read_axis_alignment(txt_p), dtype=np.float64)
    pts_aligned = align_axis(pts_raw, axis).astype(np.float32)
    info = _load_info(txt_p)

    with open(segs_p) as f:
        seg_indices = np.array(json.load(f)['segIndices'])
    with open(agg_p) as f:
        agg = json.load(f)

    inst = {}
    for g in agg['segGroups']:
        segs = set(g.get('segments', []))
        if not segs:
            continue
        m = np.isin(seg_indices, list(segs))
        if m.sum() < 20:
            continue
        inst[int(g['objectId'])] = {
            'label': str(g.get('label', '')),
            'pts_raw': pts_raw[m],
            'pts_aligned': pts_aligned[m],
        }
    return {
        'pts_aligned': pts_aligned,
        'cols_u8': cols_u8,
        'axis': axis,
        'info': info,
        'inst': inst,
    }


def project_raw(pts_raw, T_d2w, info):
    """未对齐世界系点云 -> 彩色图像素坐标。"""
    T_w2d = np.linalg.inv(np.asarray(T_d2w, float))
    ph = np.hstack([pts_raw, np.ones((len(pts_raw), 1))])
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


def render_bev(pts_aligned, cols_u8, inst, order, target_key, T_d2w, axis, size=800):
    """纯 NumPy + PIL 正交俯视 BEV 渲染（无 OpenGL 依赖）：
    - 裁剪天花板（去除 z > z_floor + 2.2m）避免遮挡房间内部
    - 按 z 升序绘制真实点云 RGB
    - 用与第一人称完全相同的颜色 + 编号 1..N 绘制所有同类候选实例（含凸包/包围框 + 编号徽章）
    - 绘制第一人称相机位置与朝向箭头（青色 CAM ->）
    - 标注房间内最多 6 个主要非目标地标（door/window/table/bed 等）
    """
    z_floor = float(np.percentile(pts_aligned[:, 2], 2))
    z_ceil = z_floor + 2.15
    keep = pts_aligned[:, 2] <= z_ceil
    pts = pts_aligned[keep]
    cols = cols_u8[keep]
    if len(pts) < 100:
        pts, cols = pts_aligned, cols_u8

    # 降采样加速同时保持高清晰度
    if len(pts) > 250000:
        idx_sub = np.linspace(0, len(pts) - 1, 250000, dtype=int)
        pts, cols = pts[idx_sub], cols[idx_sub]

    xmin, ymin = float(np.percentile(pts[:, 0], 0.5)), float(np.percentile(pts[:, 1], 0.5))
    xmax, ymax = float(np.percentile(pts[:, 0], 99.5)), float(np.percentile(pts[:, 1], 99.5))
    pad = 0.35
    xmin -= pad; xmax += pad; ymin -= pad; ymax += pad
    span = max(xmax - xmin, ymax - ymin, 1.0)
    scale = (size - 40) / span
    ox = (size - (xmax - xmin) * scale) * 0.5
    oy = (size - (ymax - ymin) * scale) * 0.5

    def xy_to_px(xy):
        px = np.round(ox + (xy[:, 0] - xmin) * scale).astype(int)
        py = np.round(size - oy - (xy[:, 1] - ymin) * scale).astype(int)
        return px, py

    # 1) 绘制场景 RGB 背景（按 z 升序，较高表面覆盖地板）
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    z_ord = np.argsort(pts[:, 2])
    pts_s, cols_s = pts[z_ord], cols[z_ord]
    px, py = xy_to_px(pts_s[:, :2])
    m = (px >= 1) & (px < size - 1) & (py >= 1) & (py < size - 1)
    px, py, cols_s = px[m], py[m], cols_s[m]
    # 2x2 像素点填充消除稀疏孔洞
    for dx in (0, 1):
        for dy in (0, 1):
            canvas[py + dy, px + dx] = cols_s

    img = Image.fromarray(canvas, mode='RGB')
    over = img.copy()
    dr = ImageDraw.Draw(over)

    # 2) 用与第一人称完全相同的颜色叠加所有候选实例点云与 2D 包围框
    cand_centers = []
    for i, cid in enumerate(order):
        c = COLORS[i % len(COLORS)]
        cpts = inst[cid]['pts_aligned']
        cpx, cpy = xy_to_px(cpts[:, :2])
        cm = (cpx >= 2) & (cpx < size - 2) & (cpy >= 2) & (cpy < size - 2)
        cpx, cpy = cpx[cm], cpy[cm]
        if len(cpx) == 0:
            cand_centers.append(None)
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                dr.point(list(zip((cpx + dx).tolist(), (cpy + dy).tolist())), fill=c)
        x0, y0, x1, y1 = int(cpx.min()), int(cpy.min()), int(cpx.max()), int(cpy.max())
        dr.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=c, width=3)
        cand_centers.append((int(np.mean(cpx)), int(np.mean(cpy)), c))

    img = Image.blend(img, over, 0.65)
    d2 = ImageDraw.Draw(img)
    f_badge = load_font(20)
    f_lm = load_font(14)

    # 3) 标注主要非目标地标（最多 6 个按点云面积最大排序）
    landmarks = []
    order_set = set(order)
    for oid_k, v in inst.items():
        if oid_k in order_set:
            continue
        lbl = v['label'].lower().strip()
        first_w = lbl.split()[0] if lbl else ''
        if first_w == target_key:
            continue
        if any(kw in lbl for kw in LANDMARK_KEYWORDS):
            landmarks.append((len(v['pts_aligned']), lbl, v['pts_aligned']))
    landmarks.sort(key=lambda x: x[0], reverse=True)
    placed_lm = []
    for _, lbl, lpts in landmarks:
        if len(placed_lm) >= 6:
            break
        lpx, lpy = xy_to_px(lpts[:, :2])
        if len(lpx) == 0:
            continue
        cx_l, cy_l = int(np.mean(lpx)), int(np.mean(lpy))
        if any(abs(cx_l - ox_) < 55 and abs(cy_l - oy_) < 22 for ox_, oy_ in placed_lm):
            continue
        placed_lm.append((cx_l, cy_l))
        tw = len(lbl) * 8 + 8
        d2.rectangle([cx_l - tw // 2, cy_l - 9, cx_l + tw // 2, cy_l + 9], fill=(20, 20, 20))
        d2.text((cx_l - tw // 2 + 4, cy_l - 8), lbl, fill=(220, 220, 220), font=f_lm)

    # 4) 绘制第一人称相机位置与朝向箭头（对齐世界系）
    if T_d2w is not None:
        T_aligned = axis @ np.asarray(T_d2w, dtype=np.float64)
        cam_pos = T_aligned[:3, 3]
        # ScanNet 相机光轴为 +Z
        cam_fwd = T_aligned[:3, 2]
        cam_tip = cam_pos + cam_fwd * 0.85
        cam_left = cam_pos + cam_fwd * 0.55 - T_aligned[:3, 0] * 0.35
        cam_right = cam_pos + cam_fwd * 0.55 + T_aligned[:3, 0] * 0.35
        pts_cam = np.vstack([cam_pos[:2], cam_tip[:2], cam_left[:2], cam_right[:2]])
        cpx, cpy = xy_to_px(pts_cam)
        x_p, y_p = int(cpx[0]), int(cpy[0])
        x_t, y_t = int(cpx[1]), int(cpy[1])
        x_l, y_l = int(cpx[2]), int(cpy[2])
        x_r, y_r = int(cpx[3]), int(cpy[3])
        # 视锥两翼虚线感实线
        d2.line([(x_p, y_p), (x_l, y_l)], fill=(0, 255, 255), width=2)
        d2.line([(x_p, y_p), (x_r, y_r)], fill=(0, 255, 255), width=2)
        # 主朝向箭头
        d2.line([(x_p, y_p), (x_t, y_t)], fill=(0, 255, 255), width=4)
        d2.ellipse([x_p - 7, y_p - 7, x_p + 7, y_p + 7], fill=(0, 255, 255), outline=(0, 0, 0), width=2)
        d2.rectangle([x_p - 22, y_p + 10, x_p + 24, y_p + 27], fill=(0, 60, 70))
        d2.text((x_p - 18, y_p + 11), "CAM", fill=(0, 255, 255), font=f_lm)

    # 5) 最后绘制候选编号徽章（确保不被地标或箭头遮挡）
    for i, center in enumerate(cand_centers):
        if center is None:
            continue
        cx_i, cy_i, c = center
        d2.rectangle([cx_i - 14, cy_i - 14, cx_i + 14, cy_i + 14], fill=(0, 0, 0), outline=c, width=2)
        d2.text((cx_i - 7, cy_i - 11), str(i + 1), fill=(255, 255, 0), font=f_badge)

    # 顶部图例条
    d2.rectangle([0, 0, size, 26], fill=(15, 15, 15))
    d2.text((10, 5), "BEV Top-Down Map | Matching IDs 1..N | Cyan arrow = Camera View Direction",
            fill=(235, 235, 235), font=f_lm)
    return img


def ask_dual(client, fp_path, bev_path, desc):
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': SYS}]},
        {'role': 'user', 'content': [
            {'type': 'text', 'text': 'Image 1 (First-Person Camera View):'},
            {'type': 'image', 'image': fp_path},
            {'type': 'text', 'text': 'Image 2 (Top-Down BEV Map with Camera Arrow):'},
            {'type': 'image', 'image': bev_path},
            {'type': 'text', 'text': f'Description: "{desc}"\n\nReturn the JSON only.'},
        ]},
    ]
    out = client.response(msgs)
    try:
        m = re.search(r'\{.*\}', out or '', re.S)
        d = json.loads(m.group(0)) if m else {}
        return int(d.get('pick', 0)), str(d.get('reason', ''))[:80]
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
    f_badge = load_font(22)

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, desc = a['scene_id'], int(a['object_id']), a['description']
            if scene not in cache:
                cache.clear()
                cache[scene] = load_scene_bundle(scene)
            sb = cache[scene]
            inst, info, axis = sb['inst'], sb['info'], sb['axis']
            if oid not in inst:
                fout.write(json.dumps({'idx': idx, 'skip': 'oid_missing'}, ensure_ascii=False) + '\n')
                fout.flush()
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
                projs, vis, tot = {}, 0, 0
                for cid in cand_ids:
                    u, v = project_raw(inst[cid]['pts_raw'], T, info)
                    projs[cid] = (u, v)
                    if len(u) >= 30:
                        vis += 1
                    tot += min(len(u), 400)
                if len(projs[oid][0]) < 30:
                    continue
                if best is None or (vis, tot) > (best['vis'], best['tot']):
                    best = {'f': f, 'T': T, 'projs': projs, 'vis': vis, 'tot': tot}

            if best is None or best['vis'] < 2:
                fout.write(json.dumps({'idx': idx, 'skip': 'gt_not_rendered'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            # 1) 渲染图 1：第一人称整帧（与 B2-v2 完全一致）
            base = Image.open(best['f']).convert('RGB')
            over = base.copy()
            dr = ImageDraw.Draw(over)
            order = []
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

            if len(order) < 2 or oid not in order:
                fout.write(json.dumps({'idx': idx, 'skip': 'gt_not_rendered'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            fp_img = Image.blend(base, over, 0.55)
            d2 = ImageDraw.Draw(fp_img)
            for i, cid in enumerate(order):
                u, v = best['projs'][cid]
                tx, ty = float(u.mean()), float(np.percentile(v, 5))
                d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
                d2.text((tx - 8, ty - 12), str(i + 1), fill=(255, 255, 0), font=f_badge)

            # 2) 渲染图 2：同编号正交俯视 BEV + 相机朝向箭头 + 房间地标
            bev_img = render_bev(
                sb['pts_aligned'], sb['cols_u8'], inst, order, key, best['T'], axis, size=800
            )

            fp_path = os.path.join(IMGDIR, f'q{idx:03d}_fp.jpg')
            bev_path = os.path.join(IMGDIR, f'q{idx:03d}_bev.jpg')
            fp_img.save(fp_path, quality=92)
            bev_img.save(bev_path, quality=92)

            pick, why = ask_dual(client, fp_path, bev_path, desc)
            gt_pos = order.index(oid) + 1
            ok = (pick == gt_pos)
            rec = {
                'idx': idx,
                'cls': inst[oid]['label'],
                'frame': os.path.basename(best['f']),
                'n_cand': len(order),
                'random_p': round(1.0 / len(order), 4),
                'pick': pick,
                'gt_pos': gt_pos,
                'ok': bool(ok),
                'why': why,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[b3] {n}/{len(idx_list)} idx={idx} 候选={len(order)} 选={pick} GT={gt_pos} "
                  f"{'✅' if ok else '❌'} | {why[:40]}", flush=True)
            # 保留前 5 条双图样本供论文配图，其余清理省盘
            if n > 5:
                for p_rm in (fp_path, bev_path):
                    try:
                        os.remove(p_rm)
                    except Exception:
                        pass
        except Exception as e:
            import traceback
            print(f'[b3] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()

    fout.close()
    print('[b3] DONE', flush=True)


if __name__ == '__main__':
    main()
