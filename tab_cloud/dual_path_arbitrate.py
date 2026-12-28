# -*- coding: utf-8 -*-
"""完全免训练、零 GT 的双路径 3D 空间仲裁器（Dual-Path 3D Spatial Arbitration）

对 TAB-Agent（路径 A：局部主动感知）与 View-Consensus E2E（路径 B：全局视角共识）
在 3D 空间存在明显分歧（IoU(A, B) < 0.30）的样本，执行完全盲测对称的 3D Visual + Spatial Harness 二选一终审：
  - 纯 RGB-D 融合场景点云（零 GT 网格 .ply，零 GT 类别）；
  - 从融合点云中按 3D 包围盒裁剪出候选 1 与候选 2 的 3D 点云（若盒内点稀少，则用包围盒采样网格点兜底）；
  - 渲染三视图：
      Image 1: 最佳共视第一人称 RGB 帧（带候选 1 / 2 彩色轮廓与编号）；
      Image 2: Heading-Up 俯视 BEV（相机恒朝正上方，左=左、右=右）；
      Image 3: 无遮挡原色特写对比图（左右并排 #1 vs #2，各自取自身最清晰帧的原始 RGB 裁剪）；
  - 附上双向 3D 空间表（左右/前后顺序、距相机距离、三维尺寸、离地高度）；
  - 交由思考模式 VLM 做出对称二选一（不泄露候选来源），支持断点续跑。
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
sys.path.insert(0, TAB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_our_method_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _our_method_root not in sys.path:
    sys.path.insert(0, _our_method_root)
from our_method.view_consensus import (  # noqa: E402
    fuse_rgbd_scene_cloud,
    project_aligned_to_frame,
)
from gt_b4_harness import (  # noqa: E402
    COLORS,
    load_font,
    render_heading_bev,
    build_spatial_table,
    ask_b4,
)
from e2e_harness_eval import render_candidate_gallery  # noqa: E402


def iou_3d(g, p):
    if g is None or p is None:
        return 0.0
    g = np.asarray(g, dtype=float).reshape(-1)
    p = np.asarray(p, dtype=float).reshape(-1)
    if g.size != 6 or p.size != 6:
        return 0.0
    g0, g1 = g[:3] - g[3:] / 2.0, g[:3] + g[3:] / 2.0
    p0, p1 = p[:3] - p[3:] / 2.0, p[:3] + p[3:] / 2.0
    inter = np.maximum(0.0, np.minimum(g1, p1) - np.maximum(g0, p0))
    vi = float(inter.prod())
    den = float(g[3:].prod()) + float(p[3:].prod()) - vi
    return vi / den if den > 0 else 0.0


def crop_points_in_bbox(pts_scene, bbox, pad=0.02):
    """从纯 RGB-D 融合点云中裁出位于 3D AABB 内的点；若点过少则用 AABB 表面采样点兜底。"""
    b = np.asarray(bbox, dtype=np.float64).reshape(6)
    lo = b[:3] - b[3:] / 2.0 - pad
    hi = b[:3] + b[3:] / 2.0 + pad
    m = (
        (pts_scene[:, 0] >= lo[0]) & (pts_scene[:, 0] <= hi[0]) &
        (pts_scene[:, 1] >= lo[1]) & (pts_scene[:, 1] <= hi[1]) &
        (pts_scene[:, 2] >= lo[2]) & (pts_scene[:, 2] <= hi[2])
    )
    pts = pts_scene[m]
    if len(pts) >= 40:
        if len(pts) > 4000:
            idx = np.random.RandomState(42).choice(len(pts), 4000, replace=False)
            pts = pts[idx]
        return pts.astype(np.float32)
    # 兜底：在 AABB 内部均匀采样网格点
    xs = np.linspace(lo[0] + pad, hi[0] - pad, 8)
    ys = np.linspace(lo[1] + pad, hi[1] - pad, 8)
    zs = np.linspace(lo[2] + pad, hi[2] - pad, 6)
    gx, gy, gz = np.meshgrid(xs, ys, zs)
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)


def load_scene_bundle(scene, scene_dir, frames_root, k_frames=24):
    from agent.tools.diag_candidates import _load_info
    from agent.tools.sub_tools import load_extrinsics
    from datasets.scanref import read_axis_alignment

    txt_p = os.path.join(scene_dir, scene, scene + '.txt')
    info = _load_info(txt_p)
    axis = np.asarray(read_axis_alignment(txt_p), dtype=np.float64)
    jpgs = sorted(glob.glob(os.path.join(frames_root, scene, '*.jpg')))
    step = max(1, len(jpgs) // k_frames)
    picked = jpgs[::step][:k_frames]
    triples = []
    frames_meta = []
    for f in picked:
        ext = f.replace('.jpg', '.txt')
        dep = f.replace('.jpg', '.png')
        if not (os.path.exists(ext) and os.path.exists(dep)):
            continue
        T = load_extrinsics(ext)
        if hasattr(T, 'cpu'):
            T = T.cpu().numpy()
        T = np.asarray(T, dtype=np.float64)
        if not np.isfinite(T).all():
            continue
        d_raw = cv2.imread(dep, cv2.IMREAD_UNCHANGED)
        dep_m = d_raw.astype(np.float32) / 1000.0 if d_raw is not None else None
        triples.append((f, dep, T))
        frames_meta.append({'T_d2w': T, 'depth_m': dep_m, 'rgb_path': f})
    pts_scene, cols_scene = fuse_rgbd_scene_cloud(triples, info, axis, max_points=180000)
    return {
        'info': info,
        'axis': axis,
        'axis_inv': np.linalg.inv(axis),
        'frames_meta': frames_meta,
        'pts_scene': pts_scene,
        'cols_scene': cols_scene,
        'img_cache': {},
    }


def arbitrate_pair(idx, scene, desc, bbox_a, bbox_b, sc_data, client, out_img_dir):
    t0 = time.time()
    info = sc_data['info']
    axis = sc_data['axis']
    axis_inv = sc_data['axis_inv']
    frames_meta = sc_data['frames_meta']
    pts_scene = sc_data['pts_scene']
    cols_scene = sc_data['cols_scene']

    pts_1 = crop_points_in_bbox(pts_scene, bbox_a)
    pts_2 = crop_points_in_bbox(pts_scene, bbox_b)
    inst_dict = {
        1: {'label': 'candidate', 'pts_aligned': pts_1},
        2: {'label': 'candidate', 'pts_aligned': pts_2},
    }
    order = [1, 2]
    clusters = [{'pts_aligned': pts_1}, {'pts_aligned': pts_2}]

    # 选最佳共视第一人称帧
    best_frame = None
    for fm in frames_meta:
        projs, vis_cnt, tot_pts = {}, 0, 0
        for cid in order:
            u, v, _ = project_aligned_to_frame(inst_dict[cid]['pts_aligned'], fm['T_d2w'], axis_inv, info, depth_m=fm['depth_m'])
            projs[cid] = (u, v)
            if len(u) >= 15:
                vis_cnt += 1
            tot_pts += min(len(u), 400)
        if best_frame is None or (vis_cnt, tot_pts) > (best_frame['vis'], best_frame['tot']):
            best_frame = {'rgb_path': fm['rgb_path'], 'T': fm['T_d2w'], 'projs': projs, 'vis': vis_cnt, 'tot': tot_pts}

    # 渲染 Image 1: 第一人称帧
    f_badge = load_font(22)
    base_img = sc_data['img_cache'].get(best_frame['rgb_path'])
    if base_img is None:
        base_img = Image.open(best_frame['rgb_path']).convert('RGB')
        sc_data['img_cache'][best_frame['rgb_path']] = base_img
    over = base_img.copy()
    dr = ImageDraw.Draw(over)
    for i, cid in enumerate(order):
        u, v = best_frame['projs'][cid]
        if len(u) < 15:
            continue
        c = COLORS[i % len(COLORS)]
        for du in range(-1, 2):
            for dv in range(-1, 2):
                dr.point(list(zip((u + du).tolist(), (v + dv).tolist())), fill=c)
        dr.rectangle([int(u.min()), int(v.min()), int(u.max()), int(v.max())], outline=c, width=3)
    fp_img = Image.blend(base_img, over, 0.50)
    d2 = ImageDraw.Draw(fp_img)
    for i, cid in enumerate(order):
        u, v = best_frame['projs'][cid]
        if len(u) < 15:
            continue
        tx, ty = float(u.mean()), float(np.percentile(v, 5))
        d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
        d2.text((tx - 8, ty - 12), str(i + 1), fill=(255, 255, 0), font=f_badge)

    os.makedirs(out_img_dir, exist_ok=True)
    fp_path = os.path.join(out_img_dir, f'arb_q{idx:03d}_fp.jpg')
    bev_path = os.path.join(out_img_dir, f'arb_q{idx:03d}_hbev.jpg')
    gal_path = os.path.join(out_img_dir, f'arb_q{idx:03d}_gal.jpg')
    fp_img.save(fp_path, quality=92)

    # Image 2: Heading-Up BEV
    bev_img = render_heading_bev(pts_scene, cols_scene, inst_dict, order, 'candidate', best_frame['T'], axis, size=800)
    bev_img.save(bev_path, quality=92)

    # Image 3: 无遮挡原色特写对比图 (#1 vs #2)
    render_candidate_gallery(clusters, frames_meta, axis_inv, info, sc_data['img_cache'], gal_path)

    # 3D 空间表
    spatial_table = build_spatial_table(pts_scene, inst_dict, order, 'candidate', best_frame['T'], axis)

    # 对称二选一决策（Thinking ON）
    pick, why = ask_b4(client, fp_path, bev_path, spatial_table, desc, 2, mode='full', gallery_path=gal_path)
    return pick, why, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base_jsonl', default='/root/autodl-tmp/results_full250/results.jsonl')
    ap.add_argument('--e2e_jsonl', default='/root/autodl-tmp/e2e_results/results_e2e_full250_v21.jsonl')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--frames_dir', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    ap.add_argument('--ov_thresh', type=float, default=0.30)
    ap.add_argument('--out', default='/root/autodl-tmp/e2e_results/results_dual_arb250.jsonl')
    ap.add_argument('--img_dir', default='/root/autodl-tmp/e2e_results/imgs_arb')
    args = ap.parse_args()

    from agent.client import Client

    base = {int(r['idx']): r for r in (json.loads(l) for l in open(args.base_jsonl, encoding='utf-8') if l.strip())}
    e2e = {int(r['idx']): r for r in (json.loads(l) for l in open(args.e2e_jsonl, encoding='utf-8') if l.strip())}
    idxs = sorted(set(base) & set(e2e))

    # 筛选出空间分歧样本（ov < ov_thresh 且双方都有有效 6 维框）
    dis_list = []
    for i in idxs:
        pb = base[i].get('pred_bbox')
        pe = e2e[i].get('pred_bbox')
        pb = pb if (pb and len(pb) == 6) else None
        pe = pe if (pe and len(pe) == 6) else None
        if pb and pe and iou_3d(pb, pe) < args.ov_thresh:
            dis_list.append((base[i]['scene_id'], i, pb, pe))
    dis_list.sort(key=lambda x: (x[0], x[1]))

    done = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    done.add(int(json.loads(line)['idx']))
    print(f"[arb] 总分歧样本={len(dis_list)} 条（阈值 ov<{args.ov_thresh}），已完成跳过={len(done)} 条", flush=True)

    client = Client(args.model)
    scene_cache = {}
    fout = open(args.out, 'a', encoding='utf-8')

    for k, (scene, idx, pb, pe) in enumerate(dis_list, 1):
        if idx in done:
            continue
        if scene not in scene_cache:
            scene_cache.clear()
            scene_cache[scene] = load_scene_bundle(scene, args.scene_dir, args.frames_dir, k_frames=24)
        sc_data = scene_cache[scene]
        desc = base[idx].get('query', '')
        gt = base[idx]['gt_bbox']
        iou_a = float(base[idx]['iou'])
        iou_b = float(e2e[idx]['pred_iou'])

        for _att in range(3):
            try:
                pick, why, dt = arbitrate_pair(idx, scene, desc, pb, pe, sc_data, client, args.img_dir)
                chosen = pb if pick != 2 else pe
                chosen_iou = iou_3d(gt, chosen)
                rec = {
                    'idx': idx,
                    'scene_id': scene,
                    'type': base[idx].get('type', 'unknown'),
                    'n_clusters': int(e2e[idx].get('n_clusters', 0)),
                    'ov': round(iou_3d(pb, pe), 4),
                    'pick': pick,  # 1=TAB-Base, 2=E2E-v2.1
                    'iou_base': round(iou_a, 4),
                    'iou_e2e': round(iou_b, 4),
                    'iou_arb': round(chosen_iou, 4),
                    'why': why,
                    'elapsed_s': dt,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fout.flush()
                print(
                    f"[arb] {k}/{len(dis_list)} idx={idx:3d} ({rec['type'][:4]}) pick={pick} "
                    f"base={iou_a:.3f} e2e={iou_b:.3f} -> arb={chosen_iou:.3f} {dt}s",
                    flush=True,
                )
                if k > 12:
                    for suf in ('_fp.jpg', '_hbev.jpg', '_gal.jpg'):
                        p_rm = os.path.join(args.img_dir, f'arb_q{idx:03d}{suf}')
                        if os.path.exists(p_rm):
                            try:
                                os.remove(p_rm)
                            except Exception:
                                pass
                break
            except Exception as e:
                print(f"[arb] idx={idx} 第{_att+1}次异常: {e}", flush=True)
                if _att < 2:
                    time.sleep(5)
    fout.close()
    print("[arb] DONE", flush=True)


if __name__ == '__main__':
    main()
