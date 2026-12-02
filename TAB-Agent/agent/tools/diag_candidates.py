# -*- coding: utf-8 -*-
"""归因诊断：判断 multiple 子集的失败是「选错候选」还是「SAM3 没切出目标」。

原理
----
在 `argmax_image_and_seg_id` 拿到 SAM3 的候选掩码后，对**每一个候选**做：
    掩码 → 反投影成世界坐标点 → 轴对齐包围盒 → 与 GT 框算 3D IoU
然后把「本帧所有候选中的最大 IoU」记下来。

判读
----
* 某个帧出现 IoU ≥ 0.5 的候选 -> 正确物体**在**候选里，是「选择错误」
* 最大只在 0.25~0.5      -> 在，但框松（掩码质量/重建问题）
* 全部 < 0.25            -> **不在**候选里，是「召回缺失」（SAM3 没切出来）

这个模块只读不写 agent 状态，异常全部吞掉，不影响主流程。
"""
import json
import os

import cv2
import numpy as np

# 与 generate_point_cloud 保持一致的默认值
DEPTH_SCALE = 1000.0


def _load_info(info_path):
    """scene_id.txt 是纯文本的 `key = value`，必须用仓库自带的解析器。"""
    from agent.tools.sub_tools import load_info_file
    return load_info_file(info_path)


def _mask_to_np(mask):
    if mask is None:
        return None
    if hasattr(mask, "detach"):
        mask = mask.detach()
    if hasattr(mask, "cpu"):
        mask = mask.cpu()
    if hasattr(mask, "numpy"):
        mask = mask.numpy()
    arr = np.asarray(mask)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2:
        return None
    return arr > 0.5 if arr.dtype != bool else arr


def _iou_3d(gt, pred):
    """center+size 格式的 3D IoU。"""
    g = np.asarray(gt, dtype=float).reshape(-1)
    p = np.asarray(pred, dtype=float).reshape(-1)
    if g.size != 6 or p.size != 6:
        return 0.0
    gmin, gmax = g[:3] - g[3:] / 2.0, g[:3] + g[3:] / 2.0
    pmin, pmax = p[:3] - p[3:] / 2.0, p[:3] + p[3:] / 2.0
    inter = np.maximum(0.0, np.minimum(gmax, pmax) - np.maximum(gmin, pmin))
    vi = float(inter.prod())
    if vi <= 0:
        return 0.0
    vg = float(g[3:].prod())
    vp = float(p[3:].prod())
    denom = vg + vp - vi
    return vi / denom if denom > 0 else 0.0


def _frame_points(reference_image_file, info, scannet_info_path, scene_id):
    """把整帧深度反投影成世界点，并给出每个点对应的彩色图像素坐标。

    返回 (pts_w, u, v, color_h, color_w) 或 None。
    与 sub_tools.generate_point_cloud 的做法一致：
      深度像素 -> 相机坐标 -> 世界坐标 -> 投到彩色图像素取掩码
    """
    import torch

    depth_path = os.path.splitext(reference_image_file)[0] + ".png"
    extr_path = os.path.splitext(reference_image_file)[0] + ".txt"
    if not (os.path.exists(depth_path) and os.path.exists(extr_path)):
        return None

    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        return None

    fx_d, fy_d = float(info['fx_depth']), float(info['fy_depth'])
    cx_d, cy_d = float(info['mx_depth']), float(info['my_depth'])
    fx_c, fy_c = float(info['fx_color']), float(info['fy_color'])
    cx_c, cy_c = float(info['mx_color']), float(info['my_color'])
    color_h, color_w = int(info['colorHeight']), int(info['colorWidth'])

    if 'colorToDepthExtrinsics' in info.keys():
        T_c2d = info['colorToDepthExtrinsics'].reshape(4, 4)
        T_d2c = np.linalg.inv(T_c2d)
    else:
        T_d2c = np.eye(4)

    from agent.tools.sub_tools import load_extrinsics, align_axis
    T_d2w = load_extrinsics(extr_path)
    if hasattr(T_d2w, "cpu"):
        T_d2w = T_d2w.cpu().numpy()
    # 关键：GT 框是对齐坐标系下的，点云也必须做 axisAlignment，否则 IoU 恒为 0
    axis_alignment = np.asarray(info['axisAlignment']).reshape(4, 4)

    depth_f = depth.astype(np.float32) / DEPTH_SCALE
    h, w = depth_f.shape
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_f
    valid = z > 0
    x = (uu - cx_d) * z / fx_d
    y = (vv - cy_d) * z / fy_d
    pts_d = np.stack([x[valid], y[valid], z[valid]], axis=1)

    pts_d_h = np.hstack([pts_d, np.ones((pts_d.shape[0], 1))])
    pts_w = (T_d2w @ pts_d_h.T).T[:, :3]
    pts_c = (T_d2c @ pts_d_h.T).T[:, :3]

    zc = pts_c[:, 2]
    ok = zc > 0
    uc = (pts_c[:, 0] * fx_c / np.where(ok, zc, 1)) + cx_c
    vc = (pts_c[:, 1] * fy_c / np.where(ok, zc, 1)) + cy_c
    ok &= (uc >= 0) & (uc < color_w) & (vc >= 0) & (vc < color_h)
    ui = np.round(uc[ok]).astype(int)
    vi = np.round(vc[ok]).astype(int)
    ok2 = (ui < color_w) & (vi < color_h)
    pts_w_aligned = align_axis(pts_w[ok][ok2], axis_alignment)
    return pts_w_aligned, ui[ok2], vi[ok2], color_h, color_w


def dump_frame_candidates(reference_image_file, results, scannet_info_path,
                          out_path, query_idx, gt_bbox=None, scene_id=None):
    """对一帧的所有候选算与 GT 的 IoU，追加写 JSONL。"""
    if gt_bbox is None:
        gt_bbox = os.environ.get("TAB_DIAG_GT")
        if gt_bbox:
            try:
                gt_bbox = json.loads(gt_bbox)
            except Exception:
                gt_bbox = None
    if gt_bbox is None:
        return

    if scene_id is None:
        scene_id = os.path.basename(os.path.dirname(reference_image_file))
    info_path = os.path.join(scannet_info_path, scene_id, scene_id + '.txt')
    if not os.path.exists(info_path):
        print(f"[diag] 找不到 info: {info_path}")
        return

    info = _load_info(info_path)
    fp = _frame_points(reference_image_file, info, scannet_info_path, scene_id)
    if fp is None:
        print(f"[diag] 该帧缺深度/外参，跳过: {reference_image_file}")
        return
    pts_w, ui, vi, color_h, color_w = fp

    masks = results.get("masks") if isinstance(results, dict) else None
    if masks is None:
        return
    n = len(masks)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # 自检：整帧点云的包围盒 vs GT。坐标系对齐正确时它必然 > 0；
    # 若为 0 说明点云与 GT 不在同一坐标系（或该帧看不到目标）。
    try:
        smn, smx = pts_w.min(axis=0), pts_w.max(axis=0)
        scene_box = list((smn + smx) / 2.0) + list(smx - smn)
        scene_iou = round(_iou_3d(gt_bbox, scene_box), 4)
    except Exception:
        scene_iou = None

    recs = []
    for sid in range(n):
        m = _mask_to_np(masks[sid])
        if m is None or m.sum() == 0:
            recs.append({"query_idx": query_idx, "frame": os.path.basename(reference_image_file),
                         "seg_id": sid, "n_pts": 0, "iou_gt": 0.0, "empty": True,
                         "scene_iou": scene_iou})
            continue
        if m.shape[0] != color_h or m.shape[1] != color_w:
            m2 = cv2.resize(m.astype(np.uint8), (color_w, color_h), interpolation=cv2.INTER_NEAREST) > 0
        else:
            m2 = m
        keep = m2[vi, ui]
        pts = pts_w[keep]
        if pts.shape[0] < 10:
            recs.append({"query_idx": query_idx, "frame": os.path.basename(reference_image_file),
                         "seg_id": sid, "n_pts": int(pts.shape[0]), "iou_gt": 0.0, "empty": True,
                         "scene_iou": scene_iou})
            continue
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        center = (mn + mx) / 2.0
        size = mx - mn
        pred = list(center) + list(size)
        recs.append({"query_idx": query_idx, "frame": os.path.basename(reference_image_file),
                     "seg_id": sid, "n_pts": int(pts.shape[0]),
                     "iou_gt": round(_iou_3d(gt_bbox, pred), 4),
                     "scene_iou": scene_iou,
                     "pred_bbox": [round(float(x), 4) for x in pred]})

    with open(out_path, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    best = max((r["iou_gt"] for r in recs), default=0.0)
    print(f"[diag] q{query_idx} {os.path.basename(reference_image_file)[:40]} "
          f"候选 {n} 个，本帧最佳 IoU={best:.3f}")
