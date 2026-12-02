# -*- coding: utf-8 -*-
"""视频追踪：完整流程 + 3D 实例评估

已确认的 API（来自探针 2）：
    sess = processor.init_video_session(video=[PIL...], inference_device='cuda:0',
                                        video_storage_device='cpu', dtype=torch.float16)
    processor.add_text_prompt(sess, text=cls)
    out  = model(inference_session=sess, frame_idx=i)     # 逐帧流式
    res  = processor.postprocess_outputs(sess, out, original_sizes=...)

流程：
  1. 逐帧推理，收集每帧的 (mask, object_id)
  2. 按 object_id 聚合：同一 id 的所有帧掩码 -> 反投影点云 -> 3D 框
  3. 与 GT 算 IoU，报告：实例数、目标实例 IoU、最佳实例 IoU
判据：目标实例 IoU >= 0.5 视为"追踪给出了可用实例"
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
SAM_PATH = os.environ.get('SAM_PATH', '/root/autodl-tmp/models/sam3')
OUT = os.environ.get('VT_OUTDIR', '/root/vt')
N = int(os.environ.get('VT_N', '24'))

sys.path.insert(0, TAB)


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


def to_np(x):
    """把 tensor / list / 嵌套 list 统一转成 numpy（自动 .cpu()）"""
    import torch
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    if isinstance(x, (list, tuple)):
        if len(x) == 1:
            return to_np(x[0])
        out = [to_np(v) for v in x]
        return np.array(out) if all(isinstance(v, np.ndarray) and v.shape == out[0].shape for v in out) else out
    return np.asarray(x)


def main():
    import torch
    from PIL import Image
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    from datasets.scanref import load_bboxes, read_axis_alignment
    from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np

    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno = {a['idx']: a for a in json.load(open('/root/anno_250_with_gt.json', encoding='utf-8'))}

    def true_class(scene, oid):
        ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
        segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
        agg = os.path.join(DATA, scene, scene + '.aggregation.json')
        axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
        labels, _ = load_bboxes(ply, segs, agg, axis)
        return labels[oid] if 0 <= oid < len(labels) else None

    proc = Sam3VideoProcessor.from_pretrained(SAM_PATH)
    model = Sam3VideoModel.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(OUT, exist_ok=True)
    fout = open(os.path.join(OUT, 'track_result.jsonl'), 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, gt = a['scene_id'], int(a['object_id']), a['gt_bbox']
            cls = true_class(scene, oid)
            if not cls:
                continue
            jpgs = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            if not jpgs:
                continue
            # 视频追踪需要**连续帧**：以目标最可见的帧为中心取连续窗口
            from agent.tools.sub_tools import load_extrinsics
            gt_c = np.asarray(gt[:3], float)
            best_i, best_area = 0, -1
            probe_step = max(1, len(jpgs) // 40)
            for i in range(0, len(jpgs), probe_step):
                ext = jpgs[i].replace('.jpg', '.txt')
                if not os.path.exists(ext):
                    continue
                try:
                    T = load_extrinsics(ext)
                    if hasattr(T, 'cpu'):
                        T = T.cpu().numpy()
                    T = np.asarray(T, float)
                    if not np.isfinite(T).all():
                        continue
                    Tw2d = np.linalg.inv(T)
                    pc = Tw2d @ np.array([gt_c[0], gt_c[1], gt_c[2], 1.0])
                    z = pc[2]
                    if z <= 0.1:
                        continue
                    fx, fy = float(info['fx_color']), float(info['fy_color'])
                    cx, cy = float(info['mx_color']), float(info['my_color'])
                    u = pc[0] * fx / z + cx
                    v = pc[1] * fy / z + cy
                    W, H = int(info['colorWidth']), int(info['colorHeight'])
                    if not (0 <= u < W and 0 <= v < H):
                        continue
                    dist = float(np.linalg.norm(np.array([gt_c[0], gt_c[1], gt_c[2]]) - np.array([0, 0, 0])))
                    area = 1.0 / max(z, 0.1)
                    if area > best_area:
                        best_area, best_i = area, i
                except Exception:
                    continue
            half = N // 2
            lo = max(0, best_i - half)
            hi = min(len(jpgs), lo + N)
            picked = jpgs[lo:hi]
            print(f'   连续窗口: 中心帧 {best_i} -> [{lo},{hi}) 共 {len(picked)} 帧', flush=True)
            imgs = [Image.open(f).convert('RGB') for f in picked]
            info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
            print(f'[vt] {n}/{len(idx_list)} idx={idx} scene={scene} 帧={len(imgs)} cls={cls}', flush=True)

            sess = proc.init_video_session(video=imgs, inference_device='cuda:0',
                                           video_storage_device='cpu', dtype=torch.float16)
            try:
                proc.add_text_prompt(sess, text=cls)
                print('   文本提示已加入', flush=True)
            except Exception as e:
                print(f'   文本提示失败: {type(e).__name__} {str(e)[:120]}', flush=True)

            per_id = defaultdict(list)     # object_id -> [(frame_i, mask)]
            for i in range(len(imgs)):
                try:
                    with torch.no_grad():
                        out = model(inference_session=sess, frame_idx=i)
                    # 只传当前帧的尺寸（原实现把 24 帧尺寸全传进去，会错位缩放）
                    res = proc.postprocess_outputs(sess, out,
                                                   original_sizes=[[imgs[i].height, imgs[i].width]])
                    masks = res.get('masks') if isinstance(res, dict) else getattr(res, 'masks', None)
                    ids = res.get('object_ids') if isinstance(res, dict) else getattr(res, 'object_ids', None)
                    if masks is None:
                        continue
                    masks = to_np(masks)
                    ids = to_np(ids) if ids is not None else None
                    if isinstance(masks, list):
                        masks = masks[0]
                    if ids is not None and isinstance(ids, list):
                        ids = ids[0]
                    if ids is None:
                        ids = np.arange(len(masks))
                    if i == 0:
                        print(f'   诊断: masks.shape={np.shape(masks)} 期望(H,W)=({imgs[i].height},{imgs[i].width}) ids={np.shape(ids)}', flush=True)
                    for k in range(len(masks)):
                        m = np.asarray(masks[k]).astype(bool)
                        if i == 0:
                            print(f'   诊断: 第{k}个掩码 shape={m.shape} 面积={int(m.sum())}', flush=True)
                        if m.sum() < 50:
                            continue
                        per_id[int(ids[k]) if k < len(ids) else k].append((i, m))
                except Exception as e:
                    if i == 0:
                        print(f'   帧 {i} 失败: {type(e).__name__} {str(e)[:150]}', flush=True)

            if not per_id:
                fout.write(json.dumps({'idx': idx, 'n_ids': 0, 'error': 'no_masks'}, ensure_ascii=False) + '\n')
                fout.flush()
                print('   ❌ 没有追踪到任何实例', flush=True)
                continue

            # 每个 id 的掩码 -> 3D 点 -> 框
            id_boxes = {}
            for tid, items in per_id.items():
                pts_all = []
                for fi, m in items:
                    try:
                        fp = _frame_points(picked[fi], info, DATA, scene)
                        if fp is None:
                            continue
                        pts_w, ui, vi, ch, cw = fp
                        import cv2
                        if m.shape[0] != ch or m.shape[1] != cw:
                            m2 = cv2.resize(m.astype(np.uint8), (cw, ch),
                                            interpolation=cv2.INTER_NEAREST) > 0
                        else:
                            m2 = m
                        sel = m2[vi, ui]
                        if sel.sum() < 10:
                            continue
                        pts_all.append(pts_w[sel])
                    except Exception:
                        continue
                if not pts_all:
                    continue
                pts = np.concatenate(pts_all, axis=0)
                mn, mx = pts.min(axis=0), pts.max(axis=0)
                id_boxes[tid] = (np.concatenate([(mn + mx) / 2, mx - mn]), len(items), len(pts))

            # 诊断：只看每一帧里各掩码单独的 3D IoU（不聚合），判断是掩码差还是聚合差
            best_single, best_single_desc = 0.0, ''
            for tid, items in per_id.items():
                for fi, m in items[:3]:
                    try:
                        fp2 = _frame_points(picked[fi], info, DATA, scene)
                        if fp2 is None:
                            continue
                        pw, u2, v2, ch2, cw2 = fp2
                        import cv2 as _cv
                        mm = m
                        if mm.shape[0] != ch2 or mm.shape[1] != cw2:
                            mm = _cv.resize(mm.astype(np.uint8), (cw2, ch2),
                                            interpolation=_cv.INTER_NEAREST) > 0
                        sh = mm[v2, u2]
                        if sh.sum() < 10:
                            continue
                        pp = pw[sh]
                        mn2, mx2 = pp.min(axis=0), pp.max(axis=0)
                        v = iou3(gt, np.concatenate([(mn2 + mx2) / 2, mx2 - mn2]))
                        if v > best_single:
                            best_single, best_single_desc = v, f'id={tid} frame={fi}'
                    except Exception:
                        continue
            print(f'   诊断: 单帧掩码最佳 IoU={best_single:.3f} ({best_single_desc})', flush=True)

            ious = {tid: iou3(gt, b[0]) for tid, b in id_boxes.items()}
            best_tid = max(ious, key=ious.get) if ious else -1
            rec = {'idx': idx, 'cls': cls, 'n_ids': len(per_id), 'n_boxes': len(id_boxes),
                   'best_iou': round(float(ious[best_tid]), 4) if ious else 0.0,
                   'best_id': best_tid,
                   'best_frames': id_boxes[best_tid][1] if best_tid >= 0 else 0,
                   'hit05': bool(ious and ious[best_tid] >= 0.5),
                   'all_ious': sorted([round(float(v), 3) for v in ious.values()], reverse=True)[:6],
                   'best_single_frame_iou': round(float(best_single), 4)}
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"   追踪实例数={len(per_id)} 出框={len(id_boxes)} 最佳IoU={rec['best_iou']:.3f} "
                  f"(id={best_tid}, {rec['best_frames']}帧)", flush=True)
        except Exception as e:
            import traceback
            print(f'[vt] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()

    fout.close()
    print('[vt] DONE', flush=True)


if __name__ == '__main__':
    main()
