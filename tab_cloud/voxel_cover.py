# -*- coding: utf-8 -*-
"""体素覆盖选帧 + GPE-lite 候选打分（借鉴 QVR3D 的 QGMC/GPE，免训练）

与上周失败方案的区别：
  ✗ 旧：按 AABB IoU 跨帧聚类 -> 部分掩码框不重合 -> 82% 变单例
  ✓ 新：按**体素覆盖**统计跨帧一致性 -> 部分掩码也能累加到同一片体素

流程（每条查询）：
  1. 均匀取 K 帧，用真实类别名跑 SAM3，收集候选（框 + 点 + 帧号 + SAM 分数）
  2. 每个候选量化成 0.08m 体素集合
  3. 建倒排索引 voxel -> [(frame, cand)]，算每个候选的"跨帧支持帧数"
  4. score = w1*SAM分数 + w2*支持比例 + w3*log(点数)
  5. 选中候选 -> 两种出框：v_single（自身框）/ v_union（自身+支持者的体素并集，分位裁剪）
  6. 与 GT、与基线对比

输出：每条一行 JSON + 控制台汇总
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
SAM_PATH = os.environ.get('SAM_PATH', '/root/autodl-tmp/models/sam3')
OUT = os.environ.get('VC_OUT', '/root/vc/results.jsonl')
BASELINE = os.environ.get('VC_BASE', '/root/autodl-tmp/results_full250/results.jsonl')

K_FRAMES = int(os.environ.get('VC_K', '24'))
THRESH = float(os.environ.get('VC_THRESH', '0.5'))
VOXEL = float(os.environ.get('VC_VOXEL', '0.08'))
MAX_CAND = int(os.environ.get('VC_MAXCAND', '15'))
MAX_PTS = int(os.environ.get('VC_MAXPTS', '1500'))
OVERLAP_MIN = float(os.environ.get('VC_OVERLAP', '0.3'))
W1, W2, W3 = 0.35, 0.55, 0.10            # SAM分数 / 跨帧支持 / 点数
TRIM = float(os.environ.get('VC_TRIM', '0.01'))

sys.path.insert(0, TAB)
from PIL import Image  # noqa: E402
from datasets.scanref import load_bboxes, read_axis_alignment  # noqa: E402
from agent.tools.sub_tools import segment_mask  # noqa: E402
from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np  # noqa: E402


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


def to_voxels(pts, size):
    v = np.floor(pts / size).astype(np.int64)
    return {tuple(x) for x in v}


def pts_box(pts):
    if pts is None or len(pts) == 0:
        return np.zeros(6)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    return np.concatenate([(mn + mx) / 2, mx - mn])


def trim_pts(pts, frac):
    if pts is None or len(pts) == 0:
        return pts
    if frac <= 0:
        return pts
    for ax in range(3):
        if len(pts) == 0:
            break
        lo, hi = np.percentile(pts[:, ax], [frac * 100, 100 - frac * 100])
        cand = pts[(pts[:, ax] >= lo) & (pts[:, ax] <= hi)]
        if len(cand) >= 10:
            pts = cand
    return pts


def true_class(scene, object_id):
    ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
    segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
    agg = os.path.join(DATA, scene, scene + '.aggregation.json')
    axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
    labels, _ = load_bboxes(ply, segs, agg, axis)
    return labels[object_id] if 0 <= object_id < len(labels) else None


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
    print(f'[vc] SAM3 loading, K={K_FRAMES} voxel={VOXEL} overlap>={OVERLAP_MIN}', flush=True)
    proc = Sam3Processor.from_pretrained(SAM_PATH)
    model = Sam3Model.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
      try:
          a = anno[idx]
          scene, oid, gt = a['scene_id'], int(a['object_id']), a['gt_bbox']
          try:
              cls = true_class(scene, oid)
          except Exception as e:
              print(f'[vc] idx={idx} class err {e}', flush=True)
              continue
          if not cls:
              continue
          info = _load_info(os.path.join(DATA, scene, scene + '.txt'))
          frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
          if not frames:
              continue
          step = max(1, len(frames) // K_FRAMES)
          picked = frames[::step][:K_FRAMES]

          cands = []      # dict(box, vox, npts, frame, sam, pts)
          for fi, f in enumerate(picked):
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
                  local = []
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
                      try:
                          sam = float(scores[sid]) if scores is not None and len(scores) > sid else 0.5
                      except Exception:
                          sam = 0.5
                      local.append((pts_box(pts), pts, sam, sid))
                  local.sort(key=lambda x: -x[0][3:].prod())
                  for box, pts, sam, sid in local[:MAX_CAND]:
                      if len(pts) > MAX_PTS:
                          sub = np.random.RandomState(0).choice(len(pts), MAX_PTS, replace=False)
                          pv = pts[sub]
                      else:
                          pv = pts
                      cands.append({'box': box, 'vox': to_voxels(pv, VOXEL), 'npts': len(pts),
                                    'frame': fi, 'sam': sam, 'pts': pv})
              except Exception as e:
                  print(f'[vc] idx={idx} frame {os.path.basename(f)} err {e}', flush=True)

          if not cands:
              fout.write(json.dumps({'idx': idx, 'cls': cls, 'n': 0, 'base': base.get(idx),
                                     'oracle': 0.0, 'v_single': 0.0, 'v_union': 0.0},
                                    ensure_ascii=False) + '\n')
              fout.flush()
              print(f'[vc] {n}/{len(idx_list)} idx={idx} 无候选', flush=True)
              continue

          # 倒排索引
          inv = defaultdict(list)
          for ci, c in enumerate(cands):
              for v in c['vox']:
                  inv[v].append(ci)

          # 跨帧支持
          for ci, c in enumerate(cands):
              shared = Counter()
              for v in c['vox']:
                  for cj in inv[v]:
                      if cands[cj]['frame'] != c['frame']:
                          shared[cj] += 1
              sup_frames = set()
              supporters = []
              for cj, k in shared.items():
                  denom = min(len(c['vox']), len(cands[cj]['vox'])) or 1
                  if k / denom >= OVERLAP_MIN:
                      sup_frames.add(cands[cj]['frame'])
                      supporters.append(cj)
              c['sup'] = len(sup_frames)
              c['supporters'] = supporters

          ntf = max(1, len({c['frame'] for c in cands}) - 1)
          for c in cands:
              c['score'] = (W1 * c['sam'] + W2 * (c['sup'] / ntf)
                            + W3 * np.log1p(c['npts']) / 10.0)

          # 各口径
          ious = [iou3(gt, c['box']) for c in cands]
          oracle = max(ious)
          best_ci = int(np.argmax([c['score'] for c in cands]))
          chosen = cands[best_ci]
          v_single = iou3(gt, chosen['box'])

          members = [best_ci] + chosen['supporters']
          pts_all = np.concatenate([cands[m]['pts'] for m in members], axis=0)
          if len(pts_all) > 4000:
              sel = np.random.RandomState(0).choice(len(pts_all), 4000, replace=False)
              pts_all = pts_all[sel]
          v_union = iou3(gt, pts_box(trim_pts(pts_all, TRIM)))

          # 诊断：最佳 IoU 候选在我们的分数里排第几？只按 SAM 分数排又是第几？
          order_score = np.argsort([-c['score'] for c in cands])
          order_sam = np.argsort([-c['sam'] for c in cands])
          best_iou_ci = int(np.argmax(ious))
          rank_score = int(np.where(order_score == best_iou_ci)[0][0])
          rank_sam = int(np.where(order_sam == best_iou_ci)[0][0])
          top3 = sorted(ious, reverse=True)[:3]

          rec = {'idx': idx, 'cls': cls, 'n': len(cands),
                 'rank_of_best_by_score': rank_score, 'rank_of_best_by_sam': rank_sam,
                 'oracle_top3_mean': round(float(np.mean(top3)), 4),
                 'nframes': len({c['frame'] for c in cands}),
                 'base': base.get(idx), 'oracle': round(float(oracle), 4),
                 'pick_sup': chosen['sup'], 'pick_rank_by_iou': int(np.argsort(-np.array(ious)).tolist().index(best_ci)),
                 'v_single': round(float(v_single), 4), 'v_union': round(float(v_union), 4)}
          fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
          fout.flush()
          print(f"[vc] {n}/{len(idx_list)} idx={idx} 候选{len(cands)} oracle={oracle:.3f} "
                f"pick={v_single:.3f}/{v_union:.3f} sup={chosen['sup']} base={rec['base']}", flush=True)
      except Exception as _e:
        import traceback
        print(f"[vc] idx={idx} 异常，跳过：{_e}", flush=True)
        traceback.print_exc()
        try:
            fout.write(json.dumps({'idx': idx, 'error': str(_e)[:200]}, ensure_ascii=False) + '\n')
            fout.flush()
        except Exception:
            pass

    fout.close()
    print('[vc] DONE', flush=True)


if __name__ == '__main__':
    main()
