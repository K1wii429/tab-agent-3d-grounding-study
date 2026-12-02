# -*- coding: utf-8 -*-
"""视频追踪探针：用 Sam3VideoModel 把跨帧掩码连成一致实例

目的（对应实验结论）：
    同一物体不同视角看到的是不同表面 -> 几何重叠在跨视角时天然很低 -> 聚类/生长/投票全部失败
    视频追踪靠**外观记忆**关联，不受此限制

本脚本分两步，避免猜错 API：
  步骤 A 自省：打印 processor/model 的可用方法与入参签名（务必先看这一段）
  步骤 B 尝试：按若干种可能的调用形态依次尝试，打印输出结构与关键字段

输出：
  /root/vt/introspect.txt   API 自省结果
  /root/vt/probe.log        运行日志
  /root/vt/result.json      若成功：每条查询的追踪实例数与目标 IoU
"""
import glob
import inspect
import json
import os
import sys

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
SAM_PATH = os.environ.get('SAM_PATH', '/root/autodl-tmp/models/sam3')
OUTDIR = os.environ.get('VT_OUT', '/root/vt')
N_FRAMES = int(os.environ.get('VT_N', '24'))

sys.path.insert(0, TAB)


def introspect():
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    lines = []
    lines.append(f"Sam3VideoModel: {Sam3VideoModel}")
    lines.append(f"Sam3VideoProcessor: {Sam3VideoProcessor}")
    for cls in (Sam3VideoProcessor,):
        lines.append(f"\n== {cls.__name__} 公开方法 ==")
        lines.append(", ".join(n for n in dir(cls) if not n.startswith('_')))
    try:
        lines.append("\n== Sam3VideoProcessor.__call__ 签名 ==")
        lines.append(str(inspect.signature(Sam3VideoProcessor.__call__)))
    except Exception as e:
        lines.append(f"(取签名失败: {e})")
    try:
        lines.append("\n== Sam3VideoModel.forward 签名 ==")
        lines.append(str(inspect.signature(Sam3VideoModel.forward)))
    except Exception as e:
        lines.append(f"(取签名失败: {e})")
    # 也把 Sam2 的列出来作对照（若存在）
    try:
        from transformers import Sam2VideoProcessor
        lines.append("\n== Sam2VideoProcessor.__call__ 签名（对照） ==")
        lines.append(str(inspect.signature(Sam2VideoProcessor.__call__)))
    except Exception:
        pass
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, 'introspect.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    print("\n".join(lines), flush=True)


def main():
    import torch
    from PIL import Image
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    print('==== 步骤 A：API 自省 ====', flush=True)
    introspect()

    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    print('\n==== 步骤 B：加载模型 ====', flush=True)
    proc = Sam3VideoProcessor.from_pretrained(SAM_PATH)
    model = Sam3VideoModel.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()
    print('模型加载完成', flush=True)

    from datasets.scanref import load_bboxes, read_axis_alignment
    from agent.tools.diag_candidates import _load_info, _frame_points, _mask_to_np

    def true_class(scene, oid):
        ply = os.path.join(DATA, scene, scene + '_vh_clean_2.ply')
        segs = os.path.join(DATA, scene, scene + '_vh_clean_2.0.010000.segs.json')
        agg = os.path.join(DATA, scene, scene + '.aggregation.json')
        axis = read_axis_alignment(os.path.join(DATA, scene, scene + '.txt'))
        labels, _ = load_bboxes(ply, segs, agg, axis)
        return labels[oid] if 0 <= oid < len(labels) else None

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

    os.makedirs(OUTDIR, exist_ok=True)
    fout = open(os.path.join(OUTDIR, 'result.jsonl'), 'w', encoding='utf-8')

    for n, idx in enumerate(idx_list, 1):
        a = anno[idx]
        scene, oid, gt = a['scene_id'], int(a['object_id']), a['gt_bbox']
        cls = true_class(scene, oid)
        if not cls:
            continue
        frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
        if not frames:
            continue
        step = max(1, len(frames) // N_FRAMES)
        picked = frames[::step][:N_FRAMES]
        imgs = [Image.open(f).convert('RGB') for f in picked]
        info = _load_info(os.path.join(DATA, scene, scene + '.txt'))

        # 逐帧反投影点（与掩码对齐用）
        fpts = []
        for f in picked:
            fp = _frame_points(f, info, DATA, scene)
            fpts.append(fp)

        out = None
        # 尝试多种调用形态
        attempts = [
            ('videos+text', dict(videos=imgs, text=cls)),
            ('video+text', dict(video=imgs, text=cls)),
            ('videos+text_list', dict(videos=imgs, text=[cls])),
            ('videos_only', dict(videos=imgs)),
        ]
        for name, kw in attempts:
            try:
                inputs = proc(**kw)
                if hasattr(inputs, 'to'):
                    inputs = inputs.to('cuda:0', dtype=torch.float16)
                with torch.no_grad():
                    o = model(**inputs)
                print(f'[vt] idx={idx} 形态 {name} 成功；输出字段: '
                      f"{[k for k in dir(o) if not k.startswith('_')][:20]}", flush=True)
                out = (name, o, inputs)
                break
            except Exception as e:
                print(f'[vt] idx={idx} 形态 {name} 失败: {type(e).__name__} {str(e)[:160]}', flush=True)

        if out is None:
            fout.write(json.dumps({'idx': idx, 'error': 'all_attempts_failed'}, ensure_ascii=False) + '\n')
            fout.flush()
            continue

        name, o, inputs = out
        # 尽量把输出落成可检查的结构
        dump = {}
        for k in ('pred_masks', 'masks', 'object_ids', 'scores', 'pred_scores', 'video_ids'):
            v = getattr(o, k, None)
            if v is None:
                continue
            try:
                t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
                dump[k] = {'shape': list(t.shape), 'dtype': str(t.dtype)}
            except Exception:
                dump[k] = {'type': type(v).__name__}
        rec = {'idx': idx, 'cls': cls, 'api': name, 'outputs': dump}
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fout.flush()
        print(f'[vt] idx={idx} 输出结构: {json.dumps(dump, ensure_ascii=False)[:400]}', flush=True)

    fout.close()
    print('[vt] DONE', flush=True)


if __name__ == '__main__':
    main()
