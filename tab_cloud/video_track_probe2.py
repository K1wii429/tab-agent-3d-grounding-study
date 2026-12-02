# -*- coding: utf-8 -*-
"""视频追踪探针 2：摸清 Sam3Video 的「推理会话」接口

已确认（探针 1）：
    Sam3VideoProcessor.__call__(images=None, segmentation_maps=None, original_sizes=None, **kwargs)
    Sam3VideoModel.forward(inference_session, frame_idx=None, frame=None, reverse=False, **kwargs)
    Processor 有 init_video_session / add_text_prompt / postprocess_outputs

本脚本：
  A. 打印这三个方法的签名 + Sam3VideoInferenceSession 的字段
  B. 尝试创建会话（多种参数名）
  C. 尝试加文本提示（多种调用形态）
  D. 尝试送入一帧并打印输出结构
"""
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
N = int(os.environ.get('VT_N', '8'))

sys.path.insert(0, TAB)


def sig(o, name):
    try:
        return f"{name}{inspect.signature(getattr(o, name))}"
    except Exception as e:
        return f"{name}: <无法取签名 {e}>"


def main():
    import torch
    from PIL import Image
    from transformers import Sam3VideoModel, Sam3VideoProcessor, Sam3VideoInferenceSession

    print('==== A. 签名 ====', flush=True)
    lines = []
    for fn in ('init_video_session', 'add_text_prompt', 'postprocess_outputs'):
        lines.append(sig(Sam3VideoProcessor, fn))
    lines.append('\n== Sam3VideoInferenceSession ==')
    try:
        lines.append(str(inspect.signature(Sam3VideoInferenceSession.__init__)))
        lines.append('fields: ' + ', '.join(getattr(Sam3VideoInferenceSession, '__annotations__', {}).keys()))
    except Exception as e:
        lines.append(f'<{e}>')
    txt = '\n'.join(lines)
    print(txt, flush=True)
    os.makedirs(OUTDIR, exist_ok=True)
    open(os.path.join(OUTDIR, 'introspect2.txt'), 'w', encoding='utf-8').write(txt)

    print('\n==== 载入 ====', flush=True)
    proc = Sam3VideoProcessor.from_pretrained(SAM_PATH)
    model = Sam3VideoModel.from_pretrained(SAM_PATH, dtype=torch.float16).to('cuda:0')
    model.eval()

    idx = int(sys.argv[1].split(',')[0]) if len(sys.argv) > 1 else 107
    anno = {a['idx']: a for a in json.load(open('/root/anno_250_with_gt.json', encoding='utf-8'))}
    a = anno[idx]
    scene = a['scene_id']
    frames = sorted(os.listdir(os.path.join(FRAMES_ROOT, scene)))[:N]
    imgs = [Image.open(os.path.join(FRAMES_ROOT, scene, f)).convert('RGB') for f in frames]
    print(f'场景 {scene}，取 {len(imgs)} 帧', flush=True)

    print('\n==== B. 创建会话 ====', flush=True)
    sess = None
    for kw in ({'videos': imgs}, {'video': imgs}, {'images': imgs},
               {'videos': imgs, 'inference_device': 'cuda:0'},
               {'video': imgs, 'inference_device': 'cuda:0'}):
        name = ','.join(kw.keys())
        try:
            sess = proc.init_video_session(**kw)
            print(f'✅ 会话创建成功，参数={name}', flush=True)
            break
        except Exception as e:
            print(f'❌ {name}: {type(e).__name__} {str(e)[:160]}', flush=True)
    if sess is None:
        print('全部失败，停止', flush=True)
        return

    print('\n== 会话字段 ==', flush=True)
    attrs = [x for x in dir(sess) if not x.startswith('_')]
    print(', '.join(attrs[:40]), flush=True)
    for x in ('video', 'frames', 'num_frames', 'device', 'inference_device'):
        if hasattr(sess, x):
            v = getattr(sess, x)
            print(f'  {x}: {type(v).__name__}'
                  + (f' shape={list(v.shape)}' if isinstance(v, torch.Tensor) else ''), flush=True)

    print('\n==== C. 文本提示 ====', flush=True)
    tried = False
    for desc, fn in (
        ('proc.add_text_prompt(sess, text=cls)', lambda: proc.add_text_prompt(sess, text=a['description'][:40])),
        ('proc.add_text_prompt(sess, cls)', lambda: proc.add_text_prompt(sess, a['object_name'])),
        ('sess.add_text(text=cls)', lambda: sess.add_text(text=a['object_name'])),
    ):
        try:
            r = fn()
            print(f'✅ {desc} -> {type(r).__name__}', flush=True)
            tried = True
            break
        except Exception as e:
            print(f'❌ {desc}: {type(e).__name__} {str(e)[:140]}', flush=True)
    if not tried:
        print('(文本提示全部失败，后续需用点/框提示)', flush=True)

    print('\n==== D. 送一帧 ====', flush=True)
    try:
        inp = proc(images=[imgs[0]])
        print('  processor(images=[img]) keys:', list(inp.keys()), flush=True)
        frame_t = inp['pixel_values'] if 'pixel_values' in inp else None
        if frame_t is not None:
            frame_t = frame_t.to('cuda:0', dtype=torch.float16)
            with torch.no_grad():
                o = model(inference_session=sess, frame=frame_t, frame_idx=0)
            print('  forward 输出字段:', [k for k in dir(o) if not k.startswith('_')][:25], flush=True)
            for k in ('pred_masks', 'object_ids', 'scores', 'pred_scores', 'masks'):
                v = getattr(o, k, None)
                if v is None:
                    continue
                try:
                    t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
                    print(f'    {k}: shape={list(t.shape)} dtype={t.dtype}', flush=True)
                except Exception:
                    print(f'    {k}: {type(v).__name__}', flush=True)
    except Exception as e:
        import traceback
        print(f'  单帧失败: {type(e).__name__} {str(e)[:200]}', flush=True)
        traceback.print_exc()

    print('\n[vt2] DONE', flush=True)


if __name__ == '__main__':
    main()
