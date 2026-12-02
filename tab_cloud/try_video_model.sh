#!/bin/bash
# 试探：能否用本地 sam3 权重加载视频追踪模型
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import torch, traceback
from transformers import Sam3VideoModel, Sam3VideoProcessor

print('--- 尝试 1：从本地 sam3 目录加载视频模型 ---')
try:
    m = Sam3VideoModel.from_pretrained('/root/autodl-tmp/models/sam3', dtype=torch.float16)
    print('✅ 加载成功:', type(m).__name__)
except Exception as e:
    print('❌ 失败:', type(e).__name__, str(e)[:300])

print('--- 尝试 2：探测 HF 上是否有 video 权重 ---')
try:
    from huggingface_hub import list_repo_files
    for repo in ('facebook/sam3', 'facebook/sam3-video', 'facebook/sam2.1-hiera-large'):
        try:
            fs = list_repo_files(repo)
            print(f'{repo}: {len(fs)} 个文件；含 model.safetensors={"model.safetensors" in fs}')
        except Exception as e:
            print(f'{repo}: {type(e).__name__} {str(e)[:80]}')
except Exception as e:
    print('hub 不可用:', e)
PY
