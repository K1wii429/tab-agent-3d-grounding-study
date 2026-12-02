#!/bin/bash
echo "== base python torch =="
/root/miniconda3/bin/python - <<'PY'
try:
    import torch
    print("BASE torch", torch.__version__, torch.version.cuda, "cuda_avail", torch.cuda.is_available())
except Exception as e:
    print("BASE no torch:", type(e).__name__, e)
PY
echo "== base pip 相关包 =="
/root/miniconda3/bin/pip list 2>/dev/null | grep -iE 'torch|transformers|open3d|^numpy'
echo "== venv 现状 =="
du -sm /root/autodl-tmp/vllm-env 2>/dev/null
ls /root/autodl-tmp/vllm-env/lib/python3.10/site-packages 2>/dev/null | grep -cE 'nvidia|torch'
echo "== env2 尾部 =="
tail -4 /root/env2.log
