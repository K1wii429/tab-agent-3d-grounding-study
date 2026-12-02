#!/bin/bash
# 剩余依赖改用阿里云源安装
pkill -f "[p]ip install" 2>/dev/null || true
sleep 2
VENV=/root/autodl-tmp/tabenv
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
export PIP_TRUSTED_HOST=mirrors.aliyun.com

"$VENV/bin/pip" install "transformers==5.4.0" qwen_vl_utils natsort psutil ninja packaging scipy opencv-python-headless pydantic accelerate 2>&1 | tail -8
echo "DEPS_DONE"

"$VENV/bin/python" - <<'PYEOF'
import torch
print("torch", torch.__version__, torch.version.cuda, "cuda:", torch.cuda.is_available())
import transformers
print("transformers", transformers.__version__)
try:
    from transformers import Sam3Model, Sam3Processor
    print("Sam3 import OK")
except Exception as e:
    print("Sam3 import FAIL:", type(e).__name__, str(e)[:250])
import open3d, numpy, cv2
print("open3d", open3d.__version__, "numpy", numpy.__version__, "cv2", cv2.__version__)
PYEOF
echo "BASE_ENV_DONE"
