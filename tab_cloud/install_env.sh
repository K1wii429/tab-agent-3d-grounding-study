#!/bin/bash
# 重建 TAB 运行环境（锁定上次验证过的组合：torch 2.8.0 + transformers 5.4.0）
set -x
VENV=/root/autodl-tmp/vllm-env
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
export PIP_TRUSTED_HOST=mirrors.aliyun.com

rm -rf "$VENV"
/root/miniconda3/bin/python -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip

"$VENV/bin/pip" install "torch==2.8.0" "torchvision==0.23.0"
"$VENV/bin/pip" install "transformers==5.4.0" open3d qwen_vl_utils natsort psutil ninja packaging "numpy==1.26.4" accelerate scipy opencv-python-headless pydantic

echo "=== VERIFY ==="
"$VENV/bin/python" - <<'PYEOF'
import sys
print("python", sys.version.split()[0])
import torch
print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
import transformers
print("transformers", transformers.__version__)
from transformers import Sam3Model, Sam3Processor
print("Sam3 OK")
import open3d, numpy, cv2, PIL
print("open3d", open3d.__version__, "numpy", numpy.__version__, "cv2", cv2.__version__)
import qwen_vl_utils
print("qwen_vl_utils OK")
PYEOF
echo "ENV_INSTALL_DONE"
