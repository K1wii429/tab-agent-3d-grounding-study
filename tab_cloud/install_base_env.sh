#!/bin/bash
# 利用基础镜像自带 torch 2.1.2，只装 transformers/open3d 等
pkill -f "[p]ip install torch" 2>/dev/null || true
sleep 2
VENV=/root/autodl-tmp/tabenv
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn

rm -rf "$VENV"
/root/miniconda3/bin/python -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install -q --upgrade pip

"$VENV/bin/pip" install "transformers==5.4.0" open3d qwen_vl_utils natsort psutil ninja packaging scipy opencv-python-headless pydantic accelerate 2>&1 | tail -6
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
    print("Sam3 import FAIL:", type(e).__name__, e)
import open3d, numpy, cv2
print("open3d", open3d.__version__, "numpy", numpy.__version__, "cv2", cv2.__version__)
PYEOF
echo "BASE_ENV_DONE"
