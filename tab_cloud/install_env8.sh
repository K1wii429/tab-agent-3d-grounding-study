#!/bin/bash
# 按项目 requirements 锁版本安装（避免 pip 版本回溯）
pkill -f "[p]ip install" 2>/dev/null || true
sleep 3
VENV=/root/autodl-tmp/tabenv
export TMPDIR=/root/autodl-tmp/tmp
mkdir -p "$TMPDIR"
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
export PIP_TRUSTED_HOST=mirrors.aliyun.com
export PIP_PROGRESS_BAR=off
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "=== 安装（版本锁定） ==="
"$VENV/bin/pip" install \
  "numpy==1.26.4" \
  "transformers==5.4.0" \
  "opencv-python-headless==4.10.0.84" \
  "pydantic" \
  "scipy" \
  "qwen_vl_utils" \
  "psutil" "ninja" "packaging" \
  --prefer-binary > /root/pip_install.log 2>&1
RC=$?
echo "pip rc=$RC"
tail -12 /root/pip_install.log
echo "DEPS_DONE"

echo "=== 验证 ==="
"$VENV/bin/python" - <<'PYEOF'
import torch
print("torch", torch.__version__, torch.version.cuda, "cuda:", torch.cuda.is_available())
import numpy, transformers
print("numpy", numpy.__version__, "transformers", transformers.__version__)
try:
    from transformers import Sam3Model, Sam3Processor
    print("Sam3 import OK")
except Exception as e:
    print("Sam3 import FAIL:", type(e).__name__, str(e)[:250])
import open3d, cv2, scipy, pydantic
print("open3d", open3d.__version__, "cv2", cv2.__version__, "scipy", scipy.__version__)
from qwen_vl_utils import process_vision_info
print("qwen_vl_utils OK")
PYEOF
echo "BASE_ENV_DONE"
