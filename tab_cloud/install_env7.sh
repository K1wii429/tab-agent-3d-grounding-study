#!/bin/bash
# TMPDIR 指到数据盘（nvme）后重装依赖
pkill -f "[p]ip install" 2>/dev/null || true
sleep 2
VENV=/root/autodl-tmp/tabenv
export TMPDIR=/root/autodl-tmp/tmp
mkdir -p "$TMPDIR"
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
export PIP_TRUSTED_HOST=mirrors.aliyun.com
export PIP_PROGRESS_BAR=off
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "=== 磁盘测速（system vs data）==="
dd if=/dev/zero of=/tmp/ddtest bs=1M count=100 oflag=direct 2>&1 | tail -1
dd if=/dev/zero of=/root/autodl-tmp/ddtest bs=1M count=100 oflag=direct 2>&1 | tail -1
rm -f /tmp/ddtest /root/autodl-tmp/ddtest

echo "=== 安装 ==="
time "$VENV/bin/pip" install "numpy==1.26.4" "transformers==5.4.0" qwen_vl_utils natsort psutil ninja packaging scipy opencv-python-headless pydantic accelerate 2>&1 | tail -10
echo "DEPS_DONE"

"$VENV/bin/python" - <<'PYEOF'
import torch
print("torch", torch.__version__, torch.version.cuda, "cuda:", torch.cuda.is_available())
import transformers, numpy
print("transformers", transformers.__version__, "numpy", numpy.__version__)
try:
    from transformers import Sam3Model, Sam3Processor
    print("Sam3 import OK")
except Exception as e:
    print("Sam3 import FAIL:", type(e).__name__, str(e)[:250])
import open3d, cv2
print("open3d", open3d.__version__, "cv2", cv2.__version__)
PYEOF
echo "BASE_ENV_DONE"
