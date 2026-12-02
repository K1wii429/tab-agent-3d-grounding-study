#!/bin/bash
# 装 torch 2.4.1（transformers 5.4 最低要求）+ plotly（open3d 可视化依赖）
VENV=/root/autodl-tmp/tabenv
export TMPDIR=/root/autodl-tmp/tmp
mkdir -p "$TMPDIR"
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
export PIP_TRUSTED_HOST=mirrors.aliyun.com
export PIP_PROGRESS_BAR=off
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "=== 装 torch 2.4.1（含 nvidia 依赖，约 2.5GB） ==="
"$VENV/bin/pip" install "torch==2.4.1" "torchvision==0.19.1" > /root/pip_torch.log 2>&1
echo "torch rc=$? "
tail -4 /root/pip_torch.log

echo "=== plotly ==="
"$VENV/bin/pip" install plotly > /root/pip_plotly.log 2>&1
echo "plotly rc=$?"

echo "=== 验证 ==="
"$VENV/bin/python" - <<'PYEOF'
import torch
print("torch", torch.__version__, torch.version.cuda, "cuda:", torch.cuda.is_available())
import transformers, numpy
print("transformers", transformers.__version__, "numpy", numpy.__version__)
print("transformers 是否启用 torch:", transformers.utils.is_torch_available())
from transformers import Sam3Model, Sam3Processor
print("Sam3 import OK")
import open3d, cv2, scipy
print("open3d", open3d.__version__, "cv2", cv2.__version__, "scipy", scipy.__version__)
PYEOF
echo "TORCH_ENV_DONE"
