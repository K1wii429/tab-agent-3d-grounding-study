#!/bin/bash
# 批量 aria2 下载 torch 2.4.1 全依赖 -> 离线安装（修正版）
pkill -f "[p]ip install" 2>/dev/null || true
sleep 3
VENV=/root/autodl-tmp/tabenv
export TMPDIR=/root/autodl-tmp/tmp
rm -f /root/wheels/torch-2.8.0*.whl /root/wheels/torchvision-0.23.0*.whl

echo "=== 生成下载清单 ==="
"$VENV/bin/python" /root/autodl-tmp/tab_cloud/build_wheels.py 2>&1 | tail -6
grep -c '^http' /root/wheels2.txt

echo "=== aria2 批量下载 ==="
aria2c -i /root/wheels2.txt -x16 -s16 -k1M -j6 --console-log-level=warn \
  --summary-interval=15 2>&1 | tail -6
ls /root/wheels/*.whl | wc -l

echo "=== 离线安装 ==="
"$VENV/bin/pip" install --no-index --find-links /root/wheels \
  "torch==2.4.1" "torchvision==0.19.1" plotly 2>&1 | tail -8
echo "TORCH_INSTALL_DONE"

echo "=== 验证 ==="
"$VENV/bin/python" - <<'PYEOF'
import torch
print("torch", torch.__version__, torch.version.cuda, "cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
import transformers
print("transformers", transformers.__version__, "torch available:", transformers.utils.is_torch_available())
from transformers import Sam3Model, Sam3Processor
print("Sam3 import OK")
import open3d, cv2, scipy, numpy
print("open3d", open3d.__version__, "cv2", cv2.__version__, "scipy", scipy.__version__, "numpy", numpy.__version__)
PYEOF
echo "TORCH_ENV_DONE"
