#!/bin/bash
# 用 aria2 多连接下载 torch/torchvision 轮子，再从本地安装
set -x
export DEBIAN_FRONTEND=noninteractive
which aria2c >/dev/null 2>&1 || apt-get install -y -qq aria2 > /dev/null 2>&1

BASE=https://pypi.tuna.tsinghua.edu.cn
mkdir -p /root/wheels

dl() {  # $1=包名  $2=文件名  $3=hash目录
  f="$2"
  if [ -s "/root/wheels/$f" ]; then echo "  $f 已存在"; return; fi
  idx=$(curl -s --max-time 30 "$BASE/simple/$1/")
  rel=$(echo "$idx" | grep -o '\.\./\.\./packages/[^"#]*'"$f" | head -1)
  url="$BASE${rel#../..}"
  echo "  url=$url"
  aria2c -x16 -s16 -k1M --console-log-level=warn --summary-interval=10 \
    -d /root/wheels -o "$f" "$url" > /root/aria_$1.log 2>&1
  ls -la "/root/wheels/$f"
}

dl torch "torch-2.8.0-cp310-cp310-manylinux_2_28_x86_64.whl"
dl torchvision "torchvision-0.23.0-cp310-cp310-manylinux_2_28_x86_64.whl"

echo "=== 安装 torch ==="
export PIP_INDEX_URL=$BASE/simple
export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
/root/autodl-tmp/vllm-env/bin/pip install --no-deps /root/wheels/torch-2.8.0-cp310-cp310-manylinux_2_28_x86_64.whl
/root/autodl-tmp/vllm-env/bin/pip install --no-deps /root/wheels/torchvision-0.23.0-cp310-cp310-manylinux_2_28_x86_64.whl
# torch 的运行时依赖（nvidia-* 等）
/root/autodl-tmp/vllm-env/bin/pip install "torch==2.8.0" "torchvision==0.23.0" 2>&1 | tail -5
echo "TORCH_STAGE_DONE"

/root/autodl-tmp/vllm-env/bin/pip install "transformers==5.4.0" open3d qwen_vl_utils natsort psutil ninja packaging "numpy==1.26.4" accelerate scipy opencv-python-headless pydantic 2>&1 | tail -8
echo "DEPS_STAGE_DONE"

echo "=== VERIFY ==="
/root/autodl-tmp/vllm-env/bin/python - <<'PYEOF'
import torch, transformers, open3d, numpy
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__)
from transformers import Sam3Model
print("Sam3 OK")
print("open3d", open3d.__version__, "numpy", numpy.__version__)
PYEOF
echo "ENV_INSTALL_DONE"
