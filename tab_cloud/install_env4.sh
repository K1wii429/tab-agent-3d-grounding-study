#!/bin/bash
# open3d 轮子单独用 aria2 多连接下载，其余依赖继续用 pip
pkill -f "[p]ip install" 2>/dev/null || true
sleep 2
BASE=https://pypi.tuna.tsinghua.edu.cn
export PIP_INDEX_URL=$BASE/simple
export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
VENV=/root/autodl-tmp/tabenv
mkdir -p /root/wheels

rel=$(curl -s --max-time 30 "$BASE/simple/open3d/" | grep -o '\.\./\.\./packages/[^"#]*open3d-0.20.0-cp310-cp310-manylinux_2_35_x86_64\.whl' | head -1)
url="$BASE${rel#../..}"
echo "open3d url: $url"
aria2c -x16 -s16 -k1M --console-log-level=warn --summary-interval=10 \
  -d /root/wheels -o open3d-0.20.0-cp310-cp310-manylinux_2_35_x86_64.whl "$url" 2>&1 | tail -3
ls -la /root/wheels/open3d*.whl

echo "=== 安装 open3d ==="
"$VENV/bin/pip" install --no-deps /root/wheels/open3d-0.20.0-cp310-cp310-manylinux_2_35_x86_64.whl 2>&1 | tail -3

echo "=== 安装其余依赖 ==="
"$VENV/bin/pip" install "transformers==5.4.0" qwen_vl_utils natsort psutil ninja packaging scipy opencv-python-headless pydantic accelerate 2>&1 | tail -6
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
    print("Sam3 import FAIL:", type(e).__name__, str(e)[:300])
try:
    import open3d, numpy, cv2
    print("open3d", open3d.__version__, "numpy", numpy.__version__, "cv2", cv2.__version__)
except Exception as e:
    print("open3d FAIL:", type(e).__name__, str(e)[:300])
PYEOF
echo "BASE_ENV_DONE"
