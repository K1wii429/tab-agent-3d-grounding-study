#!/bin/bash
# 最终版：build_wheels -> aria2 逐个下载 -> 离线装 torch -> 补 plotly/dash -> 验证
VENV=/root/autodl-tmp/tabenv
export TMPDIR=/root/autodl-tmp/tmp
mkdir -p "$TMPDIR" /root/wheels

echo "=== 1. 生成 URL 清单 ==="
"$VENV/bin/python" /root/autodl-tmp/tab_cloud/build_wheels.py 2>&1 | tail -4
echo "清单行数: $(wc -l < /root/urls.tsv)"

echo "=== 2. aria2 下载轮子 ==="
T0=$(date +%s)
while IFS=$'\t' read -r url fn; do
  [ -z "$url" ] && continue
  if [ -s "/root/wheels/$fn" ] && "$VENV/bin/python" -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).namelist()" "/root/wheels/$fn" 2>/dev/null; then
    echo "  skip $fn"; continue
  fi
  if aria2c -x16 -s16 -k1M -d /root/wheels -o "$fn" --allow-overwrite=true \
      --auto-file-renaming=false --console-log-level=error \
      --user-agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64)" \
      --timeout=60 --max-tries=3 "$url" >/dev/null 2>&1; then
    echo "  ok   $fn"
  else
    echo "  FAIL $fn"
  fi
done < /root/urls.tsv
echo "下载耗时 $(( $(date +%s) - T0 ))s，共 $(ls /root/wheels/*.whl 2>/dev/null | wc -l) 个轮子"

echo "=== 3. 离线安装 torch ==="
"$VENV/bin/pip" install --no-index --find-links /root/wheels \
  "torch==2.4.1" "torchvision==0.19.1" 2>&1 | tail -5

echo "=== 4. 补 plotly + dash（open3d 可视化依赖） ==="
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
export PIP_TRUSTED_HOST=mirrors.aliyun.com
"$VENV/bin/pip" install plotly dash 2>&1 | tail -3

echo "=== 5. 验证 ==="
"$VENV/bin/python" - <<'PYEOF'
import torch
print("torch", torch.__version__, torch.version.cuda, "cuda:", torch.cuda.is_available())
import transformers
print("transformers", transformers.__version__, "torch_available:", transformers.utils.is_torch_available())
from transformers import Sam3Model, Sam3Processor
print("Sam3 import OK")
import open3d, cv2, scipy, numpy
print("open3d", open3d.__version__, "cv2", cv2.__version__, "numpy", numpy.__version__)
PYEOF
echo "FINAL_ENV_DONE"
