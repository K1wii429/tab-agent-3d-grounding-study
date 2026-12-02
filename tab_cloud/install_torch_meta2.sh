#!/bin/bash
# 干净目录安装 torch 2.4.1（正确版本依赖）
VENV=/root/autodl-tmp/tabenv
export TMPDIR=/root/autodl-tmp/tmp
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
W2=/root/wheels2
mkdir -p "$W2"
cp -n /root/wheels/torch-2.4.1-*.whl "$W2"/ 2>/dev/null
cp -n /root/wheels/torchvision-0.19.1-*.whl "$W2"/ 2>/dev/null
cp -n /root/wheels/open3d-*.whl "$W2"/ 2>/dev/null

echo "=== 1. 解析依赖 ==="
"$VENV/bin/python" /root/autodl-tmp/tab_cloud/build_from_meta2.py 2>&1 | tail -24
echo "清单: $(wc -l < /root/urls3.tsv 2>/dev/null)"

echo "=== 2. aria2 下载 ==="
T0=$(date +%s)
while IFS=$'\t' read -r url fn; do
  [ -z "$url" ] && continue
  if [ -s "$W2/$fn" ]; then echo "  skip $fn"; continue; fi
  aria2c -x16 -s16 -k1M -d "$W2" -o "$fn" --allow-overwrite=true \
    --auto-file-renaming=false --console-log-level=error --user-agent="$UA" \
    --timeout=60 --max-tries=3 "$url" >/dev/null 2>&1 \
    && echo "  ok   $fn" || echo "  FAIL $fn"
done < /root/urls3.tsv
echo "下载耗时 $(( $(date +%s) - T0 ))s"

echo "=== 3. 安装 ==="
"$VENV/bin/pip" install --no-index --find-links "$W2" \
  "torch==2.4.1" "torchvision==0.19.1" 2>&1 | tail -6

echo "=== 4. 验证 ==="
"$VENV/bin/python" - <<'PYEOF'
import torch
print("torch", torch.__version__, torch.version.cuda, "cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
import transformers
print("transformers", transformers.__version__, "torch_available:", transformers.utils.is_torch_available())
from transformers import Sam3Model, Sam3Processor
print("Sam3 import OK")
import open3d, cv2, numpy
print("open3d", open3d.__version__, "numpy", numpy.__version__)
PYEOF
echo "TORCH_OK"
