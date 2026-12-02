#!/bin/bash
# 逐个 aria2 下载轮子（最简形式，先验证单文件）
VENV=/root/autodl-tmp/tabenv
export TMPDIR=/root/autodl-tmp/tmp
mkdir -p /root/wheels

echo "=== 单文件验证（torch 轮子，前 60 秒） ==="
URL=$(grep -m1 'torch-2.4.1-' /root/urls.tsv | cut -f1)
echo "url=$URL"
timeout 60 aria2c -x16 -s16 -k1M -d /root/wheels \
  -o torch-2.4.1-cp310-cp310-manylinux1_x86_64.whl "$URL" 2>&1 | tail -6
ls -la /root/wheels/torch-2.4.1* 2>/dev/null

echo "=== 批量下载（跳过已完整的） ==="
while IFS=$'\t' read -r url fn; do
  [ -z "$url" ] && continue
  if [ -s "/root/wheels/$fn" ]; then
    # 校验完整性：whl 是 zip，能打开即可
    "$VENV/bin/python" -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).namelist()" "/root/wheels/$fn" 2>/dev/null && continue
  fi
  aria2c -x16 -s16 -k1M -d /root/wheels -o "$fn" --allow-overwrite=true \
    --auto-file-renaming=false --console-log-level=warn "$url" >/dev/null 2>&1 \
    && echo "  ok  $fn" || echo "  FAIL $fn"
done < /root/urls.tsv
ls /root/wheels/*.whl | wc -l
echo "DOWNLOAD_DONE"

echo "=== 离线安装 ==="
"$VENV/bin/pip" install --no-index --find-links /root/wheels \
  "torch==2.4.1" "torchvision==0.19.1" plotly 2>&1 | tail -6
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
PYEOF
echo "TORCH_ENV_DONE"
