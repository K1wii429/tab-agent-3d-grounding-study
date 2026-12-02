#!/bin/bash
VENV=/root/autodl-tmp/tabenv
W2=/root/wheels2
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
export PYTHONPATH=/root/autodl-tmp/tab_cloud

echo "=== 补 nvidia-nvjitlink-cu12 ==="
"$VENV/bin/python" - <<'PY'
import sys
sys.path.insert(0, "/root/autodl-tmp/tab_cloud")
from packaging.requirements import Requirement
import build_from_meta2 as B

for spec in ["nvidia-nvjitlink-cu12>=12.1.55"]:
    got = B.pick(Requirement(spec))
    if not got:
        print("MISS", spec); sys.exit(1)
    key, url, fn, ver = got
    print(f"{spec} -> {ver} {fn}")
    open("/root/urls4.tsv", "a").write(f"{url}\t{fn}\n")
PY

while IFS=$'\t' read -r url fn; do
  [ -z "$url" ] && continue
  aria2c -x16 -s16 -k1M -d "$W2" -o "$fn" --allow-overwrite=true \
    --auto-file-renaming=false --console-log-level=error --user-agent="$UA" "$url" >/dev/null 2>&1 \
    && echo "  ok $fn" || echo "  FAIL $fn"
done < /root/urls4.tsv

echo "=== 安装 ==="
"$VENV/bin/pip" install --no-index --find-links "$W2" "torch==2.4.1" "torchvision==0.19.1" 2>&1 | tail -5

echo "=== 验证 ==="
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
