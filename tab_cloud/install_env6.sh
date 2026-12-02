#!/bin/bash
# 离线安装：pip 只做依赖解析（拿 URL），aria2 多连接批量下轮子，再本地安装
pkill -f "[p]ip install" 2>/dev/null || true
sleep 2
VENV=/root/autodl-tmp/tabenv
IDX=https://mirrors.aliyun.com/pypi/simple
PKGS="transformers==5.4.0 qwen_vl_utils natsort psutil ninja packaging scipy opencv-python-headless pydantic accelerate"

echo "=== 1. 解析依赖（不下载） ==="
"$VENV/bin/pip" install --dry-run --quiet --report /root/report.json \
  --index-url "$IDX" --trusted-host mirrors.aliyun.com $PKGS 2>&1 | tail -5
ls -la /root/report.json

echo "=== 2. 提取 URL ==="
"$VENV/bin/python" - <<'PY'
import json
rep = json.load(open("/root/report.json"))
lines, names = [], []
for it in rep.get("install", []):
    url = it.get("download_info", {}).get("url")
    if not url:
        continue
    fn = url.split("/")[-1].split("#")[0]
    lines.append(f"{url}\n  out={fn}\ndir=/root/wheels")
    names.append(it["metadata"]["name"] + "==" + it["metadata"]["version"])
open("/root/wheels.txt", "w").write("\n".join(lines) + "\n")
open("/root/pkgs.txt", "w").write("\n".join(names) + "\n")
print(f"{len(lines)} 个包")
print("\n".join(names))
PY

echo "=== 3. aria2 批量下载 ==="
aria2c -i /root/wheels.txt -x16 -s16 -k1M -j8 --console-log-level=warn \
  --summary-interval=20 --auto-file-renaming=false --allow-overwrite=true 2>&1 | tail -4
ls /root/wheels | wc -l

echo "=== 4. 本地安装 ==="
"$VENV/bin/pip" install --no-index --find-links /root/wheels $PKGS 2>&1 | tail -6
echo "DEPS_DONE"

echo "=== 5. 验证 ==="
"$VENV/bin/python" - <<'PYEOF'
import torch
print("torch", torch.__version__, torch.version.cuda, "cuda:", torch.cuda.is_available())
import transformers
print("transformers", transformers.__version__)
try:
    from transformers import Sam3Model, Sam3Processor
    print("Sam3 import OK")
except Exception as e:
    print("Sam3 import FAIL:", type(e).__name__, str(e)[:250])
import open3d, numpy, cv2
print("open3d", open3d.__version__, "numpy", numpy.__version__, "cv2", cv2.__version__)
PYEOF
echo "BASE_ENV_DONE"
