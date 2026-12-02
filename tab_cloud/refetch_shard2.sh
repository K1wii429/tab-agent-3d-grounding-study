#!/bin/bash
# 重拉被磁盘满截断的 shard 2（aria2 断点续传）
set -e
export PATH=/root/miniconda3/bin:$PATH
D=/root/autodl-tmp/models/qwen3-vl-30b-awq
cd $D
rm -f model-00002-of-00004.safetensors model-00002-of-00004.safetensors.aria2
URLS=(
  "https://hf-mirror.com/cpatonn/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit/resolve/main/model-00002-of-00004.safetensors"
  "https://modelscope.cn/models/cpatonn/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit/resolve/master/model-00002-of-00004.safetensors"
)
for U in "${URLS[@]}"; do
  echo "尝试: $U"
  if aria2c -x 16 -s 16 -c --max-tries=20 --retry-wait=5 -o model-00002-of-00004.safetensors "$U"; then
    echo "OK from $U"
    break
  fi
  echo "失败，换源"
done
echo "=== 校验 ==="
ls -la $D/model-00002-of-00004.safetensors
