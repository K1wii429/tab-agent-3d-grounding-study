#!/bin/bash
# 修正：shard1 内容从未下载成功（此前 mv 的对象实为 shard2 内容）。从 hf-mirror 拉真 shard1。
set -e
export PATH=/root/miniconda3/bin:$PATH
D=/root/autodl-tmp/models/qwen3-vl-30b-awq
cd $D
rm -f model-00001-of-00004.safetensors.aria2
mv model-00001-of-00004.safetensors /tmp/wrong_shard1.safetensors
aria2c -x 16 -s 16 -c --max-tries=20 --retry-wait=5 \
  -o model-00001-of-00004.safetensors \
  "https://hf-mirror.com/cpatonn/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit/resolve/main/model-00001-of-00004.safetensors"
rm -f /tmp/wrong_shard1.safetensors
echo "=== 覆盖校验 ==="
/root/miniconda3/bin/python /tmp/vc.py
