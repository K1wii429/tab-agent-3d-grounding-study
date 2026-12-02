#!/bin/bash
# 方案 B：Gitee 镜像拉 Qwen3-VL-32B-Instruct-AWQ（国内直连），SAM3 走 ModelScope
set -e
export PATH=/root/miniconda3/bin:$PATH
pkill -f "snapshot_download" 2>/dev/null || true
pkill -f fix_model_download 2>/dev/null || true
sleep 2
source /etc/network_turbo 2>/dev/null || true

echo "=== [1/3] 安装 git-lfs ==="
(apt-get update -qq && apt-get install -y -qq git-lfs) || conda install -y git-lfs -q
git lfs install

echo "=== [2/3] Gitee 克隆 AWQ 权重 (~18GB LFS) ==="
DEST=/root/autodl-tmp/models/qwen3-vl-32b-awq
if [ ! -f "$DEST/config.json" ]; then
  rm -rf "$DEST"
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://gitee.com/hf-models/Qwen3-VL-32B-Instruct-AWQ.git "$DEST"
  cd "$DEST" && git lfs pull
fi

echo "=== 校验 ==="
ls -la "$DEST" | grep -E "safetensors|config" | head -10
python - <<'PYEOF'
import json, glob, os
dest = "/root/autodl-tmp/models/qwen3-vl-32b-awq"
cfg = json.load(open(os.path.join(dest, "config.json")))
qc = cfg.get("quantization_config", {})
print("quant_method:", qc.get("quant_method"), "| bits:", qc.get("bits"))
shards = glob.glob(os.path.join(dest, "model-*.safetensors"))
total = sum(os.path.getsize(f) for f in shards)
print(f"shards: {len(shards)}, 总大小: {total/1e9:.2f} GB")
assert qc.get("quant_method") == "awq" and int(qc.get("bits", 0)) == 4, "不是 AWQ int4！"
assert total > 15e9, "权重不完整！"
print("AWQ int4 校验通过")
PYEOF

echo "=== [3/3] SAM3 权重（ModelScope 国内直连）==="
if [ ! -f /root/autodl-tmp/models/sam3/model.safetensors ]; then
  pip install -U modelscope -q
  modelscope download --model facebook/sam3 --local_dir /root/autodl-tmp/models/sam3 \
    model.safetensors config.json processor_config.json special_tokens_map.json \
    tokenizer.json tokenizer_config.json vocab.json merges.txt
fi
ls -la /root/autodl-tmp/models/sam3 | head -5
echo "✅ 全部权重就绪"
