#!/bin/bash
# 权重收尾：校验 -> 释放 .git 空间 -> SAM3
set -e
export PATH=/root/miniconda3/bin:$PATH
source /etc/network_turbo 2>/dev/null || true

echo "=== 校验 AWQ 权重 ==="
python - <<'PYEOF'
import json, glob, os
dest = "/root/autodl-tmp/models/qwen3-vl-32b-awq"
cfg = json.load(open(os.path.join(dest, "config.json")))
qc = cfg.get("quantization_config", {})
print("quant_method:", qc.get("quant_method"), "| bits:", qc.get("bits"))
shards = sorted(glob.glob(os.path.join(dest, "model-*.safetensors")))
total = sum(os.path.getsize(f) for f in shards)
print(f"shards: {len(shards)}, 总大小: {total/1e9:.2f} GB")
assert qc.get("quant_method") == "awq" and int(qc.get("bits", 0)) == 4
assert len(shards) == 7 and total > 18e9
print("AWQ int4 全部校验通过")
PYEOF

echo "=== 删除 .git 释放空间（权重已校验，不再需要仓库历史）==="
rm -rf /root/autodl-tmp/models/qwen3-vl-32b-awq/.git
df -h /root/autodl-tmp | tail -1

echo "=== SAM3 权重（ModelScope）==="
if [ ! -f /root/autodl-tmp/models/sam3/model.safetensors ]; then
  pip install -U modelscope -q
  modelscope download --model facebook/sam3 --local_dir /root/autodl-tmp/models/sam3 \
    model.safetensors config.json processor_config.json special_tokens_map.json \
    tokenizer.json tokenizer_config.json vocab.json merges.txt
fi
ls -la /root/autodl-tmp/models/sam3/ | head -6
echo "✅ 权重全部就绪"
df -h /root/autodl-tmp | tail -1
