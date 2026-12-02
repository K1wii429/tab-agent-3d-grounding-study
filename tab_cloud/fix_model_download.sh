#!/bin/bash
# 修正量化权重下载：ModelScope 无官方 AWQ -> 用 hf-mirror 拉社区 AWQ（QuantTrio）
# 并补装 SAM3（setup_env.sh 在 step4 失败后未执行到 step5）
set -e
export PATH=/root/miniconda3/bin:$PATH
source /etc/network_turbo 2>/dev/null || true
export HF_ENDPOINT=https://hf-mirror.com
# 注意: 不要升级 huggingface_hub —— hub 1.x + hf-xet 与本机 httpx2 不兼容（E3020 崩溃源）

echo "=== [1/2] 下载 Qwen3-VL-32B-Instruct-AWQ (~18GB) ==="
python - <<'PYEOF'
from huggingface_hub import snapshot_download
import os
dest = "/root/autodl-tmp/models/qwen3-vl-32b-awq"
os.makedirs(dest, exist_ok=True)
p = snapshot_download("QuantTrio/Qwen3-VL-32B-Instruct-AWQ", local_dir=dest,
                      max_workers=8)
print("done:", p)
PYEOF

echo "=== 校验 AWQ 配置 ==="
python - <<'PYEOF'
import json
cfg = json.load(open("/root/autodl-tmp/models/qwen3-vl-32b-awq/config.json"))
qc = cfg.get("quantization_config", {})
print("quant_method:", qc.get("quant_method"), "| bits:", qc.get("bits"))
assert qc.get("quant_method") == "awq" and int(qc.get("bits", 0)) == 4, "不是 AWQ int4！"
print("AWQ int4 校验通过")
PYEOF

echo "=== [2/2] 下载 SAM3 权重 ==="
if [ ! -f /root/autodl-tmp/models/sam3/model.safetensors ]; then
  python - <<'PYEOF'
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download
# HF 官方 facebook/sam3 是 gated；ModelScope 镜像同名可用
try:
    p = snapshot_download("facebook/sam3", local_dir="/root/autodl-tmp/models/sam3",
                          allow_patterns=["config.json","model.safetensors","processor_config.json",
                                          "special_tokens_map.json","tokenizer.json","tokenizer_config.json",
                                          "vocab.json","merges.txt"], max_workers=8)
    print("done:", p)
except Exception as e:
    print("HF 失败，改走 ModelScope:", e)
    from modelscope import snapshot_download as ms_download
    p = ms_download("facebook/sam3", local_dir="/root/autodl-tmp/models/sam3")
    print("done:", p)
PYEOF
fi

echo "✅ 权重全部就绪"
ls -la /root/autodl-tmp/models/qwen3-vl-32b-awq | head -5
ls -la /root/autodl-tmp/models/sam3 | head -5
