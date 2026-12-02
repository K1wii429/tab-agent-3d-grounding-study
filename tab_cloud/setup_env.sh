#!/bin/bash
# 云端一键环境安装（在 AutoDL 实例内运行，约 20-40 分钟，多数是下载时间）
# 前置: 已把 tab_cloud 整个文件夹上传到 /root/autodl-tmp/tab_cloud
set -e
export PATH=/root/miniconda3/bin:$PATH
source /etc/network_turbo 2>/dev/null || true   # AutoDL 学术加速
cd /root/autodl-tmp

echo "=== [1/5] 克隆 TAB-Agent 并应用补丁 ==="
[ -d tab-agent ] || git clone https://github.com/WHB139426/TAB-Agent.git tab-agent
bash /root/autodl-tmp/tab_cloud/patches/apply_patches.sh /root/autodl-tmp/tab-agent

echo "=== [2/5] TAB 运行环境（系统 python，注意 requirements 会装 CUDA 版 torch）==="
cd /root/autodl-tmp/tab-agent
pip install -r requirements.txt
pip install scipy

echo "=== [3/5] vLLM 独立 venv（避免与 TAB 的 transformers 5.4 冲突）==="
python -m venv /root/autodl-tmp/vllm-env
source /root/autodl-tmp/vllm-env/bin/activate
pip install -U vllm
deactivate

echo "=== [4/5] 下载 Qwen3-VL-32B 量化权重（~18GB，ModelScope 直连快）==="
pip install -U modelscope
mkdir -p /root/autodl-tmp/models
if [ ! -f /root/autodl-tmp/models/qwen3-vl-32b-awq/config.json ]; then
  modelscope download --model Qwen/Qwen3-VL-32B-Instruct-AWQ \
    --local_dir /root/autodl-tmp/models/qwen3-vl-32b-awq \
  || modelscope download --model Qwen/Qwen3-VL-32B-Instruct-GPTQ-Int4 \
    --local_dir /root/autodl-tmp/models/qwen3-vl-32b-awq
fi

echo "=== [5/5] 下载 SAM3 权重（~3.4GB，ModelScope 镜像，HF 上是 gated）==="
if [ ! -f /root/autodl-tmp/models/sam3/model.safetensors ]; then
  modelscope download --model facebook/sam3 \
    --local_dir /root/autodl-tmp/models/sam3 \
    model.safetensors config.json processor_config.json special_tokens_map.json \
    tokenizer.json tokenizer_config.json vocab.json merges.txt
fi

echo ""
echo "✅ 环境安装完成。目录:"
echo "  /root/autodl-tmp/tab-agent        代码(已打补丁)"
echo "  /root/autodl-tmp/vllm-env         vLLM 独立环境"
echo "  /root/autodl-tmp/models/qwen3-vl-32b-awq   量化 32B 权重"
echo "  /root/autodl-tmp/models/sam3      SAM3 权重"
