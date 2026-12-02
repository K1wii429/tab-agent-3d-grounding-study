#!/bin/bash
# 启动 vLLM 推理服务：Qwen3-VL-8B-Instruct-AWQ-4bit（int4, 7.5GB）
# util 0.55 (~13.5GB) 给 SAM3 fp16 (4.4GB) + 激活留足空间，全流程 GPU 化
# 在 tmux 里跑: tmux new -s vllm 'bash run_vllm.sh'
set -e
source /root/autodl-tmp/vllm-env/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL_DIR=/root/autodl-tmp/models/qwen3-vl-8b-awq

exec vllm serve "$MODEL_DIR" \
  --served-model-name qwen3-vl-8b-awq \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.55 \
  --kv-cache-dtype fp8 \
  --max-num-seqs 4 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 32, "video": 0}' \
  --trust-remote-code
