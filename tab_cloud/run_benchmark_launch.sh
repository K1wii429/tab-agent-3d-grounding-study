#!/bin/bash
# 评测启动脚本（在 tmux 里运行；vLLM 服务须已在另一个 tmux 窗口起来）
# 终极方案：vLLM 8B-AWQ util 0.55 + SAM3 fp16 GPU 批前向
# 用法: tmux new -s bench 'bash run_benchmark_launch.sh'
set -e
export DASHSCOPE_BASE_URL=http://127.0.0.1:8000/v1
export DASHSCOPE_API_KEY=local
export TAB_FORCE_MULTI_IMAGE=1      # vLLM 走逐帧多图（最稳的兼容路径）
export TAB_API_MAX_TOKENS=1024      # bbox 输出足够；ctx 紧张时 client 会自动收缩/裁剪
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache
export TAB_COARSE_RES=0             # GPU 算力充足，粗筛用原图，忠实度最高
export TAB_SAM_BATCH=8              # SAM3 fp16 GPU 批前向
export TAB_SAM_WORKERS=1            # GPU 模式：进程池关闭
export TAB_SAM_PATH=/root/autodl-tmp/models/sam3
export TAB_SAM_DEVICE=              # 不用量化（bnb/torchao 已验证 incompatible）
export TAB_SAM_INT8=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TAB_NUM_THREADS=16
export OMP_NUM_THREADS=16           # 仅 CPU 杂项（点云重建等）
export MKL_NUM_THREADS=16
export PYTHONIOENCODING=utf-8

cd /root/autodl-tmp/tab-agent
/root/miniconda3/bin/python /root/autodl-tmp/tab_cloud/run_benchmark.py \
  --client_id api:qwen3-vl-8b-awq \
  --device cuda:0 \
  --out_dir /root/autodl-tmp/results \
  "$@" 2>&1 | tee /root/autodl-tmp/results/eval_$(date +%m%d_%H%M).log
