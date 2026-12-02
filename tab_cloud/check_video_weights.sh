#!/bin/bash
echo "=== 本地模型目录 ==="
ls -la /root/autodl-tmp/models/ 2>/dev/null
echo "=== sam3 目录内文件（前 20）==="
ls /root/autodl-tmp/models/sam3 2>/dev/null | head -20
echo "=== HF 可达性 ==="
timeout 15 curl -sI https://huggingface.co 2>/dev/null | head -1 || echo "HF 不可达"
timeout 15 curl -sI https://hf-mirror.com 2>/dev/null | head -1 || echo "hf-mirror 不可达"
echo "=== 磁盘 ==="
df -h /root/autodl-tmp | tail -1
