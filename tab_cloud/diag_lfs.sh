#!/bin/bash
D=/root/autodl-tmp/models/qwen3-vl-30b-awq
echo "=== 工作区文件 ==="
ls -la $D/*.safetensors 2>/dev/null | awk '{print $5, $9}'
echo "=== git lfs 状态 ==="
cd $D && timeout 20 git lfs ls-files 2>&1 | head -10
echo "=== 待拉对象数 ==="
cd $D && timeout 30 git lfs pull --dry-run 2>&1 | tail -3
echo "=== 进程 ==="
pgrep -a git-lfs | head -3
