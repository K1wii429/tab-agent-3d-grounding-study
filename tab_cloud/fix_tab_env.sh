#!/bin/bash
# TAB 环境修复 + 精确诊断
export PATH=/root/miniconda3/bin:/usr/bin:/bin:$PATH
P=/root/miniconda3/bin/python

echo "=== transformers 完整报错 ==="
$P -c 'import transformers' 2>&1 | tail -6
$P -c 'import transformers; print("tf", transformers.__version__)' 2>&1 | tail -2

echo "=== open3d 系统库安装 ==="
export DEBIAN_FRONTEND=noninteractive
apt-get install -y -qq libegl1 libgl1 libgles2 libosmesa6 > /dev/null 2>&1
$P -c 'import open3d; print("o3d ok", open3d.__version__)' 2>&1 | tail -1

echo "=== TAB-Agent 位置 ==="
find /root -maxdepth 3 -name "main.py" -path "*TAB*" 2>/dev/null | head -3
ls /root/TAB-Agent 2>/dev/null | head -5
tail -20 /root/autodl-tmp/setup.log | grep -iE 'clone|TAB-Agent|cd ' | head -5
