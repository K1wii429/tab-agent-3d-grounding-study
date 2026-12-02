#!/bin/bash
echo "=== torch / cuda ==="
/root/autodl-tmp/tabenv/bin/python -c 'import torch,sys;print("torch",torch.__version__);print("cuda",torch.version.cuda);print("py",sys.version.split()[0])'
echo "=== 相关库 ==="
/root/autodl-tmp/tabenv/bin/pip list 2>/dev/null | grep -iE 'spconv|minkowski|open3d|scatter|mmcv|pointnet|torchvision' || echo "(无)"
echo "=== pip 源 ==="
grep -r "index-url" /root/.pip /root/.config/pip 2>/dev/null | head -3
echo "=== 网络 ==="
timeout 15 curl -sI https://pypi.tuna.tsinghua.edu.cn/simple/ 2>/dev/null | head -1 || echo "清华源不可达"
timeout 15 curl -sI https://pypi.org/simple/ 2>/dev/null | head -1 || echo "pypi 不可达"
echo "=== 磁盘 ==="
df -h /root/autodl-tmp | tail -1
