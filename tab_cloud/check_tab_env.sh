#!/bin/bash
# TAB 主环境就绪度检查
P=/root/miniconda3/bin/python
$P -c 'import torch; print("tab_torch", torch.__version__, "cuda", torch.cuda.is_available())' 2>&1 | tail -1
$P -c 'import sam3; print("sam3 pkg ok")' 2>&1 | tail -1
$P -c 'import open3d; print("o3d ok")' 2>&1 | tail -1
$P -c 'import transformers; print("tf", transformers.__version__)' 2>&1 | tail -1
echo "scene0050 jpg: $(ls /root/autodl-tmp/scannet-frames/scene0050_00/*.jpg 2>/dev/null | wc -l)"
echo "tab_cloud kit:"
ls /root/autodl-tmp/tab_cloud/
echo "TAB-Agent repo:"
ls /root/autodl-tmp/TAB-Agent 2>/dev/null | head -8 || echo "TAB-Agent 不存在"
