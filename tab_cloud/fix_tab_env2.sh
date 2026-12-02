#!/bin/bash
# TAB 环境修复 round 2
export PATH=/root/miniconda3/bin:/usr/bin:/bin:$PATH
P=/root/miniconda3/bin/python

echo "=== huggingface_hub 版本回调 ==="
$P -m pip install 'huggingface_hub>=1.5.0,<2.0' -q 2>&1 | tail -1
$P -c 'import transformers; print("tf", transformers.__version__)' 2>&1 | tail -1
$P -c 'from transformers import Sam3Processor, Sam3Model; print("Sam3 import ok")' 2>&1 | tail -1

echo "=== open3d libstdc++ 修复 ==="
ls -la /usr/lib/x86_64-linux-gnu/libstdc++.so.6 | head -1
strings /usr/lib/x86_64-linux-gnu/libstdc++.so.6 | grep -c GLIBCXX_3.4.30
cp /root/miniconda3/lib/python3.10/site-packages/open3d/../../../libstdc++.so.6 /root/miniconda3/lib/libstdc++.so.6.bak 2>/dev/null
ln -sf /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /root/miniconda3/lib/libstdc++.so.6
$P -c 'import open3d; print("o3d ok", open3d.__version__)' 2>&1 | tail -1

echo "=== 补丁验证 ==="
grep -c TAB_FORCE_MULTI_IMAGE /root/autodl-tmp/tab-agent/agent/client.py 2>/dev/null
grep -c segment_mask_batch /root/autodl-tmp/tab-agent/agent/tools/sub_tools.py 2>/dev/null
grep -c TAB_COARSE_RES /root/autodl-tmp/tab-agent/agent/tools/grounding.py 2>/dev/null

echo "=== qwen_vl_utils / scipy ==="
$P -c 'import qwen_vl_utils; print("qvu ok")' 2>&1 | tail -1
$P -c 'import scipy; print("scipy ok")' 2>&1 | tail -1
