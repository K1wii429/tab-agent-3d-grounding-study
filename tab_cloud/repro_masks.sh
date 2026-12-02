#!/bin/bash
echo "=== masks_filter 关键路径代码 ==="
grep -n "os.path\|open(\|Image.open\|cache\|dir" /root/autodl-tmp/tab-agent/agent/tools/grounding.py | sed -n '1,40p'
echo "=== 手动复现 masks_filter（拿完整 traceback）==="
cd /root/autodl-tmp/tab-agent
/root/miniconda3/bin/python - <<'PYEOF' 2>&1 | tail -25
import sys, json, traceback
sys.path.insert(0, '/root/autodl-tmp/tab-agent')
from agent.tools.grounding import MasksFilterTool
from agent.tools.base import TabContext
ctx = TabContext(
    cache_dir='/root/autodl-tmp/eval_workspace/q000',
    scannet_video_path='/root/autodl-tmp/scannet-frames',
    scannet_info_path='/root/autodl-tmp/scannet-dataset',
)
t = MasksFilterTool(ctx)
try:
    out = t.run('/root/autodl-tmp/eval_workspace/q000/image_files.json',
                json.dumps({"target_class": "white towel", "attributes": ["white"]}), 0.5)
    print("OK:", out)
except Exception:
    traceback.print_exc()
PYEOF
