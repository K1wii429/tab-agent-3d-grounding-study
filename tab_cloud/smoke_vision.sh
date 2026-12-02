#!/bin/bash
# 视觉路径烟测：真实 ScanNet 帧
/root/miniconda3/bin/python - <<'PYEOF'
import base64, json, urllib.request
p = "/root/autodl-tmp/scannet-frames/scene0011_00/00000.jpg"
b64 = base64.b64encode(open(p, "rb").read()).decode()
body = json.dumps({
    "model": "qwen3-vl-32b-awq",
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": "Describe this indoor scene in one short sentence."}
    ]}],
    "max_tokens": 60
}).encode()
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
import time; t0 = time.time()
r = json.load(urllib.request.urlopen(req, timeout=180))
c = r["choices"][0]["message"]["content"]
print(f"[{time.time()-t0:.1f}s] {c}")
print("usage:", r["usage"])
PYEOF
