#!/bin/bash
# API 模式单图烟测：验证 Qwen3.5-27B API 能收到图、返回正常、并打出 token 用量
# 用法: API_MODEL=qwen3.5-27b bash smoke_api.sh
set -e
API_MODEL=${API_MODEL:-qwen3.5-27b}
BASE=${DASHSCOPE_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}
if [ -z "${DASHSCOPE_API_KEY:-}" ] && [ -f /root/tab_api_key ]; then
  export DASHSCOPE_API_KEY=$(cat /root/tab_api_key)
fi
KEY=${DASHSCOPE_API_KEY:?need DASHSCOPE_API_KEY}
FRAME=${FRAME:-/root/autodl-tmp/scannet-frames/scene0050_00/00000.jpg}
[ -f "$FRAME" ] || FRAME=$(ls -d /root/autodl-tmp/scannet-frames/*/00000.jpg 2>/dev/null | head -1)

/root/autodl-tmp/vllm-env/bin/python - "$BASE" "$KEY" "$API_MODEL" "$FRAME" <<'PYEOF'
import base64, json, sys, time
import urllib.request, urllib.error

base, key, model, frame = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
print("frame:", frame)
b64 = base64.b64encode(open(frame, "rb").read()).decode()

body = {
    "model": model,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": "Describe this indoor scene in one short sentence."},
    ]}],
    "max_tokens": 80,
    "enable_thinking": False,
}
req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(),
                             method="POST", headers={"Content-Type": "application/json",
                                                     "Authorization": f"Bearer {key}"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read().decode("utf-8"))
except urllib.error.HTTPError as e:
    print("[FAIL] HTTP", e.code, e.read().decode("utf-8", "replace")[:800])
    sys.exit(1)
dt = time.time() - t0
print(f"[{dt:.1f}s] {resp['choices'][0]['message'].get('content','')}")
print("usage:", resp.get("usage"))
print("model:", resp.get("model"))
PYEOF
