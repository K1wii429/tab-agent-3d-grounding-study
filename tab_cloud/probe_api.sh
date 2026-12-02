#!/bin/bash
# 启动前探活：API 可用性 + 余额 + 模型是否存在
PY=/root/autodl-tmp/tabenv/bin/python
export DASHSCOPE_API_KEY=$(cat /root/relay_key)
export DASHSCOPE_BASE_URL=https://tokendance.space/gateway/v1
$PY - <<'PY'
import json, os, urllib.request, urllib.error
key = os.environ["DASHSCOPE_API_KEY"]
base = os.environ["DASHSCOPE_BASE_URL"].rstrip("/")
body = json.dumps({
    "model": "qwen3.5-35b-a3b",
    "messages": [{"role": "user", "content": "ping"}],
    "max_tokens": 8,
}).encode()
req = urllib.request.Request(base + "/chat/completions", data=body,
                             headers={"Authorization": "Bearer " + key,
                                      "Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode())
    u = d.get("usage", {})
    print("API_OK", d.get("model"), "in=%s out=%s" % (u.get("prompt_tokens"), u.get("completion_tokens")))
    print("reply:", (d["choices"][0]["message"].get("content") or "")[:40])
except urllib.error.HTTPError as e:
    txt = e.read().decode("utf-8", "ignore")[:400]
    print("API_HTTP_%d" % e.code, txt)
except Exception as e:
    print("API_ERR", type(e).__name__, str(e)[:200])
PY
