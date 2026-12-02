"""验证百炼 key 与 qwen3-vl-32b-instruct 可用性（最小文本请求）"""
import os
import requests

key = os.environ["DASHSCOPE_API_KEY"]
base = os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

r = requests.post(
    f"{base}/chat/completions",
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    json={
        "model": "qwen3-vl-32b-instruct",
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 8,
    },
    timeout=90,
)
print("status:", r.status_code)
print(r.text[:600])

if r.status_code in (401, 403, 404):
    print("\n--- 列出账号可见模型（供排查）---")
    try:
        m = requests.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=60)
        print(m.status_code)
        txt = m.text
        print(txt[:2000])
        import re
        ids = re.findall(r'"id"\s*:\s*"([^"]*vl[^"]*)"', txt)
        print("\nVL 相关模型:", ids[:40])
    except Exception as e:
        print("模型列表查询失败:", e)
