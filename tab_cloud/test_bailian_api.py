"""本地验证百炼 API：模型名 / Key / 视觉输入 / token 用量 / 关闭 thinking"""
import base64, json, os, sys, time
import urllib.request, urllib.error

BASE = os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
KEY = os.environ["DASHSCOPE_API_KEY"]
FRAME = r"D:\tab_data\scannet-frames\scene0050_00\00000.jpg"


def call(model, messages, max_tokens=80, thinking=None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if thinking is not None:
        body["enable_thinking"] = thinking
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return None, e.code, e.read().decode("utf-8", "replace")[:600], time.time() - t0
    return resp, 200, None, time.time() - t0


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5-27b"
    # 1) 纯文本
    resp, code, err, dt = call(model, [{"role": "user", "content": "Reply with exactly: OK"}], 20)
    print(f"[text] model={model} http={code} {dt:.1f}s")
    if err:
        print("  ERROR:", err)
        print("  → 模型名或 Key 有问题，尝试列出可用模型")
        return
    print("  content:", resp["choices"][0]["message"].get("content", "")[:120])
    print("  usage:", resp.get("usage"))

    # 2) 视觉
    b64 = base64.b64encode(open(FRAME, "rb").read()).decode()
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": "Describe this indoor scene in one short sentence."},
    ]}]
    resp, code, err, dt = call(model, msgs, 80)
    print(f"[vision] http={code} {dt:.1f}s")
    if err:
        print("  ERROR:", err)
        return
    print("  content:", resp["choices"][0]["message"].get("content", "")[:200])
    u = resp.get("usage") or {}
    print("  usage:", u)
    print(f"  → 单图输入 token ≈ {u.get('prompt_tokens')}")


if __name__ == "__main__":
    main()
