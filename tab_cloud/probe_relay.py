"""探测中转站端点：文本 / 视觉 / enable_thinking 兼容性 / usage 返回 / 限流迹象"""
import base64, io, json, os, sys, time
import urllib.request, urllib.error
from PIL import Image

BASE = os.environ.get("RELAY_BASE", "https://tokendance.space/gateway/v1").rstrip("/")
KEY = os.environ["RELAY_KEY"]
MODEL = os.environ.get("RELAY_MODEL", "qwen3.5-flash")
FRAME = r"D:\tab_data\scannet-frames\scene0050_00\00000.jpg"


def post(body, label, timeout=180):
    req = urllib.request.Request(
        f"{BASE}/chat/completions", data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read().decode("utf-8"))
        dt = time.time() - t0
        u = resp.get("usage") or {}
        msg = resp.get("choices", [{}])[0].get("message", {})
        content = (msg.get("content") or "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        content = content.strip().replace("\n", " ")
        print(f"{label:34s} {dt:5.2f}s in={u.get('prompt_tokens')} out={u.get('completion_tokens')} model={resp.get('model')} | {content[:70]}")
        return resp
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", "replace")
        print(f"{label:34s} HTTP {e.code} | {txt[:220]}")
        return None
    except Exception as e:
        print(f"{label:34s} ERR {type(e).__name__}: {e}")
        return None


def img_b64(w=640):
    with Image.open(FRAME) as im:
        im = im.convert("RGB")
        sc = w / max(im.size)
        if sc < 1:
            im = im.resize((int(im.size[0] * sc), int(im.size[1] * sc)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode(), im.size


def main():
    print(f"BASE={BASE} MODEL={MODEL}\n")
    # 0) 模型列表（有些站不开放）
    try:
        req = urllib.request.Request(f"{BASE}/models", headers={"Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode())
        ids = [m.get("id") for m in data.get("data", [])]
        print(f"[models] {len(ids)} 个；含 flash 的：{[i for i in ids if 'flash' in str(i)][:6]}")
    except Exception as e:
        print(f"[models] 不可用: {type(e).__name__} {e}")

    b64, size = img_b64(640)
    print(f"[image] 640 长边 -> {size}\n")

    # 1) 纯文本，带 thinking=false
    post({"model": MODEL, "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
          "max_tokens": 16, "enable_thinking": False}, "text + enable_thinking=false")
    # 2) 纯文本，不带 thinking 参数
    post({"model": MODEL, "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
          "max_tokens": 16}, "text 无 thinking 参数")
    # 3) 视觉
    vis = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": "Describe this indoor scene in one short sentence."}]}]
    post({"model": MODEL, "messages": vis, "max_tokens": 80, "enable_thinking": False}, "vision + thinking=false")
    # 4) TAB 风格 YES/NO
    fvis = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": "Does this image contain a white towel? Answer only YES or NO."}]}]
    post({"model": MODEL, "messages": fvis, "max_tokens": 8, "enable_thinking": False}, "filter 风格 YES/NO")
    # 5) 连续 5 次，看限流/稳定性
    t0 = time.time()
    for i in range(5):
        post({"model": MODEL, "messages": [{"role": "user", "content": f"Reply with exactly: {i}"}],
              "max_tokens": 8, "enable_thinking": False}, f"burst #{i+1}")
    print(f"[burst] 5 次共 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
