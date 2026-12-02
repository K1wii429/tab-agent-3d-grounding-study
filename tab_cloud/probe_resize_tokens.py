"""测试客户端预缩放对图像 token 的影响（决定 1M 额度能跑几条）"""
import base64, io, json, os, time
import urllib.request, urllib.error
from PIL import Image

BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
KEY = os.environ["DASHSCOPE_API_KEY"]
FRAME = r"D:\tab_data\scannet-frames\scene0050_00\00000.jpg"
MODEL = "qwen3.5-27b"


def send(img, label):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode()
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": "Name the main furniture item in 3 words."},
        ]}],
        "max_tokens": 16, "enable_thinking": False,
    }
    req = urllib.request.Request(f"{BASE}/chat/completions", data=json.dumps(body).encode(),
                                 method="POST", headers={"Content-Type": "application/json",
                                                         "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read().decode("utf-8"))
        u = resp.get("usage") or {}
        d = (u.get("prompt_tokens_details") or {})
        ans = resp["choices"][0]["message"].get("content", "").strip()[:60]
        print(f"{label:22s} {img.size[0]}x{img.size[1]:<5} in={u.get('prompt_tokens'):>5} img={d.get('image_tokens'):>5} out={u.get('completion_tokens'):>3} {time.time()-t0:.1f}s | {ans}")
        return d.get("image_tokens")
    except urllib.error.HTTPError as e:
        print(f"{label:22s} HTTP {e.code} {e.read().decode('utf-8','replace')[:100]}")
        return None


base = Image.open(FRAME).convert("RGB")
print("原图尺寸:", base.size)
for w, h in [(640, 480), (512, 384), (448, 336), (384, 288), (320, 240)]:
    send(base.resize((w, h), Image.LANCZOS), f"resize {w}x{h}")
