"""探测百炼 OpenAI 兼容接口能否压缩图像 token（max_pixels / min_pixels / 高分辨率开关）"""
import base64, json, os, time
import urllib.request, urllib.error

BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
KEY = os.environ["DASHSCOPE_API_KEY"]
FRAME = r"D:\tab_data\scannet-frames\scene0050_00\00000.jpg"
B64 = base64.b64encode(open(FRAME, "rb").read()).decode()
MODEL = "qwen3.5-27b"


def probe(extra, label):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{B64}"}},
            {"type": "text", "text": "What is the main object? Answer in 3 words."},
        ]}],
        "max_tokens": 20,
        "enable_thinking": False,
    }
    body.update(extra)
    req = urllib.request.Request(f"{BASE}/chat/completions", data=json.dumps(body).encode(),
                                 method="POST", headers={"Content-Type": "application/json",
                                                         "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read().decode("utf-8"))
        u = resp.get("usage") or {}
        d = u.get("prompt_tokens_details") or {}
        print(f"{label:42s} in={u.get('prompt_tokens'):>6} img={d.get('image_tokens'):>6} out={u.get('completion_tokens'):>4} {time.time()-t0:.1f}s")
        return u.get("prompt_tokens")
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", "replace")
        try:
            j = json.loads(txt)
            print(f"{label:42s} HTTP {e.code} {j['error'].get('code')} | {j['error'].get('message','')[:90]}")
        except Exception:
            print(f"{label:42s} HTTP {e.code} {txt[:120]}")
        return None


probe({}, "baseline（默认）")
probe({"max_pixels": 401408}, "max_pixels=401408")
probe({"min_pixels": 31360, "max_pixels": 401408}, "min_pixels=31360 + max_pixels=401408")
probe({"vl_high_resolution_images": False}, "vl_high_resolution_images=False")
probe({"enable_thinking": True}, "enable_thinking=True（对照）")
