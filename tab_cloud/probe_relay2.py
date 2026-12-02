"""探测中转站多图能力 + JSON 遵守度（TAB 的 frame_expansion 会一次带最多 16 帧）"""
import base64, io, json, os, time
import urllib.request, urllib.error
from PIL import Image

BASE = os.environ.get("RELAY_BASE", "https://tokendance.space/gateway/v1").rstrip("/")
KEY = os.environ["RELAY_KEY"]
MODEL = os.environ.get("RELAY_MODEL", "qwen3.5-flash")
FRAME = r"D:\tab_data\scannet-frames\scene0050_00\00000.jpg"


def b64_of(w=640):
    with Image.open(FRAME) as im:
        im = im.convert("RGB")
        sc = w / max(im.size)
        if sc < 1:
            im = im.resize((int(im.size[0] * sc), int(im.size[1] * sc)), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode()


def post(body, label, timeout=300):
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
        c = msg.get("content") or ""
        if isinstance(c, list):
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        print(f"{label:26s} {dt:6.2f}s in={u.get('prompt_tokens')} out={u.get('completion_tokens')} | {(c or '').strip()[:90]}")
        return resp
    except urllib.error.HTTPError as e:
        print(f"{label:26s} HTTP {e.code} | {e.read().decode('utf-8','replace')[:200]}")
    except Exception as e:
        print(f"{label:26s} ERR {type(e).__name__}: {str(e)[:120]}")


def multi(n, label):
    parts = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{B}"}} for _ in range(n)]
    parts.append({"type": "text", "text": "Do these consecutive frames show the same object? Answer only YES or NO."})
    post({"model": MODEL, "messages": [{"role": "user", "content": parts}],
          "max_tokens": 8, "enable_thinking": False}, label)


def main():
    global B
    B = b64_of(640)
    multi(1, "multi 1 frame")
    multi(2, "multi 2 frames")
    multi(8, "multi 8 frames")
    multi(16, "multi 16 frames")

    # JSON 遵守度（query_parse 用的格式）
    prompt = ('Parse this 3D grounding query into JSON with keys target_class, attributes, conditions, scene_feature. '
              'Query: "The rightmost white towel in the row of three hanging ones, located directly next to the door." '
              'Output JSON only, no explanation.')
    post({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
          "max_tokens": 300, "enable_thinking": False}, "JSON parse")

    # 编号掩码图里的 ID 选择（vlm_identify_id 风格）
    prompt2 = ('The image shows boxes labeled with numbers. Which numbered box contains the white towel? '
               'Answer with the number only.')
    post({"model": MODEL, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{B}"}},
        {"type": "text", "text": prompt2}]}], "max_tokens": 16, "enable_thinking": False}, "mask-ID 风格")


if __name__ == "__main__":
    main()
