"""对候选模型做 16 图能力 + 空间相对位置判断"""
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw

BASE = os.environ.get("RELAY_BASE", "https://tokendance.space/gateway/v1").rstrip("/")
KEY = os.environ["RELAY_KEY"]
FRAME = r"D:\tab_data\scannet-frames\scene0050_00\00000.jpg"
CANDS = ["qwen3-vl-plus", "qwen3.5-plus", "qwen3.5-35b-a3b", "seed-2.0-mini", "glm-5"]


def b64(im, q=92):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    return base64.b64encode(buf.getvalue()).decode()


def base_img(w=640):
    im = Image.open(FRAME).convert("RGB")
    sc = w / max(im.size)
    return im.resize((int(im.size[0] * sc), int(im.size[1] * sc)), Image.LANCZOS) if sc < 1 else im


def make_marked(pos):
    """在图上画一个编号方块：pos='left'/'right'"""
    im = base_img().copy()
    d = ImageDraw.Draw(im)
    w, h = im.size
    x = int(w * 0.12) if pos == "left" else int(w * 0.68)
    y = int(h * 0.35)
    d.rectangle([x, y, x + int(w * 0.18), y + int(h * 0.3)], outline=(255, 0, 0), width=3)
    d.text((x + 6, y + 6), "1", fill=(255, 0, 0))
    return b64(im)


def post(body, timeout=120):
    req = urllib.request.Request(
        f"{BASE}/chat/completions", data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read().decode())
        msg = resp.get("choices", [{}])[0].get("message", {}) or {}
        c = msg.get("content") or ""
        if isinstance(c, list):
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        return {"ok": True, "dt": time.time() - t0, "text": c.strip(), "usage": resp.get("usage") or {}}
    except urllib.error.HTTPError as e:
        return {"ok": False, "err": f"HTTP {e.code}"}
    except Exception as e:
        return {"ok": False, "err": type(e).__name__}


img16 = b64(base_img())
left, right = make_marked("left"), make_marked("right")

for m in CANDS:
    print(f"\n===== {m} =====")
    # 1) 16 图
    parts = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img16}} for _ in range(16)]
    parts.append({"type": "text", "text": "How many images are there? Answer with the number only."})
    r = post({"model": m, "max_tokens": 16, "enable_thinking": False,
              "messages": [{"role": "user", "content": parts}]}, timeout=150)
    if r["ok"]:
        print(f"  16图: {r['dt']:5.2f}s in={r['usage'].get('prompt_tokens')} 答={r['text'][:20]!r}")
    else:
        print(f"  16图: {r['err']}")

    # 2) 空间判断：两张图，方块在左 vs 右
    for name, b in (("左", left), ("右", right)):
        r2 = post({"model": m, "max_tokens": 8, "enable_thinking": False, "messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}},
                {"type": "text", "text": "There is a red rectangle labeled 1. Is it in the left half or the right half "
                                         "of the image? Answer 'left' or 'right' only."}]}]}, timeout=90)
        exp = "left" if name == "左" else "right"
        got = (r2.get("text") or "").lower() if r2["ok"] else r2.get("err", "")
        ok = "✓" if exp in got else "✗"
        print(f"  方块在{name}: {ok} 答={got[:20]!r} ({r2.get('dt', 0):.2f}s)")
