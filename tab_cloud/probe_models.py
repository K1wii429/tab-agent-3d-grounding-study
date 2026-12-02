"""枚举中转站模型，筛出视觉模型并探测：单图 / 多图8帧 / JSON 合规 / 延迟"""
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

from PIL import Image

BASE = os.environ.get("RELAY_BASE", "https://tokendance.space/gateway/v1").rstrip("/")
KEY = os.environ["RELAY_KEY"]
FRAME = r"D:\tab_data\scannet-frames\scene0050_00\00000.jpg"

# 名字里带这些关键词的，优先当作视觉模型
VISION_HINTS = ("vl", "vision", "gpt-4", "gpt-5", "gemini", "claude", "glm-4", "glm-5",
                "intern", "pixtral", "llava", "minicpm", "step-3", "step-1o", "omni",
                "qwen3.5", "qwen3-max", "seed", "cogvlm", "idefics")


def b64img(w=640):
    with Image.open(FRAME) as im:
        im = im.convert("RGB")
        sc = w / max(im.size)
        if sc < 1:
            im = im.resize((int(im.size[0] * sc), int(im.size[1] * sc)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode()


def post(body, timeout=120):
    req = urllib.request.Request(
        f"{BASE}/chat/completions", data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read().decode())
        dt = time.time() - t0
        msg = resp.get("choices", [{}])[0].get("message", {}) or {}
        c = msg.get("content") or ""
        if isinstance(c, list):
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        return {"ok": True, "dt": dt, "text": c.strip(), "usage": resp.get("usage") or {}}
    except urllib.error.HTTPError as e:
        return {"ok": False, "err": f"HTTP {e.code}", "body": e.read().decode("utf-8", "replace")[:160]}
    except Exception as e:
        return {"ok": False, "err": f"{type(e).__name__}"}


def main():
    req = urllib.request.Request(f"{BASE}/models", headers={"Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        models = [m["id"] for m in json.loads(r.read().decode()).get("data", [])]
    print(f"共 {len(models)} 个模型\n")

    cands = [m for m in models if any(h in m.lower() for h in VISION_HINTS)]
    print(f"疑似视觉模型 {len(cands)} 个：{cands}\n")

    b64 = b64img()
    vis_body = lambda m: {"model": m, "max_tokens": 40, "enable_thinking": False, "messages": [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
            {"type": "text", "text": "In one short sentence, what furniture is in this room?"}]}]}

    print(f"{'模型':34s} {'单图':>18s} {'多图8':>10s}  JSON")
    print("-" * 92)
    good = []
    for m in cands:
        r = post(vis_body(m), timeout=90)
        if not r["ok"]:
            print(f"{m:34s} {r['err']:>18s}")
            continue
        u = r["usage"] or {}
        tok = u.get("prompt_tokens", 0)
        # 多图 8 帧
        parts = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}} for _ in range(8)]
        parts.append({"type": "text", "text": "Same room in all frames? YES or NO only."})
        r8 = post({"model": m, "max_tokens": 8, "enable_thinking": False,
                   "messages": [{"role": "user", "content": parts}]}, timeout=120)
        multi = f"ok {r8['dt']:.1f}s" if r8["ok"] and r8["text"] else (r8.get("err") or "空")
        # JSON 合规
        rj = post({"model": m, "max_tokens": 120, "enable_thinking": False, "messages": [
            {"role": "user", "content": 'Output JSON only: {"target_class": str, "attributes": [str], '
                                        '"conditions": [str]}. Query: the leftmost white towel next to the door.'}]}, timeout=90)
        js = "?"
        if rj["ok"]:
            t = rj["text"].strip().strip("`")
            if t.startswith("json"):
                t = t[4:]
            try:
                json.loads(t)
                js = "✓"
            except Exception:
                js = "✗"
        print(f"{m:34s} {r['dt']:6.2f}s {tok:5d}tok {multi:>10s}  {js}")
        if js == "✓" and multi.startswith("ok"):
            good.append(m)

    print(f"\n多图+JSON 都通过的：{good}")


if __name__ == "__main__":
    main()
