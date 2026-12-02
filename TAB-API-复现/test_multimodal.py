"""验证 DashScope qwen3-vl-plus 的两种多模态输入格式（单图 / video 帧列表）"""
import os
import glob
import base64
import requests

key = os.environ["DASHSCOPE_API_KEY"]
base = os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
model = "qwen3-vl-plus"

jpgs = sorted(glob.glob(r"C:\Users\K1wii\Work\tab_data\scannet-frames\scene0050_00\*.jpg"))
assert jpgs, "还没有 jpg 抽取出来"
imgs = jpgs[:4]
print("用图:", [os.path.basename(p) for p in imgs])


def durl(p):
    with open(p, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def call(content, tag):
    r = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 120},
        timeout=180,
    )
    print(f"\n[{tag}] status:", r.status_code)
    if r.status_code == 200:
        msg = r.json()["choices"][0]["message"]["content"]
        print("响应:", str(msg)[:200])
    else:
        print("错误:", r.text[:400])


# 测试1：单图（vlm_filter/vlm_score 的调用形态）
call([{"type": "image_url", "image_url": {"url": durl(imgs[0])}},
      {"type": "text", "text": "用一句话描述这张图片里的场景。"}], "单图")

# 测试2：video 帧列表（vlm_frame_expansion 的调用形态）
call([{"type": "video", "video": [durl(p) for p in imgs]},
      {"type": "text", "text": "这是一段连续视频的帧。简要描述场景内容。"}], "video帧列表")

# 测试3：top_k 参数是否被接受
r = requests.post(
    f"{base}/chat/completions",
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    json={"model": model,
          "messages": [{"role": "user", "content": "Reply OK"}],
          "max_tokens": 8, "top_k": 20, "temperature": 0.7, "top_p": 0.8},
    timeout=90,
)
print("\n[top_k] status:", r.status_code, "" if r.status_code == 200 else r.text[:300])
