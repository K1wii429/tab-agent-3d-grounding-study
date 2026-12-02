"""复现 vlm_score 的空响应：用真实 prompt + 真实帧直连中转站，打印原始返回"""
import base64
import json
import os
import sys
import urllib.request

sys.path.insert(0, "/root/autodl-tmp/tab-agent")
from agent.prompts import VLM_SCORE_SYSTEM_PROMPT  # noqa: E402

BASE = os.environ.get("DASHSCOPE_BASE_URL", "https://tokendance.space/gateway/v1").rstrip("/")
KEY = open("/root/relay_key").read().strip()

lst = json.load(open("/root/autodl-tmp/eval_workspace_flash/q000/vlm_filtered_image_files.json"))
print("候选帧数:", len(lst))
img_path = lst[0] if isinstance(lst[0], str) else lst[0]["image"]
print("测试帧:", img_path)

query = "The rightmost white towel in the row of three hanging ones, located directly next to the door."
parsed = json.dumps({
    "target_class": "white towel",
    "attributes": ["it's white"],
    "conditions": ["it's the rightmost towel in a row of three hanging towels", "it's directly next to the door"],
    "scene_feature": "The scene contains a row of three hanging towels, with the rightmost one positioned next to a door.",
})
user_prompt = f"""Here is the query data for the current image:
        1. **Query**: "{query}"
        2. **Parsed Query**: 
        {parsed}

        Remember, pay attention to the existence of the reference objects. Do not give a high scroe if reference objects missing.
        
        Please score each image based on the system instructions.
        """

b64 = base64.b64encode(open(img_path, "rb").read()).decode()


def call(thinking=False):
    body = {
        "model": "qwen3.5-flash",
        "max_tokens": 1024,
        "enable_thinking": thinking,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": VLM_SCORE_SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": user_prompt},
            ]},
        ],
    }
    req = urllib.request.Request(f"{BASE}/chat/completions", data=json.dumps(body).encode(),
                                 method="POST", headers={"Content-Type": "application/json",
                                                         "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read().decode())
    ch = resp["choices"][0]
    msg = ch["message"]
    print(f"thinking={thinking} finish={ch.get('finish_reason')} usage={resp.get('usage')}")
    print("  content repr:", repr(msg.get("content"))[:300])
    print("  reasoning repr:", repr(msg.get("reasoning_content"))[:200])
    return msg.get("content")


print("\n--- 关思考 ---")
c1 = call(False)
print("\n--- 开思考 ---")
c2 = call(True)
print("\n结论:", "空响应已复现" if not c1 else "未复现（关思考有输出）")
