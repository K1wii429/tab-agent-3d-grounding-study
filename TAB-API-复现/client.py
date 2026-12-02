"""
TAB-Agent Client —— 本地 / 阿里云百炼 DashScope API 双模式
=========================================================

用法（API 模式，无需本地部署 32B VLM）：
  1. 用本文件替换 TAB-Agent/agent/client.py
  2. 设置环境变量：  set DASHSCOPE_API_KEY=sk-xxxx   (PowerShell: $env:DASHSCOPE_API_KEY="sk-xxxx")
  3. 运行：          python main.py --device cpu --client_id api:qwen3-vl-32b-instruct

说明：
  - api:<模型名> 形式的 client_id 走百炼 OpenAI 兼容接口（默认北京区 endpoint）；
  - 采样参数与原本地实现严格对齐：含图像/视频输入时 temperature=0.7/top_p=0.8/top_k=20，
    纯文本时 temperature=1.0/top_p=1.0/top_k=40；
  - 消息里的本地图片/视频帧自动转 base64 data URL；
  - 若端点不接受 video 类型帧列表，自动降级为"逐帧多图"再重试；
  - 429/5xx 自动指数退避重试（最多 5 次）。
"""
import os
import re
import json
import time
import base64
import urllib.request
import urllib.error
from typing import Optional, List, Dict, Any

import torch
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info

API_BASE = os.environ.get(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _is_remote(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://") or s.startswith("data:")


def _to_data_url(path: str) -> str:
    if _is_remote(path):
        return path
    ext = os.path.splitext(path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def _convert_content(parts: List[Dict[str, Any]]):
    """Qwen-VL 本地消息格式 -> DashScope 兼容模式格式。返回 (转换后parts, 视觉输入个数)"""
    out, n_vis = [], 0
    for p in parts:
        t = p.get("type")
        if t == "text":
            out.append({"type": "text", "text": p.get("text", "")})
        elif t == "image":
            out.append({"type": "image_url", "image_url": {"url": _to_data_url(p["image"])}})
            n_vis += 1
        elif t == "video":
            v = p.get("video")
            if isinstance(v, str):
                out.append({"type": "video_url", "video_url": {"url": _to_data_url(v)}})
            else:  # 帧列表（TAB 的 reference_video_clip 就是这种）
                out.append({"type": "video", "video": [_to_data_url(f) for f in v]})
            n_vis += 1
        elif t in ("image_url", "video_url"):
            out.append(p)
            n_vis += 1
        else:
            out.append(p)
    return out, n_vis


def _convert_messages(messages: List[Dict[str, Any]]):
    conv, n_vis = [], 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            conv.append({"role": m["role"], "content": c})
        else:
            parts, k = _convert_content(c)
            conv.append({"role": m["role"], "content": parts})
            n_vis += k
    return conv, n_vis


def _video_parts_to_images(messages: List[Dict[str, Any]]):
    """降级方案：把 video 帧列表拆成连续多个 image_url（Qwen-VL 对逐帧多图等价可用）"""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            out.append(m)
            continue
        parts = []
        for p in c:
            if p.get("type") == "video" and isinstance(p.get("video"), list):
                for url in p["video"]:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                parts.append(p)
        out.append({"role": m["role"], "content": parts})
    return out


class Client:
    def __init__(
        self,
        model_id: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.model_id = model_id

        if model_id and str(model_id).startswith("api:"):
            self.mode = "api"
            self.api_model = str(model_id)[4:]
            self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
            if not self.api_key:
                raise ValueError(
                    "API 模式需要设置环境变量 DASHSCOPE_API_KEY（百炼控制台 -> API-KEY 管理）"
                )
            print(f"[Client] API mode -> {API_BASE} / model: {self.api_model}")
        elif model_id and ('Qwen3-VL' in model_id or 'Qwen3.5' in model_id or 'Qwen2.5-VL' in model_id):
            self.mode = "local"
            self.model, self.processor = self._load_local_model(model_id)
        else:
            raise ValueError(
                f'Not support {model_id} now；API 模式的 client_id 请写成 "api:<百炼模型名>"'
            )

    # ---------------- 本地模式（保持原实现不变） ----------------
    def _load_local_model(self, model_id):
        if 'Qwen3-VL' in model_id:
            if '-A' in model_id:
                from transformers import Qwen3VLMoeForConditionalGeneration
                model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                    model_id,
                    dtype=torch.bfloat16,
                    attn_implementation="flash_attention_2",  # "eager"
                )
            else:
                from transformers import Qwen3VLForConditionalGeneration
                model = Qwen3VLForConditionalGeneration.from_pretrained(
                    model_id,
                    dtype=torch.bfloat16,
                    attn_implementation="flash_attention_2",  # "eager"
                )
            processor = AutoProcessor.from_pretrained(model_id)
        elif 'Qwen3.5' in model_id:
            if '-A' in model_id:
                from transformers import Qwen3_5MoeForConditionalGeneration
                model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
                    model_id, dtype=torch.bfloat16,
                )
            else:
                from transformers import Qwen3_5ForConditionalGeneration
                model = Qwen3_5ForConditionalGeneration.from_pretrained(
                    model_id, dtype=torch.bfloat16,
                )
            processor = AutoProcessor.from_pretrained(model_id)
        elif 'Qwen2.5-VL' in model_id:
            from transformers import Qwen2_5_VLForConditionalGeneration
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",  # "eager"
            )
            processor = AutoProcessor.from_pretrained(model_id)
        else:
            raise ValueError(f'Not support {model_id} now')

        return model, processor

    def _response_qwen3_vl(self, messages, **kwargs):
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)

        if videos is not None:
            videos, video_metadatas = zip(*videos)
            videos, video_metadatas = list(videos), list(video_metadatas)
        else:
            video_metadatas = None

        inputs = self.processor(text=text, images=images, videos=videos, video_metadata=video_metadatas, return_tensors="pt", do_resize=False, **video_kwargs)
        inputs = inputs.to(self.model.device)

        vl_generation_kwargs = {
            'do_sample': True, 'top_p': 0.8, 'top_k': 20,
            'temperature': 0.7, 'repetition_penalty': 1.0, 'max_new_tokens': 32 * 1024,
        }
        text_generation_kwargs = {
            'do_sample': True, 'top_p': 1.0, 'top_k': 40,
            'temperature': 1.0, 'repetition_penalty': 1.0, 'max_new_tokens': 32 * 1024,
        }
        generation_kwargs = text_generation_kwargs

        user_messages = messages[-1]['content']
        if type(user_messages) is str:
            generation_kwargs = text_generation_kwargs
        else:
            for message in user_messages:
                modality = message["type"]
                if modality in ['video', 'image']:
                    generation_kwargs = vl_generation_kwargs
                    break

        generated_ids = self.model.generate(**inputs, **kwargs, **generation_kwargs)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return output_text

    # ---------------- API 模式（百炼 OpenAI 兼容接口） ----------------
    VL_GEN = dict(temperature=0.7, top_p=0.8, top_k=20)
    TEXT_GEN = dict(temperature=1.0, top_p=1.0, top_k=40)

    def response(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        if self.mode == "local":
            return self._response_qwen3_vl(messages, **kwargs)
        return self._response_api(messages, **kwargs)

    @staticmethod
    def _extract_text(resp: Dict[str, Any]) -> str:
        try:
            msg = resp["choices"][0]["message"]
        except (KeyError, IndexError):
            raise RuntimeError(f"DashScope 返回格式异常: {json.dumps(resp, ensure_ascii=False)[:500]}")
        content = msg.get("content", "")
        if isinstance(content, list):  # 部分端点返回分段列表
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        text = content if isinstance(content, str) else str(content)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()  # 保险去除思考段
        finish = resp.get("choices", [{}])[0].get("finish_reason")
        if finish == "length":
            print("[Client] ⚠️ 输出被 max_tokens 截断（finish_reason=length），可调小 TAB_API_MAX_TOKENS 或忽略")
        return text

    def _response_api(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        payload_messages, n_vis = _convert_messages(messages)
        gen = dict(self.VL_GEN if n_vis > 0 else self.TEXT_GEN)
        gen.update(kwargs)
        max_tokens = int(os.environ.get("TAB_API_MAX_TOKENS", "32768"))

        def build_body(msgs, with_video):
            b = {
                "model": self.api_model,
                "messages": msgs,
                "temperature": gen.get("temperature"),
                "top_p": gen.get("top_p"),
                "max_tokens": max_tokens,
            }
            if with_video:  # top_k 端点支持时带上；个别网关不认可以去掉
                b["top_k"] = gen.get("top_k")
            return b

        body = build_body(payload_messages, with_video=True)
        use_fallback = False  # video 报错后降级为逐帧多图
        attempt, delay = 0, 5

        while True:
            attempt += 1
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(
                f"{API_BASE}/chat/completions",
                data=data,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                return self._extract_text(resp)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                # 1) video 输入不被接受 -> 降级为多图重试一次
                if (not use_fallback) and ("video" in err_body.lower() or "invalid.*video" in err_body.lower()):
                    print("[Client] video 类型疑似不被接受，降级为逐帧多图重试…")
                    body = build_body(_video_parts_to_images(payload_messages), with_video=True)
                    use_fallback = True
                    continue
                # 2) top_k 参数不被接受 -> 去掉重试一次
                if "top_k" in err_body and "top_k" in body:
                    print("[Client] top_k 疑似不被接受，去掉该参数重试…")
                    body = build_body(body["messages"], with_video=False)
                    continue
                # 3) max_tokens 超限 -> 减半重试一次
                if "max_tokens" in err_body and max_tokens > 4096:
                    print("[Client] max_tokens 疑似超限，减半重试…")
                    max_tokens = max(4096, max_tokens // 2)
                    body["max_tokens"] = max_tokens
                    continue
                # 4) 限流/服务端错误 -> 指数退避重试
                if e.code in (429, 500, 502, 503, 504) and attempt <= 5:
                    print(f"[Client] HTTP {e.code}，{delay}s 后重试 ({attempt}/5)：{err_body[:200]}")
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise RuntimeError(f"DashScope API 调用失败 (HTTP {e.code}): {err_body}") from None
            except urllib.error.URLError as e:
                if attempt <= 5:
                    print(f"[Client] 网络错误，{delay}s 后重试 ({attempt}/5)：{e}")
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise RuntimeError(f"DashScope 网络错误: {e}") from None
