#!/bin/bash
# 云端 smoke：1) 中转站连通性 2) SAM3 fp16 GPU 推理
echo "=========== 1. 中转站 ==========="
export DASHSCOPE_API_KEY=$(cat /root/relay_key)
export DASHSCOPE_BASE_URL=https://tokendance.space/gateway/v1
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import base64, json, os, time, urllib.request
B = os.environ["DASHSCOPE_BASE_URL"].rstrip("/")
K = os.environ["DASHSCOPE_API_KEY"]
img = open("/root/autodl-tmp/scannet-frames/scene0527_00/00000.jpg","rb").read()
b64 = base64.b64encode(img).decode()
body = {"model":"qwen3.5-flash","enable_thinking":False,"max_tokens":16,"messages":[
    {"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+b64}},
                             {"type":"text","text":"Answer only YES or NO: is there a towel in this image?"}]}]}
req = urllib.request.Request(B+"/chat/completions", data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type":"application/json","Authorization":"Bearer "+K})
t0=time.time()
try:
    r = json.load(urllib.request.urlopen(req, timeout=90))
    print(f"  OK {time.time()-t0:.2f}s usage={r.get('usage')} answer={r['choices'][0]['message']['content']!r}")
except Exception as e:
    print("  FAIL", type(e).__name__, str(e)[:300])
PY

echo "=========== 2. SAM3 fp16 GPU ==========="
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import time, torch, numpy as np
from PIL import Image
from transformers import Sam3Model, Sam3Processor
p = "/root/autodl-tmp/models/sam3"
t0 = time.time()
model = Sam3Model.from_pretrained(p, dtype=torch.float16).to("cuda:0").eval()
proc = Sam3Processor.from_pretrained(p)
print(f"  load {time.time()-t0:.1f}s, VRAM {torch.cuda.memory_allocated()/1e9:.2f}GB")
img = Image.open("/root/autodl-tmp/scannet-frames/scene0527_00/00000.jpg").convert("RGB")
inputs = proc(images=img, text="towel", return_tensors="pt")
inputs = {k: (v.to("cuda:0").half() if v.dtype.is_floating_point else v.to("cuda:0")) for k, v in inputs.items() if hasattr(v,"dtype")}
with torch.no_grad():
    t1 = time.time(); out = model(**inputs); dt = time.time()-t1
post = proc.post_process_instance_segmentation(out, threshold=0.5, mask_threshold=0.5,
        target_sizes=[img.size[::-1]])[0]
masks = post["masks"].cpu().numpy()
print(f"  forward {dt*1000:.0f}ms, masks={masks.shape}, scores={post['scores'].cpu().numpy().round(3)}, nonzero={int((masks.sum(axis=(1,2))>0).sum())}")
print("  peak VRAM %.2f GB" % (torch.cuda.max_memory_allocated()/1e9))
PY
echo "SMOKE_DONE"
