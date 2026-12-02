"""验证 SAM3 fp16 与 fp32 的掩码一致性（防止重演 int8 全 0 事故）"""
import sys, time
import numpy as np
import torch
from PIL import Image

SAM = "/root/autodl-tmp/models/sam3"
FRAME = "/root/autodl-tmp/scannet-frames/scene0050_00/00000.jpg"
sys.path.insert(0, "/root/autodl-tmp/tab-agent")
from transformers import Sam3Model, Sam3Processor
from agent.tools.sub_tools import segment_mask

PROMPTS = ["piano", "bench", "sofa"]

proc = Sam3Processor.from_pretrained(SAM)
img = Image.open(FRAME).convert("RGB")

def run(model, tag):
    out = {}
    for p in PROMPTS:
        t0 = time.time()
        mask, res = segment_mask(proc, model, img, p, 0.5)
        n = 0 if mask is None else int(mask.shape[0])
        best = None
        if n:
            try:
                sc = res["scores"].float().cpu().numpy()
                best = float(sc.max())
                idx = int(sc.argmax())
                best = (best, (mask[idx].float().cpu().numpy() > 0.5))
            except Exception:
                best = (0.0, None)
        print(f"  [{tag}] {p:8s} {time.time()-t0:.2f}s masks={n} best_score={None if best is None else round(best[0],4)}")
        out[p] = (n, best)
    return out

print("== fp16 ==")
m16 = Sam3Model.from_pretrained(SAM, dtype=torch.float16).to("cuda:0")
r16 = run(m16, "fp16")
del m16
torch.cuda.empty_cache()

print("== fp32 ==")
m32 = Sam3Model.from_pretrained(SAM).to("cuda:0")
r32 = run(m32, "fp32")
del m32

print("== 对比 ==")
for p in PROMPTS:
    n16, b16 = r16[p]
    n32, b32 = r32[p]
    iou = None
    if b16 and b32 and b16[1] is not None and b32[1] is not None:
        a, b = b16[1], b32[1]
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        iou = float(inter / union) if union else 1.0
    print(f"  {p:8s} masks16={n16} masks32={n32} IoU={None if iou is None else round(iou,4)}")
