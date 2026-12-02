import os, sys, time
import torch

SAM = "/root/autodl-tmp/models/sam3"
FRAME = "/root/autodl-tmp/scannet-frames/scene0050_00/00000.jpg"
sys.path.insert(0, "/root/autodl-tmp/tab-agent")

from transformers import Sam3Model, Sam3Processor

t0 = time.time()
proc = Sam3Processor.from_pretrained(SAM)
model = Sam3Model.from_pretrained(SAM, dtype=torch.float16).to("cuda:0")
print(f"[load] {time.time()-t0:.1f}s | VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB")

from PIL import Image
img = Image.open(FRAME).convert("RGB")
print("frame size:", img.size)

from agent.tools.sub_tools import segment_mask, segment_mask_batch

t0 = time.time()
mask, res = segment_mask(proc, model, img, "sofa", 0.5)
dt = time.time() - t0
n = 0 if mask is None else (mask.shape[0] if mask.ndim == 3 else 1)
scores = None
if n:
    try:
        scores = [round(float(s), 4) for s in res["scores"][:3]]
    except Exception:
        pass
print(f"[single fp16] {dt*1000:.0f} ms | masks={n} scores={scores}")

# batch 8 测吞吐（transformers 5.4 的 Sam3 文本 prompt 批前向有 batch bug，仅做探测）
imgs = [img] * 4
try:
    t0 = time.time()
    masks, _ = segment_mask_batch(proc, model, imgs, "sofa", 0.5)
    dt8 = time.time() - t0
    print(f"[batch4 fp16] {dt8:.2f} s | {dt8/4*1000:.0f} ms/frame | peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
except Exception as e:
    print("[batch4 fp16] FAIL:", repr(e)[:160])

# 串行 8 帧测吞吐（实际使用路径）
t0 = time.time()
for _ in range(8):
    segment_mask(proc, model, img, "sofa", 0.5)
dt8 = time.time() - t0
print(f"[serial fp16] {dt8:.2f} s / 8 frames = {dt8/8*1000:.0f} ms/frame | peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print("per-query estimate (400 frames):", f"{400*dt8/8:.0f} s")
