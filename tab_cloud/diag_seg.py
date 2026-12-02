import os, torch, glob
os.environ.setdefault("TAB_SAM_DEVICE", "cuda:0")
os.environ.setdefault("TAB_SAM_INT8", "1")
os.chdir("/root/autodl-tmp/tab-agent")
from transformers import Sam3Processor, Sam3Model
from PIL import Image

p = "/root/autodl-tmp/eval_workspace/q000/reference_image_mask_results.pth"
if os.path.exists(p):
    d = torch.load(p, map_location="cpu", weights_only=False)
    print("pth type:", type(d))
    if isinstance(d, dict):
        for k, v in list(d.items())[:3]:
            print(" key:", k, type(v), (len(v) if hasattr(v, "__len__") else ""))
    elif isinstance(d, list):
        print(" list len:", len(d))
else:
    print("no pth")

import importlib
import agent.tools.sub_tools as st
importlib.reload(st)
proc = st.Sam3Processor.from_pretrained("/root/autodl-tmp/models/sam3")
import agent.loop as L
m = L.AgentLoop.initialize_sam_model(L, "/root/autodl-tmp/models/sam3")
print("model device:", next(m.parameters()).device, m.dtype if hasattr(m, 'dtype') else '')
img = Image.open("/root/autodl-tmp/scannet-frames/scene0527_00/00202.jpg").convert("RGB")
mask, score = st.segment_mask(proc, m, img, "white towel", threshold=0.5)
print("mask:", None if mask is None else (mask.shape, mask.sum().item() if hasattr(mask, 'sum') else mask))
print("score:", score)
