import os, torch, importlib
os.chdir("/root/autodl-tmp/tab-agent")
sys_path_fixed = True
import sys
sys.path.insert(0, "/root/autodl-tmp/tab-agent")
from transformers import Sam3Processor, Sam3Model
from PIL import Image
from torchao.quantization import quantize_, int8_weight_only
import agent.tools.sub_tools as st

proc = Sam3Processor.from_pretrained("/root/autodl-tmp/models/sam3")
img = Image.open("/root/autodl-tmp/scannet-frames/scene0527_00/00202.jpg").convert("RGB")
img2 = Image.open("/root/autodl-tmp/scannet-frames/scene0606_00/00186.jpg").convert("RGB")

# fp16
m16 = Sam3Model.from_pretrained("/root/autodl-tmp/models/sam3", torch_dtype=torch.float16).cuda()
for im, cls in ((img, "white towel"), (img2, "chair")):
    mask, res = st.segment_mask(proc, m16, im, cls, 0.5)
    print(f"FP16 {cls}: {0 if mask is None else len(res['masks'])} masks, scores={res['scores'].tolist() if len(res['scores']) else []}")
del m16; torch.cuda.empty_cache()

# int8 weight-only
m8 = Sam3Model.from_pretrained("/root/autodl-tmp/models/sam3", torch_dtype=torch.float16)
quantize_(m8, int8_weight_only())
m8 = m8.cuda()
for im, cls in ((img, "white towel"), (img2, "chair")):
    mask, res = st.segment_mask(proc, m8, im, cls, 0.5)
    print(f"INT8 {cls}: {0 if mask is None else len(res['masks'])} masks, scores={res['scores'].tolist() if len(res['scores']) else []}")
print("vram MB:", torch.cuda.memory_allocated()//2**20)
