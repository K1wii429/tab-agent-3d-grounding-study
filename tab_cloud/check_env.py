import sys
print("python", sys.version.split()[0])
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), "| cc:", torch.cuda.get_device_capability(0))
import transformers
print("transformers", transformers.__version__)
import PIL
print("PIL", PIL.__version__)
import open3d
print("open3d", open3d.__version__)
try:
    from transformers import Sam3Model, Sam3Processor
    print("Sam3 import OK")
except Exception as e:
    print("Sam3 import FAIL:", repr(e)[:300])
try:
    import qwen_vl_utils
    print("qwen_vl_utils OK")
except Exception as e:
    print("qwen_vl_utils FAIL:", repr(e)[:200])
try:
    import accelerate
    print("accelerate", accelerate.__version__)
except Exception as e:
    print("accelerate FAIL:", repr(e)[:200])
try:
    import numpy, scipy, natsort
    print("numpy", numpy.__version__, "| scipy", scipy.__version__)
except Exception as e:
    print("misc FAIL:", repr(e)[:200])
