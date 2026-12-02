/root/miniconda3/bin/pip install -q torchao==0.5.0 2>&1 | tail -1
/root/miniconda3/bin/python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda_ok", torch.cuda.is_available())
from torchao.quantization import quantize_, Int8WeightOnlyConfig
print("torchao import OK")
from transformers import Sam3Processor, Sam3Model
print("Sam3 import OK")
EOF
