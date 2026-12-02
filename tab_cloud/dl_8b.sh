#!/bin/bash
# 下载 Qwen3-VL-8B-Instruct-AWQ-4bit（hf-mirror 直连 + aria2）
set -e
export PATH=/root/miniconda3/bin:$PATH
D=/root/autodl-tmp/models/qwen3-vl-8b-awq
mkdir -p $D
API=https://hf-mirror.com/api/models/cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit/tree/main
for f in $(curl -s $API | /root/miniconda3/bin/python -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin) if x['type']=='file']"); do
  echo "--- $f"
  aria2c -x 16 -s 16 -c --max-tries=20 --retry-wait=5 -d $D -o "$f" \
    "https://hf-mirror.com/cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit/resolve/main/$f" 2>&1 | tail -2
done
echo "=== 校验 ==="
ls -la $D/
/root/miniconda3/bin/python - <<'EOF'
import json, glob, os, struct
D = "/root/autodl-tmp/models/qwen3-vl-8b-awq"
cfg = json.load(open(D + "/config.json"))
print("arch:", cfg.get("architectures"), "| quant:", cfg.get("quantization_config", {}).get("quant_method"))
total = 0
for fp in sorted(glob.glob(D + "/model-*.safetensors")):
    sz = os.path.getsize(fp)
    total += sz
    with open(fp, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    need = 8 + n + max((v.get("data_offsets", [0,0])[1] for k,v in hdr.items() if k != "__metadata__"), default=0)
    print(os.path.basename(fp), f"{sz/1e9:.2f}GB", "OK" if need <= sz else "TRUNCATED")
pp = D + "/preprocessor_config.json"
c = json.load(open(pp)); c["size"]["longest_edge"] = 401408; c["size"]["shortest_edge"] = 65536
json.dump(c, open(pp, "w"), indent=2)
print("total", round(total/1e9,2), "GB | preprocessor capped")
EOF
