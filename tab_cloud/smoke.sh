#!/bin/bash
# vLLM 烟测：文本 + 场景数据完整性
echo "=== 文本生成测试 ==="
curl -s --max-time 90 http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-vl-32b-awq","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":8}' | head -c 500
echo
echo "=== 场景数据完整性 ==="
echo "frames 场景数: $(ls /root/autodl-tmp/scannet-frames | wc -l)"
echo "dataset 场景数: $(ls /root/autodl-tmp/scannet-dataset | wc -l)"
for s in $(ls /root/autodl-tmp/scannet-frames | head -3); do
  echo "$s: $(ls /root/autodl-tmp/scannet-frames/$s/*.jpg 2>/dev/null | wc -l) jpg, $(ls /root/autodl-tmp/scannet-dataset/$s 2>/dev/null | wc -l) info"
done
echo "残留 .part 文件: $(find /root/autodl-tmp/scannet-frames /root/autodl-tmp/scannet-dataset -name '*.part' 2>/dev/null | wc -l)"
echo "=== 显存 ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
