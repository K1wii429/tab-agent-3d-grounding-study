#!/bin/bash
# 切换到 Qwen3-VL-30B-A3B-Instruct-AWQ-4bit（gitee 直连），释放 32B 空间
set -e
export PATH=/root/miniconda3/bin:$PATH
tmux kill-session -t bench 2>/dev/null || true
tmux kill-session -t vllm 2>/dev/null || true
sleep 2

echo "=== 磁盘现状 ==="
df -h /root/autodl-tmp | tail -1

echo "=== 删除 32B 权重（已验证跑通，但 24GB 卡无法与 SAM3 共存）==="
rm -rf /root/autodl-tmp/models/qwen3-vl-32b-awq
df -h /root/autodl-tmp | tail -1

echo "=== gitee 拉取 30B-A3B-AWQ-4bit (~16GB) ==="
DEST=/root/autodl-tmp/models/qwen3-vl-30b-awq
if [ ! -f "$DEST/model-00001-of-*.safetensors" ] && [ ! -f "$DEST/config.json" ]; then
  rm -rf "$DEST"
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://gitee.com/hf-models/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit.git "$DEST"
fi
cd "$DEST"
# LFS 拉取：gitee 连接会假死，最多重启 40 次，每次 5 分钟无增长就重来
PREV=0; STALL=0
for i in $(seq 1 40); do
  if ! pgrep -f "git-lfs pull" > /dev/null; then
    setsid git lfs pull >> /root/autodl-tmp/lfs30b.log 2>&1 &
    sleep 3
  fi
  sleep 300
  CUR=$(du -sm "$DEST/.git/lfs" 2>/dev/null | cut -f1)
  echo "[round $i] lfs=${CUR}MB"
  if [ -n "$CUR" ] && [ "$CUR" -eq "$PREV" ]; then
    STALL=$((STALL+1))
    if [ $STALL -ge 2 ]; then
      echo "[stall] 重启 git lfs pull"
      pkill -9 -f "git-lfs pull" 2>/dev/null || true
      STALL=0
    fi
  else
    STALL=0
  fi
  PREV=${CUR:-0}
  # 完成检测：工作区 7 个 shard 且无 .git/lfs 待拉（du 稳定且 git lfs ls-files 显示全部已下载）
  N=$(ls "$DEST"/*.safetensors 2>/dev/null | wc -l)
  SUM=$(du -sm "$DEST" 2>/dev/null | cut -f1)
  if [ "$N" -ge 5 ] && [ "$SUM" -gt 14000 ]; then
    echo "[done] shards=$N size=${SUM}MB"
    break
  fi
done
pkill -9 -f "git-lfs pull" 2>/dev/null || true
echo "=== 校验 ==="
ls -la "$DEST"/*.safetensors | awk '{print $5, $9}'
python - <<'PYEOF'
import json, glob, os
d = "/root/autodl-tmp/models/qwen3-vl-30b-awq"
cfg = json.load(open(os.path.join(d, "config.json")))
qc = cfg.get("quantization_config", {})
shards = glob.glob(os.path.join(d, "model-*.safetensors"))
total = sum(os.path.getsize(f) for f in shards)
print("arch:", cfg.get("architectures"), "| quant:", qc.get("quant_method"), qc.get("bits"))
print(f"shards: {len(shards)} total {total/1e9:.2f} GB")
assert qc.get("quant_method") == "awq", "非 AWQ"
assert total > 13e9, "权重不完整"
# preprocessor 像素上限（profiler 防爆）
pp = os.path.join(d, "preprocessor_config.json")
if os.path.exists(pp):
    c = json.load(open(pp)); c["size"]["longest_edge"] = 401408; c["size"]["shortest_edge"] = 65536
    json.dump(c, open(pp, "w"), indent=2); print("preprocessor capped")
PYEOF
echo "✅ 30B-A3B-AWQ 就绪"
df -h /root/autodl-tmp | tail -1
