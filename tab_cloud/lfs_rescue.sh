#!/bin/bash
# LFS 空间自救：已物化的 shard 删除其 .git/lfs 对象副本，腾空间拉剩余
set -e
export PATH=/root/miniconda3/bin:$PATH
D=/root/autodl-tmp/models/qwen3-vl-30b-awq

echo "=== 清缓存腾空间 ==="
rm -rf /root/.cache/pip /root/.cache/modelscope /var/cache/apt/archives/*.deb 2>/dev/null || true
df -h /root/autodl-tmp | tail -1

cd $D
echo "=== shard 状态（工作区 vs LFS 对象）==="
timeout 30 git lfs ls-files -l 2>/dev/null | head -10

python - <<'PYEOF'
import subprocess, os, glob
D = "/root/autodl-tmp/models/qwen3-vl-30b-awq"
os.chdir(D)
# git lfs ls-files -l 输出: oid sha256:<hash> size:<n> path
out = subprocess.run(["git", "lfs", "ls-files", "-l"], capture_output=True, text=True, timeout=60).stdout
freed = 0
for line in out.strip().splitlines():
    parts = line.split()
    if len(parts) < 4:
        continue
    oid = parts[1].replace("sha256:", "")
    path = parts[-1]
    wf = os.path.join(D, path)
    # 工作区已有完整文件（>1GB 且不是 LFS 指针 135B）-> 删对象副本
    if os.path.exists(wf) and os.path.getsize(wf) > 1e9:
        obj = glob.glob(f"/root/autodl-tmp/models/qwen3-vl-30b-awq/.git/lfs/objects/*/*/{oid}")
        for o in obj:
            sz = os.path.getsize(o)
            os.remove(o)
            freed += sz
            print(f"freed {sz/1e9:.2f}GB  {path}")
print(f"total freed {freed/1e9:.2f}GB")
PYEOF

echo "=== 继续拉剩余 ==="
df -h /root/autodl-tmp | tail -1
PREV=0; STALL=0
for i in $(seq 1 30); do
  if ! pgrep -f "git-lfs pull" > /dev/null; then
    setsid git lfs pull >> /root/autodl-tmp/lfs30b.log 2>&1 &
    sleep 3
  fi
  sleep 240
  CUR=$(du -sm "$D/.git/lfs" 2>/dev/null | cut -f1)
  N=$(ls "$D"/*.safetensors 2>/dev/null | wc -l)
  SUM=$(du -sm "$D" 2>/dev/null | cut -f1)
  echo "[round $i] lfsobj=${CUR}MB working_shards=$N working_total=${SUM}MB"
  if [ -n "$CUR" ] && [ "$CUR" -eq "$PREV" ]; then
    STALL=$((STALL+1))
    if [ $STALL -ge 2 ]; then pkill -9 -f "git-lfs pull" 2>/dev/null || true; STALL=0; fi
  else
    STALL=0
  fi
  PREV=${CUR:-0}
  if [ "$N" -ge 5 ]; then
    echo "[pull done] shards=$N"
    break
  fi
done
pkill -9 -f "git-lfs pull" 2>/dev/null || true
echo "=== 最终校验 ==="
ls -la "$D"/*.safetensors | awk '{print $5, $9}'
rm -rf "$D/.git"
df -h /root/autodl-tmp | tail -1
python - <<'PYEOF'
import json, glob, os
d = "/root/autodl-tmp/models/qwen3-vl-30b-awq"
cfg = json.load(open(os.path.join(d, "config.json")))
qc = cfg.get("quantization_config", {})
shards = glob.glob(os.path.join(d, "model-*.safetensors"))
total = sum(os.path.getsize(f) for f in shards)
print("arch:", cfg.get("architectures"), "| quant:", qc.get("quant_method"), qc.get("bits"))
print(f"shards: {len(shards)} total {total/1e9:.2f} GB")
assert qc.get("quant_method") == "awq" and total > 13e9
pp = os.path.join(d, "preprocessor_config.json")
if os.path.exists(pp):
    c = json.load(open(pp)); c["size"]["longest_edge"] = 401408; c["size"]["shortest_edge"] = 65536
    json.dump(c, open(pp, "w"), indent=2); print("preprocessor capped")
print("OK")
PYEOF
