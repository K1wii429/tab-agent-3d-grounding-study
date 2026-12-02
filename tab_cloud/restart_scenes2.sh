#!/bin/bash
# 绕过 pick_base 探测，直接用 hf-mirror
echo "== HEAD 检查 =="
curl -sIL --max-time 20 https://hf-mirror.com/datasets/WHB139426/Scannet/resolve/main/README.md | grep -E '^HTTP' | head -3
curl -sIL --max-time 20 https://hf-mirror.com/datasets/WHB139426/Scannet/resolve/main/scannet-dataset.zip | grep -E '^HTTP' | head -3

cd /root/autodl-tmp/tab_cloud
sed -i 's|^    base = pick_base()|    base = "https://hf-mirror.com"  # 探测路径 404，直接指定|' download_scenes.py
grep -n 'base = ' download_scenes.py | head -3

pkill -f "[d]ownload_scenes" 2>/dev/null || true
sleep 2
nohup /root/miniconda3/bin/python -u download_scenes.py \
  --anno /root/autodl-tmp/tab_cloud/data/scanref/anno_ab2.json \
  --out_root /root/autodl-tmp > /root/scenes_dl.log 2>&1 &
echo "RESTARTED pid=$!"
sleep 30
tail -15 /root/scenes_dl.log
