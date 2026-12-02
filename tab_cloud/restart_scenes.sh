#!/bin/bash
# 切到 hf-mirror 重跑场景抽取
pkill -f "[d]ownload_scenes" 2>/dev/null || true
sleep 2
cd /root/autodl-tmp/tab_cloud
# 强制只用 hf-mirror（HF 直连在当前区域不可用）
sed -i 's|BASES = \["https://huggingface.co", "https://hf-mirror.com"\]|BASES = ["https://hf-mirror.com"]|' download_scenes.py
grep -n 'BASES =' download_scenes.py
nohup /root/miniconda3/bin/python -u download_scenes.py \
  --anno /root/autodl-tmp/tab_cloud/data/scanref/anno_ab2.json \
  --out_root /root/autodl-tmp > /root/scenes_dl.log 2>&1 &
echo "RESTARTED pid=$!"
sleep 25
tail -12 /root/scenes_dl.log
