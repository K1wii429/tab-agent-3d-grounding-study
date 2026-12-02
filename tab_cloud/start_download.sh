#!/bin/bash
# 补齐 250 条涉及的全部场景（frames + dataset），断点续传
mkdir -p /root/autodl-tmp/tab_cloud/data/scanref
cd /root/autodl-tmp/tab_cloud || exit 1
export HF_ENDPOINT=https://hf-mirror.com
nohup /root/autodl-tmp/tabenv/bin/python -u download_scenes_bulk.py \
  --anno /root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json \
  --out_root /root/autodl-tmp \
  > /root/dl_scenes.log 2>&1 &
echo "DOWNLOAD_STARTED pid=$!"
sleep 20
tail -6 /root/dl_scenes.log
