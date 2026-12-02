#!/bin/bash
# 网络诊断：真实下载速度（跟随重定向）
URL_D="https://huggingface.co/datasets/WHB139426/Scannet/resolve/main/scannet-dataset.zip"
URL_M="https://hf-mirror.com/datasets/WHB139426/Scannet/resolve/main/scannet-dataset.zip"

echo "== 不带加速，HF 直连（-L） =="
curl -L -o /dev/null -s -w 'time=%{time_total}s speed=%{speed_download}B/s code=%{http_code}\n' --max-time 60 -r 0-3000000 "$URL_D"

echo "== 不带加速，hf-mirror（-L） =="
curl -L -o /dev/null -s -w 'time=%{time_total}s speed=%{speed_download}B/s code=%{http_code}\n' --max-time 60 -r 0-3000000 "$URL_M"

echo "== 开学术加速后，HF 直连（-L） =="
source /etc/network_turbo >/dev/null 2>&1
echo "http_proxy=$http_proxy https_proxy=$https_proxy"
curl -L -o /dev/null -s -w 'time=%{time_total}s speed=%{speed_download}B/s code=%{http_code}\n' --max-time 60 -r 0-3000000 "$URL_D"

echo "== 当前进度 =="
du -sh /root/autodl-tmp/scannet-frames /root/autodl-tmp/scannet-dataset 2>/dev/null
tail -3 /root/scenes_dl.log
echo "== sam3 =="
tail -1 /root/sam3_dl.log
ls -la /root/autodl-tmp/models/sam3/ 2>/dev/null | head -5
echo "== env =="
tail -2 /root/env_install.log
