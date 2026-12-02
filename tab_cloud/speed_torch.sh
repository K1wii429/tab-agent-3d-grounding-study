#!/bin/bash
# 测 torch 轮子的真实下载速度，选快的源重装环境
WHEEL='torch-2.8.0-cp310-cp310-manylinux_2_28_x86_64.whl'

for base in https://pypi.tuna.tsinghua.edu.cn https://mirrors.aliyun.com; do
  url=$(curl -s --max-time 30 "$base/pypi/simple/torch/" 2>/dev/null | grep -o 'href="[^"]*'"$WHEEL"'[^"]*"' | head -1 | sed 's/href="//;s/"$//')
  if [ -z "$url" ]; then
    url=$(curl -s --max-time 30 "$base/simple/torch/" 2>/dev/null | grep -o 'href="[^"]*'"$WHEEL"'[^"]*"' | head -1 | sed 's/href="//;s/"$//')
  fi
  # 相对路径补全
  case "$url" in
    http*) ;;
    /*) url="$base$url" ;;
  esac
  echo "== $base =="
  echo "  url=${url:0:110}"
  curl -L -o /dev/null -s -w '  50MB: %{time_total}s %{speed_download}B/s\n' --max-time 90 -r 0-50000000 "$url"
done

echo "== 帧进度 =="
tail -4 /root/frames_dl.log
du -sh /root/autodl-tmp/scannet-frames
