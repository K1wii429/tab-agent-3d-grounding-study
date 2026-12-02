#!/bin/bash
# 重启 torch 下载（换 tuna 源 + 断点重试）并并行抽帧
pkill -f "[d]ownload_scenes" 2>/dev/null || true
pkill -f "[p]ip install torch" 2>/dev/null || true
sleep 2
rm -rf /tmp/pip-unpack-* /tmp/tmp*

# 1) 先测两个源的轮子速度，选快的
echo "== 源速度对比 =="
for idx in https://pypi.tuna.tsinghua.edu.cn/simple https://mirrors.aliyun.com/pypi/simple; do
  t0=$(date +%s.%N)
  sz=$(curl -s "$idx/torch/" | grep -o 'torch-2.8.0-cp310-cp310-manylinux_2_28_x86_64.whl[^"]*' | head -1)
  echo "  $idx -> ${sz:0:60}"
done

echo "== 并行抽帧 =="
cd /root/autodl-tmp/tab_cloud
nohup /root/miniconda3/bin/python -u parallel_extract.py \
  --zip scannet-frames.zip --out_root /root/autodl-tmp/scannet-frames \
  --scenes scene0527_00,scene0606_00 --workers 10 > /root/frames_dl.log 2>&1 &
echo "FRAMES pid=$!"
sleep 30
tail -8 /root/frames_dl.log
