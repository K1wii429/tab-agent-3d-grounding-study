#!/bin/bash
echo "== aria2 是否存在 =="
which aria2c && aria2c --version | head -1
echo "== 取一条 URL 看原样 =="
head -1 /root/urls.tsv | cut -c1-200
URL=$(head -1 /root/urls.tsv | cut -f1)
echo "url len=${#URL}"
echo "== 直接 curl 该 URL（前 2MB） =="
curl -o /dev/null -sSL -w 'code=%{http_code} time=%{time_total}s speed=%{speed_download}B/s\n' \
  --max-time 40 -r 0-2000000 "$URL"
echo "== aria2 单跑（完整输出） =="
aria2c -x8 -s8 -k1M -d /root/wheels -o _test.whl --console-log-level=notice "$URL" 2>&1 | tail -12
ls -la /root/wheels/_test.whl 2>/dev/null
rm -f /root/wheels/_test.whl
