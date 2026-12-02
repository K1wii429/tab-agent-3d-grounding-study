#!/bin/bash
echo "== 第一行 =="
head -1 /root/urls.tsv | cut -c1-200
U=$(head -1 /root/urls.tsv | cut -f1)
echo "== curl 测试 =="
curl -o /dev/null -sSL -w 'code=%{http_code} time=%{time_total}s speed=%{speed_download}B/s size=%{size_download}\n' \
  --max-time 30 -r 0-2000000 "$U"
echo "== aria2 测试（notice 级日志） =="
aria2c -x4 -s4 -k1M -d /root/wheels -o _t.whl --console-log-level=notice "$U" 2>&1 | tail -10
ls -la /root/wheels/_t.whl 2>/dev/null; rm -f /root/wheels/_t.whl
