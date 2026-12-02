#!/bin/bash
U=$(head -1 /root/urls.tsv | cut -f1)
echo "== 带 UA 测试 =="
aria2c -x8 -s8 -k1M -d /root/wheels -o _t3.whl --console-log-level=notice \
  --user-agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64)" --max-download-limit=0 \
  --timeout=60 --max-tries=3 "$U" 2>&1 | tail -6
ls -la /root/wheels/_t3.whl 2>/dev/null
rm -f /root/wheels/_t3.whl /root/wheels/_t3.whl.aria2
