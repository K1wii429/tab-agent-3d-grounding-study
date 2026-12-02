#!/bin/bash
echo "== env7 日志 =="
cat /root/env7.log
echo "== pip 进程 =="
P=$(pgrep -f '[p]ip install' | head -1)
echo "pid=$P"
if [ -n "$P" ]; then
  ls -l /proc/$P/fd 2>/dev/null | grep -oE '/[^ ]*\.whl' | tail -2
  R1=$(awk '/rchar/{print $2}' /proc/$P/io)
  sleep 15
  R2=$(awk '/rchar/{print $2}' /proc/$P/io)
  echo "rchar: $R1 -> $R2  ($(( (R2-R1)/1024/15 )) KB/s)"
fi
echo "== 已装 =="
ls /root/autodl-tmp/tabenv/lib/python3.10/site-packages | grep -cE '.dist-info'
