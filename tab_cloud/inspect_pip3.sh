#!/bin/bash
P=$(pgrep -f '[p]ip install' | head -1)
echo "pip pid=$P"
if [ -n "$P" ]; then
  ps -o pid,etime,stat,rss,args -p "$P" | tail -2
  echo "== 打开的文件 =="
  ls -l /proc/$P/fd 2>/dev/null | grep -vE 'pipe|socket|/dev/null' | tail -5
  echo "== CPU/IO =="
  cat /proc/$P/stat 2>/dev/null | awk '{print "utime",$14,"stime",$15}'
  grep -E 'rchar|wchar' /proc/$P/io 2>/dev/null
  echo "== 子进程 =="
  ps --ppid "$P" -o pid,etime,args 2>/dev/null | tail -3
fi
echo "== 目标站连通性 =="
curl -o /dev/null -s -w 'aliyun simple: %{time_total}s %{http_code}\n' --max-time 20 https://mirrors.aliyun.com/pypi/simple/transformers/
curl -o /dev/null -s -w 'aliyun file 5MB: %{time_total}s %{speed_download}B/s\n' --max-time 30 -r 0-5000000 https://mirrors.aliyun.com/pypi/packages/70/1c/58da560016f81c339ae14ab16c98153d51c941544ae568da3cb5b1ceb572/torch-2.8.0-cp310-cp310-manylinux_2_28_x86_64.whl
