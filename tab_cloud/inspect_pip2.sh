#!/bin/bash
echo "== /tmp 目录结构 =="
ls -la /tmp/ | head -12
for d in /tmp/tmp*; do echo "-- $d"; ls -la "$d" 2>/dev/null | head -4; done
echo "== pip 打开的文件 =="
ls -l /proc/4497/fd 2>/dev/null | grep -vE 'pipe|socket|/dev' | tail -8
echo "== 进程树 =="
ps -eo pid,ppid,etime,args | grep -E '[p]ip|[t]abenv' | head -4
echo "== pip cache =="
du -sm /root/.cache/pip 2>/dev/null
