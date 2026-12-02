#!/bin/bash
# 干掉旧的 janitor 进程（只匹配 janitor.sh，不匹配自身）
me=$$
for p in $(pgrep -f 'bash /root/janitor\.sh'); do
  [ "$p" = "$me" ] && continue
  kill "$p" 2>/dev/null && echo "killed janitor $p"
done
sleep 1
pgrep -f 'bash /root/janitor\.sh' | wc -l
