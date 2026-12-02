#!/bin/bash
echo "== 临时下载目录内容 =="
for d in /tmp/tmp*; do
  echo "-- $d ($(du -sm "$d" 2>/dev/null | cut -f1) MB)"
  find "$d" -maxdepth 2 \( -name '*.whl' -o -name '*.tar.gz' \) -printf '   %f %s\n' 2>/dev/null | head -3
done
echo "== 已安装包 =="
ls /root/autodl-tmp/tabenv/lib/python3.10/site-packages 2>/dev/null | grep -vE '^(pip|setuptools|wheel|_distutils)' | head -20
echo "== pip 进程 =="
pgrep -af '[p]ip install' | head -2
