#!/bin/bash
echo "== 磁盘 =="
df -h / /root/autodl-tmp
echo "== wheels 大小 =="
du -sh /root/wheels
echo "== aria2 debug 日志 =="
U=$(head -1 /root/urls.tsv | cut -f1)
aria2c -x4 -d /root/wheels -o _t2.whl --log-level=debug -l /root/aria2_dbg.log "$U" >/dev/null 2>&1
tail -25 /root/aria2_dbg.log
rm -f /root/wheels/_t2.whl /root/wheels/_t2.whl.aria2
