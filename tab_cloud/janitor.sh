#!/bin/bash
# 常驻磁盘巡检：占用 >=80% 时清掉掩码缓存（纯加速缓存，删了安全），并记录
LOG=/root/janitor.log
while true; do
  used=$(df /root/autodl-tmp | awk 'NR==2{gsub("%","",$5); print $5}')
  if [ "$used" -ge 80 ]; then
    sz=$(du -sh /root/autodl-tmp/mask_cache 2>/dev/null | cut -f1)
    rm -rf /root/autodl-tmp/mask_cache/* 2>/dev/null
    echo "$(date '+%F %T') 磁盘 ${used}% -> 清理掩码缓存 (${sz})" >> "$LOG"
  fi
  sleep 300
done
