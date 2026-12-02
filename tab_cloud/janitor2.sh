#!/bin/bash
# 磁盘守卫 v2：
#   1) 删掉已完成查询的工作区（results_full250 里已有 res_qNNN.json 的）
#   2) 占用 >=80% 时清掩码缓存
WS=/root/autodl-tmp/ws_full250
OUT=/root/autodl-tmp/results_full250
LOG=/root/janitor.log

while true; do
  # 1) 已完成的查询工作区
  for d in "$WS"/q*; do
    [ -d "$d" ] || continue
    q=$(basename "$d")
    if [ -f "$OUT/res_${q}.json" ]; then
      sz=$(du -sh "$d" 2>/dev/null | cut -f1)
      rm -rf "$d"
      echo "$(date '+%F %T') 删除已完成工作区 $d (${sz})" >> "$LOG"
    fi
  done

  # 2) 磁盘兜底
  used=$(df /root/autodl-tmp | awk 'NR==2{gsub("%","",$5); print $5}')
  if [ "$used" -ge 80 ]; then
    sz=$(du -sh /root/autodl-tmp/mask_cache 2>/dev/null | cut -f1)
    rm -rf /root/autodl-tmp/mask_cache/* 2>/dev/null
    echo "$(date '+%F %T') 磁盘 ${used}% -> 清理掩码缓存 (${sz})" >> "$LOG"
  fi
  sleep 120
done
