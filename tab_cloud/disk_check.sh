#!/bin/bash
echo "== 缓存大小 =="
du -sh /root/autodl-tmp/mask_cache 2>/dev/null
ls /root/autodl-tmp/mask_cache | head -5
echo "文件数: $(ls /root/autodl-tmp/mask_cache | wc -l)"
echo "== 磁盘 =="
df -h /root/autodl-tmp | tail -1
echo "== 大目录 TOP =="
du -sh /root/autodl-tmp/* 2>/dev/null | sort -h | tail -6
