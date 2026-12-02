#!/bin/bash
# 清除 int8 时代（10:55-14:40 UTC+8 前后写入）的毒缓存：保留时间窗外的旧好缓存
# 判据：mtime 在 int8 smoke 期间且非 towel 之外的类全部重算太激进；
# 稳妥做法：只删 chair 类缓存（毒的是 chair），towel 缓存是 CPU 池时期写的（干净）
cd /root/autodl-tmp/mask_cache
echo "=== 清理前 ==="
ls -la | head -12
# int8 时代写入的所有 chair 缓存（SMOKE11/13 时期）
for f in mask_filter_*chair*t0.5.json mask_filter_*chair*t0.3.json; do
  [ -f "$f" ] && mv "$f" "/root/autodl-tmp/poison_cache_backup/" 2>/dev/null
done
mkdir -p /root/autodl-tmp/poison_cache_backup
for f in mask_filter_*chair*.json; do
  [ -f "$f" ] && mv "$f" /root/autodl-tmp/poison_cache_backup/ 2>/dev/null
done
echo "=== 清理后 ==="
ls -la | head -12
echo "=== 备份区 ==="
ls /root/autodl-tmp/poison_cache_backup/ | head -6
