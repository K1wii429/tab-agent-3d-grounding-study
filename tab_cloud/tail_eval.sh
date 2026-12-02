#!/bin/bash
# 查看最新评测日志
L=$(ls -t /root/autodl-tmp/results/eval_*.log 2>/dev/null | head -1)
if [ -z "$L" ]; then echo "尚无评测日志"; ls /root/autodl-tmp/results/; exit 0; fi
echo "=== $L (tail 30) ==="
tail -30 "$L"
echo "=== res 文件 ==="
ls /root/autodl-tmp/results/res_q*.json 2>/dev/null
