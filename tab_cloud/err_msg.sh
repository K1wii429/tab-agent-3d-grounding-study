#!/bin/bash
L=$(ls -t /root/autodl-tmp/results/eval_*.log | head -1)
grep -E "DashScope API 调用失败|HTTP 4|HTTP 5|ctx 压力|ConnectionError|ReadTimeout" "$L" | tail -8
echo "=== q001 短命过程 ==="
awk '/\[query 2\/2\]/,0' "$L" | grep -E "Action:|Observation|失败|Abort|iou=" | head -12
