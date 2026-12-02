#!/bin/bash
L=$(ls -t /root/autodl-tmp/results/eval_*.log | head -1)
grep -n -B4 -A14 "Error executing tool masks_filter" "$L" | head -60
echo "=== cache/mask dirs ==="
ls /root/autodl-tmp/eval_workspace/ 2>/dev/null
ls /root/autodl-tmp/eval_workspace/q000/ 2>/dev/null | head -8
ls /root/autodl-tmp/mask_cache 2>/dev/null | head -5
