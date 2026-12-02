#!/bin/bash
L=$(ls -t /root/autodl-tmp/results/eval_*.log | head -1)
echo "log: $L"
grep -A6 "Traceback" "$L" | head -24
echo "=== q001 过程（Step 5 之后）==="
awk '/\[query 1\/2\]/,0' "$L" | grep -E "Action:|Observation|Error|error|Abort|no_bbox|iou|Step" | head -30
