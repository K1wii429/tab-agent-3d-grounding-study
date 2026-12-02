#!/bin/bash
echo "=== q000 IoU/结果 ==="
cat /root/autodl-tmp/results/res_q000.json 2>/dev/null | /root/miniconda3/bin/python -c "import json,sys; d=json.load(sys.stdin); print({k: d[k] for k in ('iou','pred_bbox','gt_bbox') if k in d})" 2>/dev/null || cat /root/autodl-tmp/results/res_q000.json | head -5
echo "=== q001 ==="
cat /root/autodl-tmp/results/res_q001.json 2>/dev/null | /root/miniconda3/bin/python -c "import json,sys; d=json.load(sys.stdin); print({k: d[k] for k in ('iou','pred_bbox','gt_bbox') if k in d})" 2>/dev/null || cat /root/autodl-tmp/results/res_q001.json | head -5
echo "=== 关键步骤日志（q000 完整过程）==="
L=$(ls -t /root/autodl-tmp/results/eval_*.log | head -1)
grep -E "masks_filter|hit|vlm_filter|calculate_bbox|coordinate_transform|iou=|exception" "$L" | head -30
