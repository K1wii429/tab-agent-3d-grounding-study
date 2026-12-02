#!/bin/bash
# E4 数据准备：扫描 104 条 multiple 命中样本的候选特征（与 54 条零分同口径）
set -u
D=/root/e4
mkdir -p "$D"
export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export E1_OUT=$D/hits.jsonl
export E1_PARSED=$D/parsed_hits.jsonl
export E1_K=24
export E1_SKIP_PARSE=1          # 只扫候选，不调 query_parse（省 API）

IDX="${1}"
cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/e1_parse_scan.py "$IDX" /root/anno_250_with_gt.json
echo "退出码 $?"
echo "E4_SCAN_DONE $(date '+%F %T')"
