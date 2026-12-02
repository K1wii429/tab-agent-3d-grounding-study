#!/bin/bash
OUT=/root/autodl-tmp/results_full250
echo "== 完成条数 =="
ls "$OUT"/res_q*.json 2>/dev/null | wc -l
echo "== 最近一条 =="
tail -1 "$OUT"/results.jsonl 2>/dev/null | cut -c1-260
echo "== token =="
tail -1 "$OUT"/usage.jsonl 2>/dev/null
echo "== 进度日志 =="
tail -3 /root/run_full250.log 2>/dev/null
echo "== 磁盘/显存 =="
df -h /root/autodl-tmp | tail -1
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "== 场景数据 =="
ls /root/autodl-tmp/scannet-dataset | wc -l
ls /root/autodl-tmp/scannet-frames | wc -l
