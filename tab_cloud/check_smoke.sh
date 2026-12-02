#!/bin/bash
echo "=== smoke.jsonl 原始内容（第一条）==="
head -1 /root/pool/smoke.jsonl
echo
echo "=== 是否含 clusters 字段 ==="
grep -c '"clusters"' /root/pool/smoke.jsonl || echo 0
echo
echo "=== 远程脚本是否含 clusters_dbg ==="
grep -c 'clusters_dbg' /root/pool_offline_eval.py || echo 0
echo
echo "=== 行数 ==="
wc -l < /root/pool/smoke.jsonl
