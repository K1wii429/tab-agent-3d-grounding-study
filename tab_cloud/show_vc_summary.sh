#!/bin/bash
echo "=== 日志尾部（含汇总）==="
tail -32 /root/vc/vc_full.log | tr -d '\r'
echo
echo "=== 结果行数 ==="
wc -l < /root/vc/results.jsonl
echo
echo "=== 打包 ==="
ls -lh /root/vc/vc_full.tgz 2>/dev/null || tar czf /root/vc/vc_full.tgz -C /root vc/results.jsonl vc/vc_full.log
ls -lh /root/vc/vc_full.tgz
