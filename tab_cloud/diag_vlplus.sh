#!/bin/bash
echo "== 异常上下文 =="
grep -an -B4 -A22 'Traceback' /root/run_vlplus.log | tail -45
echo ""
echo "== 最后几步 =="
grep -aoE 'Action: [a-z_]+' /root/run_vlplus.log | tail -10
