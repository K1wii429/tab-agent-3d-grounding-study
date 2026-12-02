#!/bin/bash
echo "=== run_gate 进程 ==="
ps aux | grep -a '[r]un_gate.sh' | awk '{print $2, $9, $11, $12, $13}'
echo
echo "=== run_benchmark 进程 ==="
ps aux | grep -a '[r]un_benchmark.py' | awk '{print $2, $9, $13, $14}' | head -5
echo
echo "=== 结果计数 ==="
echo "off: $(ls /root/autodl-tmp/gate_off/res_q*.json 2>/dev/null | wc -l)"
echo "on : $(ls /root/autodl-tmp/gate_on/res_q*.json 2>/dev/null | wc -l)"
echo
echo "=== 日志头部（看是第几次启动）==="
grep -a 'GATE START' /root/gate/gate.log | tail -3
echo
echo "=== 当前进度行 ==="
grep -a 'ARM ' /root/gate/gate.log | tail -4
grep -a 'query [0-9]*/250' /root/gate/gate.log | tail -2
echo
echo "=== 磁盘 ==="
df -h /root/autodl-tmp | tail -1
