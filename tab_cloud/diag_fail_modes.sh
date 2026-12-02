#!/bin/bash
echo "== 各类 Abort 原因统计 =="
grep -ao 'Abort\[[^]]*\]' /root/run_full250.log | sed 's/Abort\[//' | cut -c1-90 | sort | uniq -c | sort -rn | head -10
echo
echo "== 未解析到 Action（格式化重试）出现次数 =="
grep -ac '未解析到 Action' /root/run_full250.log
echo "== 空响应重试次数 =="
grep -ac '收到空响应' /root/run_full250.log
echo
echo "== mask_filter 缓存文件命名相关代码 =="
grep -rn "mask_filter_" /root/autodl-tmp/tab-agent/agent/tools/*.py 2>/dev/null | head -5
