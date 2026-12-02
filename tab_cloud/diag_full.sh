#!/bin/bash
echo "== 当前时间 =="; date '+%F %T'
echo "== 402/429 匹配行 =="
grep -anE '402|429|Insufficient|Arrearage' /root/run_full250.log | tail -5
echo "== 当前 Step / 当前位置 =="
grep -aoE '^\-\-\- Step [0-9]+' /root/run_full250.log | tail -3
echo "== 最近的 Action =="
grep -aoE 'Action: [a-z_]+\(' /root/run_full250.log | tail -6
echo "== 当前查询 =="
grep -a 'query [0-9]*/250' /root/run_full250.log | tail -2
echo "== 最近 usage =="
tail -3 /root/autodl-tmp/results_full250/usage.jsonl
echo "== 进程 =="
ps aux | grep -c "[r]un_benchmark.py"
