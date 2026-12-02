#!/bin/bash
echo "== a3b q001 全过程（截取 Abort 附近） =="
grep -an 'query 2/' /root/run_a3b.log
sed -n '/query 2\//,$p' /root/run_a3b.log | grep -aE 'Thought|Action|Abort|Finish|Observation' | head -20
echo ""
echo "== a3b usage 总量 =="
tail -1 /root/autodl-tmp/results_a3b/usage.jsonl
echo "== vlplus usage 总量 =="
tail -1 /root/autodl-tmp/results_vlplus/usage.jsonl
