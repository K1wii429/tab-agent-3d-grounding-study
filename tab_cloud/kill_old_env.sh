#!/bin/bash
# 只保留 tabenv 的安装，杀掉 vllm-env 那条线
pkill -f "[i]nstall_torch_aria" 2>/dev/null || true
pkill -f "vllm-env/bin/pip" 2>/dev/null || true
pkill -f "[i]nstall_env.sh" 2>/dev/null || true
sleep 2
echo "== 剩余 pip =="
pgrep -af '[p]ip install' | head -3
echo "== tabenv 大小 =="
du -sm /root/autodl-tmp/tabenv 2>/dev/null
echo "== env3 日志 =="
cat /root/env3.log | tail -8
