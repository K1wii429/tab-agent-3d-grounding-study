#!/bin/bash
P=$(pgrep -f '[p]ip install' | head -1)
echo "== pip 进程环境里的代理 =="
tr '\0' '\n' < /proc/$P/environ 2>/dev/null | grep -iE 'proxy|index' || echo "(无代理变量)"
echo "== 全局 profile 里的代理 =="
grep -rniE 'proxy' /etc/profile /etc/profile.d/*.sh /root/.bashrc /root/.profile 2>/dev/null | head -5
echo "== network_turbo 内容 =="
cat /etc/network_turbo
echo "== 直接测 aliyun 20MB 单连 =="
curl -o /dev/null -s -w 'time=%{time_total}s speed=%{speed_download}B/s\n' --max-time 60 \
  -r 0-20000000 https://mirrors.aliyun.com/pypi/packages/70/1c/58da560016f81c339ae14ab16c98153d51c941544ae568da3cb5b1ceb572/torch-2.8.0-cp310-cp310-manylinux_2_28_x86_64.whl
