#!/bin/bash
# 数据盘拷贝前清理：停掉 modelscope 下载，删掉本地下的 SAM3 半成品
pkill -f "[m]odelscope" 2>/dev/null || true
sleep 1
rm -rf /root/autodl-tmp/models
rm -f /root/autodl-tmp/sam3_dl.log /root/autodl-tmp/ms_install.log
echo "== 清理后 =="
ls -la /root/autodl-tmp/
df -h /root/autodl-tmp | tail -1
