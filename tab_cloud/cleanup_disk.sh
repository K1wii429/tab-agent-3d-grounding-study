#!/bin/bash
# 只删临时工作区和安装用轮子，绝不碰 scannet-frames / scannet-dataset / models / tab-agent / tabenv / results*
echo "清理前:"; df -h /root/autodl-tmp | tail -1
for d in /root/autodl-tmp/ws_a3b_q1 /root/autodl-tmp/ws_vlplus /root/autodl-tmp/ws_a3b \
         /root/autodl-tmp/eval_workspace_flash /root/autodl-tmp/eval_workspace \
         /root/autodl-tmp/eval_workspace_flash/q000 /root/autodl-tmp/tmp; do
  [ -e "$d" ] && { echo "  删除 $d ($(du -sh "$d" 2>/dev/null | cut -f1))"; rm -rf "$d"; }
done
# 轮子：torch 已装好，不再需要
for d in /root/wheels2 /root/wheels; do
  [ -e "$d" ] && { echo "  删除 $d ($(du -sh "$d" 2>/dev/null | cut -f1))"; rm -rf "$d"; }
done
echo "清理后:"; df -h /root/autodl-tmp | tail -1
echo "保留检查:"; ls -d /root/autodl-tmp/{scannet-frames,scannet-dataset,models,tab-agent,tabenv,tab_cloud,ws_full250,mask_cache} 2>/dev/null
