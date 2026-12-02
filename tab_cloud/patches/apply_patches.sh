#!/bin/bash
# 把 Windows 笔记本上验证过的三个补丁应用到云端克隆的 TAB-Agent 仓库
# 用法: bash apply_patches.sh /root/autodl-tmp/tab-agent
set -e
REPO="${1:-/root/autodl-tmp/tab-agent}"
KIT="$(cd "$(dirname "$0")/.." && pwd)"

cp "$KIT/patches/agent_client.py"           "$REPO/agent/client.py"
cp "$KIT/patches/agent_tools_grounding.py"  "$REPO/agent/tools/grounding.py"
cp "$KIT/patches/agent_tools_sub_tools.py" "$REPO/agent/tools/sub_tools.py"

echo "已应用补丁:"
echo "  agent/client.py           <- 双模式适配器 (本地vLLM/云端API 通用)"
echo "  agent/tools/grounding.py  <- 粗筛持久缓存 + 分辨率可调 + 线程数可调"
echo "  agent/tools/sub_tools.py  <- 跨平台标注字体 (Linux/Windows 通用)"
