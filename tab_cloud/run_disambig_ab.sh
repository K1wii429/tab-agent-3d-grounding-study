#!/bin/bash
# 部署消歧增强（方案1+2）并跑 30 条 A/B
#   19 条序数词案例 + 11 条非序数失败案例
set -u
TAB=/root/autodl-tmp/tab-agent
CLOUD=/root/autodl-tmp/tab_cloud
OUT=/root/autodl-tmp/results_disambig
WS=/root/autodl-tmp/ws_disambig
LOG=/root/disambig_ab.log

IDX="9,17,31,70,80,88,93,116,121,122,127,130,149,165,187,224,235,242,247,10,25,34,48,72,99,105,120,132,158,186"

export DASHSCOPE_BASE_URL=${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}
export DASHSCOPE_API_KEY=$(cat /root/relay_key)
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=1024
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache TAB_COARSE_RES=0
export TAB_SAM_BATCH=1 TAB_SAM_WORKERS=1 TAB_SAM_DTYPE=fp16 TAB_SAM_INT8=0
export TAB_USAGE_LOG=$OUT/usage.jsonl
# 消歧增强开关
export TAB_DISAMBIG=1
export TAB_DISAMBIG_VOTES=1

echo "===== 开始 $(date '+%F %T') ====="
echo "--- 语法检查 ---"
/root/autodl-tmp/tabenv/bin/python -m py_compile "$TAB/agent/tools/disambiguation.py" && echo "disambiguation.py OK"
/root/autodl-tmp/tabenv/bin/python -m py_compile "$TAB/agent/tools/grounding.py" && echo "grounding.py OK"
/root/autodl-tmp/tabenv/bin/python -m py_compile "$CLOUD/run_benchmark.py" && echo "run_benchmark.py OK"

echo "--- 单测（纯函数，不需要 SAM3） ---"
/root/autodl-tmp/tabenv/bin/python /root/test_disambiguation_cloud.py || echo "⚠️ 单测失败，但继续（可 Ctrl-C 中断）"

mkdir -p "$OUT" "$WS"
cd "$TAB" || exit 1

echo "--- 开始跑 30 条 ---"
/root/autodl-tmp/tabenv/bin/python -u "$CLOUD/run_benchmark.py" \
  --client_id "api:qwen3.5-35b-a3b" --device cuda:0 \
  --cache_dir "$WS" --out_dir "$OUT" \
  --anno "$CLOUD/data/scanref/scanrefer_val_250_refined.json" \
  --start 0 --limit 0 --only_idx "$IDX"
echo "主流程退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python /root/compare_disambig.py
echo "===== 结束 $(date '+%F %T') ====="
echo "DISAMBIG_AB_DONE"
