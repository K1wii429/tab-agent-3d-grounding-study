#!/bin/bash
# 实验 C：候选质量敏感度（L0 完美 -> L3 粗糙）
set -u
D=/root/rb
mkdir -p "$D/degrade"
LOG=$D/rd.log
exec > >(tee -a "$LOG") 2>&1
echo "================ DEGRADE SENSITIVITY START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export RD_OUT=$D/results_degrade.jsonl
export RD_IMGDIR=$D/degrade
export RD_MODEL="${2:-api:qwen3.5-35b-a3b}"
export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=0 TAB_IMG_MAX_SIDE=800 TAB_API_MAX_TOKENS=256 TAB_GEN_TEMPERATURE=0

IDX="${1:-55,63,17,9,31,88,105,120}"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/degrade_sensitivity.py "$IDX" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$RD_OUT" <<'PYEOF'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
by = collections.defaultdict(list)
for r in rows:
    by[r['level']].append(r)
print('| 档位 | 模拟质量 | 可判定 | 选对 | 准确率 |')
print('|---|---|---|---|---|')
names = {0:'L0 完美', 1:'L1 良好(丢20%/混10%)', 2:'L2 中等(丢40%/混20%)', 3:'L3 粗糙(丢60%/混30%)'}
for lv in sorted(by):
    rs = by[lv]
    ok = sum(1 for r in rs if r['ok'])
    print(f"| {names[lv]} | — | {len(rs)} | {ok} | **{100*ok/len(rs):.1f}%** |")
PYEOF

tar czf "$D/rd.tgz" -C /root rb/results_degrade.jsonl rb/rd.log 2>/dev/null
echo "RD_DONE $(date '+%F %T')"
