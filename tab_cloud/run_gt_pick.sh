#!/bin/bash
# 实验 B：完美实例候选下，VLM 选择准确率
set -u
D=/root/rb
mkdir -p "$D/grids"
LOG=$D/rb.log
exec > >(tee -a "$LOG") 2>&1
echo "================ GT-INSTANCE PICK START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export RB_OUT=$D/results.jsonl
export RB_IMGDIR=$D/grids
export RB_MODEL="${2:-api:qwen3.5-35b-a3b}"
export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=0 TAB_IMG_MAX_SIDE=800 TAB_API_MAX_TOKENS=256 TAB_GEN_TEMPERATURE=0

IDX="${1:-9,17,25,31,55,63,72,80,88,93,105,107,120,121,122,125,130,153,154,158,165,177,186,187,211,213,217,220,224,232,234,237,240,242}"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/gt_instance_pick.py "$IDX" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$RB_OUT" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
valid = [r for r in rows if 'ok' in r]
if not valid:
    print('无有效数据'); raise SystemExit
n = len(valid); ok = sum(1 for r in valid if r['ok'])
print(f'可判定 {n} 条；VLM 选对 {ok} 条 = **{100*ok/n:.1f}%**')
print(f'（若 <50%，说明完美候选下也选不对 -> 瓶颈在 VLM）')
print(f'（若 >70%，说明瓶颈在候选质量 -> 改进实例分割即可）\n')
for r in valid:
    print(f"  idx={r['idx']:>3} 候选={r['n_cand']} 选={r['pick']} GT在={r['gt_pos']} {'✅' if r['ok'] else '❌'} {r.get('why','')[:40]}")
skipped = len(rows) - n
print(f'\n跳过（无歧义/不可见）{skipped} 条')
PYEOF

tar czf "$D/rb.tgz" -C /root rb/results.jsonl rb/rb.log 2>/dev/null
echo "RB_DONE $(date '+%F %T')"
