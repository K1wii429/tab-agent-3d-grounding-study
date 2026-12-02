#!/bin/bash
# 实验 B2：整帧标注 + 完美 GT 实例
set -u
D=/root/rb
mkdir -p "$D/full"
LOG=$D/rc.log
exec > >(tee -a "$LOG") 2>&1
echo "================ B2 FULLFRAME PICK START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export RC_OUT=$D/results_full.jsonl
export RC_IMGDIR=$D/full
export RC_MODEL="${2:-api:qwen3.5-35b-a3b}"
export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export TAB_THINKING=0 TAB_IMG_MAX_SIDE=800 TAB_API_MAX_TOKENS=256 TAB_GEN_TEMPERATURE=0

IDX="${1:-9,17,25,31,55,63,72,80,88,93,105,107,120,121,122,125,130,153,154,158,165,177,186,187,211,213,217,220,224,232,234,237,240,242}"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/gt_fullframe_pick.py "$IDX" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总 ---"
/root/autodl-tmp/tabenv/bin/python - "$RC_OUT" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
valid = [r for r in rows if 'ok' in r]
if not valid:
    print('无有效数据'); raise SystemExit
n = len(valid); ok = sum(1 for r in valid if r['ok'])
import math
lo = 0.0 if ok == 0 else ok / n
print(f'可判定 {n} 条；整帧标注下 VLM 选对 {ok} 条 = **{100*ok/n:.1f}%**  (随机基线约 {100/n:.1f}%)')
print('判据：>60% -> 瓶颈在候选质量（值得做 3D 实例分割）；<30% -> 瓶颈在 VLM 语义区分\n')
for r in valid:
    print(f"  idx={r['idx']:>3} 候选={r['n_cand']} 选={r['pick']} GT={r['gt_pos']} {'✅' if r['ok'] else '❌'} {r.get('why','')[:44]}")
print(f'\n跳过（GT 未渲染进图）{len(rows)-n} 条')
PYEOF

tar czf "$D/rc.tgz" -C /root rb/results_full.jsonl rb/rc.log 2>/dev/null
echo "RC_DONE $(date '+%F %T')"
