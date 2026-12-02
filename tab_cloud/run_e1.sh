#!/bin/bash
# E1：用 pipeline 自己的 query_parse 类别名重做候选诊断（对比数据集标签）
set -u
D=/root/e1
mkdir -p "$D/tmp"
LOG=$D/e1.log
exec > >(tee -a "$LOG") 2>&1
echo "================ E1 START $(date '+%F %T') ================"

export TAB_DIR=/root/autodl-tmp/tab-agent
export SCENE_DIR=/root/autodl-tmp/scannet-dataset
export FRAMES_DIR=/root/autodl-tmp/scannet-frames
export SAM_PATH=/root/autodl-tmp/models/sam3
export E1_OUT=$D/results.jsonl
export E1_PARSED=$D/parsed.jsonl
export E1_K="${1:-24}"
export E1_MODEL="${2:-api:qwen3.5-35b-a3b}"

if [ -f /root/relay_key ]; then
  export DASHSCOPE_API_KEY=$(cat /root/relay_key | tr -d '\r\n ')
  export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
fi
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=1024
export TAB_GEN_TEMPERATURE=0
export TAB_USAGE_LOG=$D/usage.jsonl

ZEROS="9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,232,234,237,240,242"

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/e1_parse_scan.py "$ZEROS" /root/anno_250_with_gt.json
echo "退出码 $?"

echo "--- 汇总：解析类别 vs 数据集标签 ---"
/root/autodl-tmp/tabenv/bin/python - "$E1_OUT" <<'PYEOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip() and 'par_best_iou' in json.loads(l)]
if not rows:
    print('无数据'); raise SystemExit
print(f'有效 {len(rows)} 条\n')
print('| 口径 | 平均最佳IoU | ≥0.5 的条数 | 最佳候选进 SAM 前10 | 平均候选数 |')
print('|---|---|---|---|---|')
for pre, lab in (('par','query_parse 类别（pipeline 行为）'), ('dat','数据集标签（旧实验）')):
    v = [r[f'{pre}_best_iou'] for r in rows]
    rk = [r[f'{pre}_rank'] for r in rows]
    nn = [r[f'{pre}_n'] for r in rows]
    print(f'| {lab} | {statistics.mean(v):.3f} | {sum(1 for x in v if x>=.5)} | '
          f'{sum(1 for x in rk if 0<=x<10)}/{len(rk)} | {statistics.mean(nn):.0f} |')
diff = [r['par_best_iou']-r['dat_best_iou'] for r in rows]
better = sum(1 for d in diff if d>0.05); worse = sum(1 for d in diff if d<-0.05)
print(f'\n逐条比较：解析类别更好 {better} 条，更差 {worse} 条，相当 {len(diff)-better-worse} 条')
print(f'平均差 {statistics.mean(diff):+.3f}')
print('\n判据（评审 E1 预设）：若"进前10"比例差异 <10pt -> 提示词不是主因；显著更高 -> 此前“VLM 选不出”的结论作废')
PYEOF

tar czf "$D/e1_results.tgz" -C /root e1/results.jsonl e1/parsed.jsonl e1/usage.jsonl e1/e1.log 2>/dev/null
ls -lh "$D/e1_results.tgz"
echo "E1_DONE $(date '+%F %T')"
