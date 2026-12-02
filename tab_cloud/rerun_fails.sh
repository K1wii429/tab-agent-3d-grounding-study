#!/bin/bash
# 失败条目重跑（全量跑完后执行）：
#   1) 打补丁（类别名转义 + 解析器优先取 Finish[...]）
#   2) 删掉失败条目的 res_qNNN.json（其余保留，重跑会自动跳过已完成）
#   3) 用同一套 API 配置重跑 -> 只补失败的那几条
set -u
OUT=/root/autodl-tmp/results_full250
WS=/root/autodl-tmp/ws_full250

echo "=== 打补丁 ==="
/root/autodl-tmp/tabenv/bin/python /root/autodl-tmp/tab_cloud/patch_fixes.py

echo "=== 备份旧结果 ==="
BK=/root/autodl-tmp/results_full250_pre_fix
mkdir -p "$BK"
cp -a "$OUT"/results.jsonl "$BK"/ 2>/dev/null
cp -a "$OUT"/usage.jsonl "$BK"/ 2>/dev/null
echo "已备份到 $BK"

echo "=== 列出失败条目并清除其结果，准备重跑 ==="
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json, os, glob
out = '/root/autodl-tmp/results_full250'
bad = []
for p in sorted(glob.glob(os.path.join(out, 'res_q*.json'))):
    d = json.load(open(p))
    if d.get('status') != 'ok':
        bad.append((d['idx'], p, d['object_name']))
for idx, p, name in bad:
    print('  重跑 idx=%d (%s)' % (idx, name))
    os.remove(p)
# 同时把 results.jsonl 里这些行去掉，稍后由重跑追加
rows = [json.loads(l) for l in open(os.path.join(out, 'results.jsonl')) if l.strip()]
bad_idx = {b[0] for b in bad}
rows = [r for r in rows if r['idx'] not in bad_idx]
with open(os.path.join(out, 'results.jsonl'), 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('待重跑 %d 条，保留 %d 条' % (len(bad), len(rows)))
PY

echo "=== 开始重跑 ==="
export DASHSCOPE_BASE_URL=https://tokendance.space/gateway/v1
export DASHSCOPE_API_KEY=$(cat /root/relay_key)
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=1024
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache TAB_COARSE_RES=0
export TAB_SAM_BATCH=1 TAB_SAM_WORKERS=1 TAB_SAM_DTYPE=fp16 TAB_SAM_INT8=0
export TAB_USAGE_LOG=$OUT/usage.jsonl

cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/autodl-tmp/tab_cloud/run_benchmark.py \
  --client_id "api:qwen3.5-35b-a3b" --device cuda:0 \
  --cache_dir "$WS" --out_dir "$OUT" \
  --anno /root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json \
  --start 0 --limit 0
echo "=== 重跑结束 $(date '+%F %T') ==="
