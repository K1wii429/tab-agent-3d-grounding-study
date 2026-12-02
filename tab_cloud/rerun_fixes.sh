#!/bin/bash
# 修正后重跑失败的条目：
#   1) 备份现有结果（含失败条目的 res 文件）
#   2) 删掉失败条目的 res_qNNN.json -> 主流程会自动只补跑这些
#   3) 跑完后用所有 res_q*.json 重建 results.jsonl（按 idx 排序，幂等）
set -u
OUT=/root/autodl-tmp/results_full250
WS=/root/autodl-tmp/ws_full250
BK=/root/autodl-tmp/results_full250_pre_fix
LOG=/root/rerun_fixes.log

export DASHSCOPE_BASE_URL=https://tokendance.space/gateway/v1
export DASHSCOPE_API_KEY=$(cat /root/relay_key)
export TAB_FORCE_MULTI_IMAGE=1 TAB_THINKING=0 TAB_IMG_MAX_SIDE=640 TAB_API_MAX_TOKENS=1024
export TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache TAB_COARSE_RES=0
export TAB_SAM_BATCH=1 TAB_SAM_WORKERS=1 TAB_SAM_DTYPE=fp16 TAB_SAM_INT8=0
export TAB_USAGE_LOG=$OUT/usage.jsonl

echo "===== 开始 $(date '+%F %T') ====="

echo "--- 1) 备份 ---"
mkdir -p "$BK"
cp -a "$OUT"/results.jsonl "$BK"/results.jsonl.pre 2>/dev/null
cp -a "$OUT"/usage.jsonl "$BK"/usage.jsonl.pre 2>/dev/null
echo "备份到 $BK"

echo "--- 2) 清理失败条目 ---"
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json, os, glob
out = '/root/autodl-tmp/results_full250'
bk = '/root/autodl-tmp/results_full250_pre_fix'
bad = []
for p in sorted(glob.glob(os.path.join(out, 'res_q*.json'))):
    d = json.load(open(p))
    if d.get('status') != 'ok':
        bad.append((d['idx'], p, d.get('object_name', '?')))
for idx, p, name in bad:
    dst = os.path.join(bk, os.path.basename(p))
    if not os.path.exists(dst):
        os.rename(p, dst)          # 移走而不是删除，便于对比
    else:
        os.remove(p)
    print('  待重跑 idx=%d (%s)' % (idx, name))
print('共 %d 条' % len(bad))
PY

echo "--- 3) 重跑（自动跳过已完成） ---"
cd /root/autodl-tmp/tab-agent || exit 1
/root/autodl-tmp/tabenv/bin/python -u /root/autodl-tmp/tab_cloud/run_benchmark.py \
  --client_id "api:qwen3.5-35b-a3b" --device cuda:0 \
  --cache_dir "$WS" --out_dir "$OUT" \
  --anno /root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json \
  --start 0 --limit 0
echo "主流程退出码 $?"

echo "--- 4) 重建 results.jsonl ---"
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json, os, glob
out = '/root/autodl-tmp/results_full250'
rows = []
for p in glob.glob(os.path.join(out, 'res_q*.json')):
    rows.append(json.load(open(p)))
rows.sort(key=lambda r: r['idx'])
with open(os.path.join(out, 'results.jsonl'), 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
ok = sum(1 for r in rows if r.get('status') == 'ok')
print('重建完成：%d 条，成功 %d，失败 %d' % (len(rows), ok, len(rows) - ok))
PY

echo "===== 结束 $(date '+%F %T') ====="
echo "RERUN_DONE"
