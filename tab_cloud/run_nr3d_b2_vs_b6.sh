#!/usr/bin/env bash
set -euo pipefail

PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
NR3D_GT="${NR3D_GT:-/root/nr3d_250_with_gt.json}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/nr3d_b_results}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export DASHSCOPE_API_KEY="$(cat /root/relay_key | tr -d '\r\n ')"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
export RC_MODEL="${RC_MODEL:-api:qwen3.5-35b-a3b}"
export TAB_IMG_MAX_SIDE=800
export TAB_GEN_TEMPERATURE=0

mkdir -p "$OUT_DIR"

IDX_LIST=$($PY - "$NR3D_GT" <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1], encoding='utf-8'))
dep = [int(r['idx']) for r in rows if r.get('dep_or_indep') == 'dep']
hard_indep = sorted(int(r['idx']) for r in rows if r.get('easy_or_hard') == 'hard' and r.get('dep_or_indep') == 'indep')
picked = sorted(dep + hard_indep[:23])
print(','.join(map(str, picked)))
PYEOF
)

echo "================ NR3D 100 B2-v2 vs B6a START $(date '+%F %T') ================"
echo "[nr3d_ab] 选中样本数=100: $IDX_LIST"

echo "--- Stage A: B2-v2 (fp_only, Thinking OFF) ---"
B4_MODE=fp_only TAB_THINKING=0 TAB_API_MAX_TOKENS=1024 \
  B4_OUT="$OUT_DIR/nr3d_b2_fp.jsonl" \
  B4_IMGDIR="$OUT_DIR/imgs_b2" \
  $PY -u "$CLOUD_DIR/gt_b4_harness.py" "$IDX_LIST" "$NR3D_GT"

echo "--- Stage B: B6a (Heading-Up BEV + Bidir 3D Table, Thinking ON) ---"
B4_MODE=full TAB_THINKING=1 TAB_API_MAX_TOKENS=4096 \
  B4_OUT="$OUT_DIR/nr3d_b6a_full.jsonl" \
  B4_IMGDIR="$OUT_DIR/imgs_b6a" \
  $PY -u "$CLOUD_DIR/gt_b4_harness.py" "$IDX_LIST" "$NR3D_GT"

echo "================ NR3D 100 B2-v2 vs B6a DONE $(date '+%F %T') ================"

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "[nr3d_ab] 90 秒后自动关机停计费..."
  sleep 90
  shutdown -h now
fi
