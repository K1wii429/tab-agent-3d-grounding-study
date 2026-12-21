#!/usr/bin/env bash
set -euo pipefail

PY="${TAB_PY:-/root/autodl-tmp/tabenv/bin/python}"
CLOUD_DIR="${CLOUD_DIR:-/root/autodl-tmp/tab_cloud}"
export TAB_DIR="${TAB_DIR:-/root/autodl-tmp/tab-agent}"
export PYTHONUNBUFFERED=1
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
ONLY_IDX="${ONLY_IDX:-}"
case "$AUTO_SHUTDOWN" in
  1) trap 'rc=$?; echo "EXIT(rc=$rc) - 900s to auto-shutdown"; sleep 900; shutdown -h now' EXIT ;;
  0) ;;
  *) echo "AUTO_SHUTDOWN must be 0 or 1" >&2; exit 2 ;;
esac

MODE="${MODE:-bf16_80g}"
SPLIT="${SPLIT:-dev250}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000/v1}"
VLLM_URL="${VLLM_URL%/}"
case "$MODE" in
  bf16_80g|bf16_tp2) MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-VL-32B-Instruct}" ;;
  awq_48g)
    MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-VL-32B-Instruct-AWQ}"
    echo "*** WARNING: AWQ QUANTIZED MODEL. Disclose quantization separately from BF16 results. ***" >&2
    ;;
  *) echo "Unknown MODE=$MODE" >&2; exit 2 ;;
esac
case "$SPLIT" in
  dev250) ANNO="${DEV_ANNO:-/root/anno_250_with_gt.json}" ;;
  nr3d250) ANNO="${NR3D_GT:-$CLOUD_DIR/data_nr3d/nr3d_250_with_gt.json}" ;;
  *) echo "Unknown SPLIT=$SPLIT" >&2; exit 2 ;;
esac
SAVE_DIR="${OUT_DIR:-/root/autodl-tmp/e2e_results/r2_qwen3vl32b}/${MODE}_${SPLIT}"

export DASHSCOPE_BASE_URL="$VLLM_URL"
export DASHSCOPE_API_KEY="EMPTY"
export TAB_FORCE_MULTI_IMAGE=1
export TAB_THINKING=0
export TAB_IMG_MAX_SIDE=1024
export TAB_API_MAX_TOKENS=4096
export TAB_GEN_TEMPERATURE=0
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="$NO_PROXY"

echo "=== R2 local vLLM | mode=$MODE split=$SPLIT endpoint=$VLLM_URL ==="
echo "bf16_80g requires >=75 GiB. bf16_tp2 requires two 48 GB cards. Reserve free VRAM for fp16 SAM3 on cuda:0."
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv || exit 2
"$PY" - "$MODE" "$VLLM_URL" "$MODEL_NAME" <<'PY' || exit 2
import json
import sys
import urllib.parse
import urllib.request

import torch

mode, url, model_name = sys.argv[1:]
base = urllib.parse.urlsplit(url)
if (base.scheme not in ('http', 'https') or base.hostname not in ('localhost', '127.0.0.1', '::1')
        or base.username is not None or base.query or base.fragment or base.path != '/v1'):
    sys.exit('Refusing non-local or invalid vLLM base URL')
count = torch.cuda.device_count()
print(f'CUDA-visible GPU count={count}')
required = 2 if mode == 'bf16_tp2' else 1
if count < required:
    sys.exit(f'{mode} requires {required} visible GPU(s)')
minimum = 75 * 1024**3 if mode == 'bf16_80g' else 48 * 10**9
for device in range(required):
    capacity = torch.cuda.get_device_properties(device).total_memory
    if capacity < minimum:
        sys.exit(f'cuda:{device} has insufficient VRAM for {mode} ({capacity} bytes)')

class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        sys.exit('Refusing vLLM endpoint redirect')

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly)
request = urllib.request.Request(url + '/models', headers={'Authorization': 'Bearer EMPTY'})
with opener.open(request, timeout=10) as response:
    ids = [entry['id'] for entry in json.load(response)['data']]
if model_name not in ids:
    sys.exit(f'Exact model ID {model_name!r} missing from /models: {ids!r}')
print(f'Local vLLM model verified: {model_name}')
PY

if [[ -n "$ONLY_IDX" ]]; then
  SAVE_DIR="$SAVE_DIR/smoke"
fi
mkdir -p "$SAVE_DIR/imgs"
echo "model=api:$MODEL_NAME idx=${ONLY_IDX:-all} thinking=$TAB_THINKING max_side=$TAB_IMG_MAX_SIDE max_tokens=$TAB_API_MAX_TOKENS temperature=$TAB_GEN_TEMPERATURE multi_image=$TAB_FORCE_MULTI_IMAGE profile_stages=1 out=$SAVE_DIR auto_shutdown=$AUTO_SHUTDOWN"

"$PY" -u "$CLOUD_DIR/e2e_harness_eval.py" \
  --anno "$ANNO" \
  --scene_dir "/root/autodl-tmp/scannet-dataset" \
  --frames_dir "/root/autodl-tmp/scannet-frames" \
  --sam_path "/root/autodl-tmp/models/sam3" \
  --model "api:${MODEL_NAME}" \
  --only_idx "$ONLY_IDX" \
  --out "$SAVE_DIR/results.jsonl" \
  --img_dir "$SAVE_DIR/imgs" \
  --profile_stages \
  --k_frames 24 \
  --expand_extra_frames 12 \
  --m2_trigger_max_base 5 \
  --m2_max_add 3 \
  --m2_min_score 0.50 \
  --direct_finalist_max_n 4 \
  --shortlist_max_k 3 \
  --shortlist_pad_min 2 \
  --no_tiebreak \
  --dual_view_verify \
  --dual_view_min_clusters 5 \
  --thresh 0.45 \
  --tau_vc 0.55 \
  --base_keep 10 \
  --max_clusters 14 \
  --coarse_frames 0 \
  --fallback_coarse_frames 64 \
  --bbox_q_low 0.0 \
  --bbox_q_high 100.0 \
  --bbox_tail_jump 0.0 \
  --erode_mask_px 0 \
  --landmark_weight 0.75 \
  --anchor_frames 16 \
  --core_max_orig_frames 2 \
  --core_min_vol_ratio 0.90 \
  --core_max_vol_ratio 2.5 \
  --core_max_xy_ratio 2.2 \
  --no_floor_ground

echo "R2_QWEN3VL32B_DONE"
