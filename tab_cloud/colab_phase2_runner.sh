#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

WORK_DIR="${WORK_DIR:-/content/work}"
DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/tab_phase2_a100}"
if [[ -z "${OUT_DIR:-}" ]]; then
  if [[ -d "/content/drive/MyDrive" ]]; then
    OUT_DIR="${DRIVE_DIR}/results"
  else
    OUT_DIR="${WORK_DIR}/results"
  fi
fi

IMG_DIR="${IMG_DIR:-${WORK_DIR}/tmp_imgs}"
SAM_DIR="${SAM_DIR:-${WORK_DIR}/models/sam3}"
DATA_DIR="${DATA_DIR:-${WORK_DIR}/data}"
ANNO_PATH="${ANNO_PATH:-${REPO_DIR}/tab_cloud/anno_250_with_gt.json}"
CACHE_PARSE="${CACHE_PARSE:-${REPO_DIR}/tab_cloud/e2e_results/parsed_cache_250_v52.jsonl}"
PATHS_ENV="${WORK_DIR}/data_paths.env"

export TAB_DIR="${REPO_DIR}/TAB-Agent"
export PYTHONUNBUFFERED=1

mkdir -p "${WORK_DIR}" "${OUT_DIR}" "${IMG_DIR}" "${SAM_DIR}" "${DATA_DIR}"

cmd_setup() {
  echo "[setup] Checking GPU..."
  nvidia-smi

  echo "[setup] Installing pinned Python dependencies (keeping native CUDA torch intact)..."
  PKGS=(
    "transformers==5.4.0"
    "huggingface_hub>=0.25.0"
    "open3d"
    "pydantic"
    "openai"
    "qwen_vl_utils"
  )
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system --quiet "${PKGS[@]}"
  else
    python3 -m pip install -q "${PKGS[@]}"
  fi

  echo "[setup] Verifying imports and py_compile..."
  python3 - <<PY
import py_compile, sys, os
sys.path.insert(0, "${REPO_DIR}/TAB-Agent")
sys.path.insert(0, "${REPO_DIR}")
sys.path.insert(0, "${REPO_DIR}/tab_cloud")

import torch, transformers, cv2, open3d
from transformers import Sam3Processor, Sam3Model
print(
    f"[setup] torch={torch.__version__} cuda={torch.cuda.is_available()} "
    f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} "
    f"transformers={transformers.__version__}"
)
assert transformers.__version__ == "5.4.0", f"Expected transformers 5.4.0, got {transformers.__version__}"

for fp in [
    "${REPO_DIR}/our_method/view_consensus.py",
    "${REPO_DIR}/tab_cloud/gt_b4_harness.py",
    "${REPO_DIR}/tab_cloud/e2e_harness_eval.py",
    "${REPO_DIR}/tab_cloud/offline_eval_audit.py",
    "${REPO_DIR}/tab_cloud/summarize_phase2_oracle.py",
]:
    py_compile.compile(fp, doraise=True)
print("[setup] SETUP_VERIFIED")
PY
}

cmd_download() {
  mkdir -p "${DATA_DIR}/zips" "${DATA_DIR}/frames_extract" "${DATA_DIR}/scene_txt_extract"

  # 1) SAM3 weights
  if [[ -f "${SAM_DIR}/config.json" ]]; then
    echo "[download] SAM3 already exists at ${SAM_DIR}"
  elif [[ -f "${DRIVE_DIR}/cache/sam3/config.json" ]]; then
    echo "[download] Copying cached SAM3 from ${DRIVE_DIR}/cache/sam3..."
    cp -r "${DRIVE_DIR}/cache/sam3/." "${SAM_DIR}/"
  else
    if [[ -z "${HF_TOKEN:-}" ]]; then
      echo "[error] HF_TOKEN is not set and SAM3 weights were not found at ${SAM_DIR}." >&2
      echo "        Set HF_TOKEN (with access to facebook/sam3) before running download." >&2
      exit 1
    fi
    echo "[download] Downloading facebook/sam3 to ${SAM_DIR}..."
    python3 - <<PY
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="facebook/sam3",
    local_dir="${SAM_DIR}",
    token=os.environ["HF_TOKEN"],
)
print("[download] SAM3 downloaded.")
PY
  fi

  # 2) Dataset zips from WHB139426/Scannet
  for zname in scannet-frames.zip scannet-dataset.zip; do
    local_zip="${DATA_DIR}/zips/${zname}"
    drive_zip="${DRIVE_DIR}/cache/zips/${zname}"
    if [[ -f "${local_zip}" ]]; then
      echo "[download] Using existing ${local_zip}"
    elif [[ -f "${drive_zip}" ]]; then
      echo "[download] Copying ${drive_zip} -> ${local_zip}..."
      cp "${drive_zip}" "${local_zip}"
    else
      echo "[download] Downloading ${zname} from WHB139426/Scannet..."
      python3 - <<PY
import os
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="WHB139426/Scannet",
    filename="${zname}",
    repo_type="dataset",
    local_dir="${DATA_DIR}/zips",
    token=os.environ.get("HF_TOKEN") or None,
)
PY
    fi
  done

  # 3) Extract scannet-frames.zip (full frames)
  if [[ -f "${DATA_DIR}/.frames_ok" ]]; then
    echo "[download] Frames already extracted."
  else
    echo "[download] Extracting scannet-frames.zip..."
    python3 - <<PY
import zipfile
with zipfile.ZipFile("${DATA_DIR}/zips/scannet-frames.zip", "r") as zf:
    zf.extractall("${DATA_DIR}/frames_extract")
PY
    touch "${DATA_DIR}/.frames_ok"
  fi

  # 4) Extract ONLY *.txt entries from scannet-dataset.zip (zero GT .ply/.segs/.aggregation on disk)
  if [[ -f "${DATA_DIR}/.txt_ok" ]]; then
    echo "[download] Scene axisAlignment .txt files already extracted."
  else
    echo "[download] Extracting only *.txt from scannet-dataset.zip (strict zero-GT-mesh on disk)..."
    python3 - <<PY
import zipfile
out_dir = "${DATA_DIR}/scene_txt_extract"
cnt = 0
with zipfile.ZipFile("${DATA_DIR}/zips/scannet-dataset.zip", "r") as zf:
    for info in zf.infolist():
        if (not info.is_dir()) and info.filename.endswith(".txt"):
            zf.extract(info, out_dir)
            cnt += 1
print(f"[download] Extracted {cnt} .txt files (0 .ply/.segs/.aggregation extracted).")
PY
    touch "${DATA_DIR}/.txt_ok"
  fi

  # 5) Auto-detect FRAMES_DIR & SCENE_DIR and verify all 115 ScanRefer val250 scenes
  python3 - <<PY
import glob, json, os

anno = json.load(open("${ANNO_PATH}", encoding="utf-8"))
scenes = sorted({a["scene_id"] for a in anno})
probe = "scene0030_00"

frames_dir = ""
for root, dirs, files in os.walk("${DATA_DIR}/frames_extract"):
    if os.path.basename(root) == probe and any(f.endswith(".jpg") for f in files):
        frames_dir = os.path.dirname(root)
        break
assert frames_dir, "Failed to locate frames directory containing scene0030_00/*.jpg"

scene_dir = ""
for root, dirs, files in os.walk("${DATA_DIR}/scene_txt_extract"):
    if os.path.basename(root) == probe and f"{probe}.txt" in files:
        scene_dir = os.path.dirname(root)
        break
assert scene_dir, "Failed to locate scene txt directory containing scene0030_00/scene0030_00.txt"

missing_frames = []
missing_txt = []
for s in scenes:
    fd = os.path.join(frames_dir, s)
    if not (os.path.isdir(fd) and glob.glob(os.path.join(fd, "*.jpg"))):
        missing_frames.append(s)
    tp = os.path.join(scene_dir, s, f"{s}.txt")
    if not os.path.isfile(tp):
        missing_txt.append(s)

assert not missing_frames, f"Missing frames for {len(missing_frames)} scenes: {missing_frames[:5]}"
assert not missing_txt, f"Missing .txt for {len(missing_txt)} scenes: {missing_txt[:5]}"

with open("${PATHS_ENV}", "w", encoding="utf-8", newline="\n") as f:
    f.write(f'FRAMES_DIR="{frames_dir}"\n')
    f.write(f'SCENE_DIR="{scene_dir}"\n')

print(f"[download] Verified {len(scenes)}/{len(scenes)} scenes.")
print(f"[download] FRAMES_DIR={frames_dir}")
print(f"[download] SCENE_DIR={scene_dir}")
PY
}

_require_paths() {
  if [[ ! -f "${PATHS_ENV}" ]]; then
    echo "[error] ${PATHS_ENV} not found. Run 'download' first." >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  source "${PATHS_ENV}"
}

run_sweep() {
  local name="$1"
  shift
  _require_paths
  local out_file="${OUT_DIR}/${name}.jsonl"
  local log_file="${OUT_DIR}/${name}.log"
  echo "=========================================="
  echo "[run] Starting sweep: ${name} -> ${out_file}"
  echo "=========================================="
  python3 "${REPO_DIR}/tab_cloud/e2e_harness_eval.py"     --anno "${ANNO_PATH}"     --scene_dir "${SCENE_DIR}"     --frames_dir "${FRAMES_DIR}"     --sam_path "${SAM_DIR}"     --cached_parse "${CACHE_PARSE}"     --oracle_only     --no_core_complete     --k_frames 24     --max_clusters 14     --base_keep 10     --img_dir "${IMG_DIR}"     --out "${out_file}"     "$@" 2>&1 | tee -a "${log_file}"
}

cmd_smoke() {
  _require_paths
  local smoke_out="${WORK_DIR}/smoke_5.jsonl"
  rm -f "${smoke_out}" "${smoke_out}.manifest.json"
  python3 "${REPO_DIR}/tab_cloud/e2e_harness_eval.py"     --anno "${ANNO_PATH}"     --scene_dir "${SCENE_DIR}"     --frames_dir "${FRAMES_DIR}"     --sam_path "${SAM_DIR}"     --cached_parse "${CACHE_PARSE}"     --only_idx 0,1,23,32,70     --oracle_only     --no_core_complete     --k_frames 24     --max_clusters 14     --base_keep 10     --expand_extra_frames 12     --preserve_single_frame     --img_dir "${IMG_DIR}"     --out "${smoke_out}"
  python3 "${REPO_DIR}/tab_cloud/summarize_phase2_oracle.py" --anno "${ANNO_PATH}" --files "${smoke_out}"
}

cmd_summary() {
  local files=()
  for name in A14 B_M2 C_M2_alias D_M1_strict; do
    if [[ -f "${OUT_DIR}/${name}.jsonl" ]]; then
      files+=("${OUT_DIR}/${name}.jsonl")
    fi
  done
  if [[ ${#files[@]} -eq 0 ]]; then
    echo "[summary] No Phase 2 JSONL files found in ${OUT_DIR}"
    return 0
  fi
  python3 "${REPO_DIR}/tab_cloud/summarize_phase2_oracle.py" --anno "${ANNO_PATH}" --files "${files[@]}"
}

ACTION="${1:-}"
case "${ACTION}" in
  setup)
    cmd_setup
    ;;
  download)
    cmd_download
    ;;
  smoke)
    cmd_smoke
    ;;
  A14)
    run_sweep A14
    ;;
  B_M2)
    run_sweep B_M2 --expand_extra_frames 12 --preserve_single_frame
    ;;
  C_M2_alias)
    run_sweep C_M2_alias --expand_extra_frames 12 --expand_alias --preserve_single_frame
    ;;
  D_M1_strict)
    run_sweep D_M1_strict --expand_extra_frames 12 --preserve_single_frame --vc_linkage complete --vc_strict_depth
    ;;
  run_all)
    run_sweep A14
    run_sweep B_M2 --expand_extra_frames 12 --preserve_single_frame
    run_sweep C_M2_alias --expand_extra_frames 12 --expand_alias --preserve_single_frame
    run_sweep D_M1_strict --expand_extra_frames 12 --preserve_single_frame --vc_linkage complete --vc_strict_depth
    cmd_summary
    ;;
  summary)
    cmd_summary
    ;;
  *)
    echo "Usage: $0 {setup|download|smoke|A14|B_M2|C_M2_alias|D_M1_strict|run_all|summary}" >&2
    exit 2
    ;;
esac
