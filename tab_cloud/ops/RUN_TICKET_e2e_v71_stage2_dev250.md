# RUN_TICKET: E2E-v7.1 Stage 2 Full Dev-250 Evaluation

- **Ticket ID**: `e2e_v71_stage2_dev250`
- **Date**: 2026-12-27
- **Coordinator**: Antigravity -> **Executor**: DSH (AutoDL Cloud Ops Specialist)
- **Prerequisite**: Stage 1 `E2E-v7` Oracle-Only gate proved `+10` kept oracle lift over `E2E-v6.3` (`132 -> 142`, `raw_ora@0.5 = 145`). `E2E-v7.1` adds 3 surgical refinements: `max_clusters=16` + 2 pure-landmark safeguard slots in `v7_frontend.py`, tightened `--soft_tier_min_score 0.42`, and `--core_max_orig_frames 4` for `0.47..0.498` near-misses. Method modules have been cleanly extracted out of `TAB-Agent/agent/tools/` into standalone `our_method/` package. Local `68/68` unit tests PASS (`37.252s`), pure LF (`cr=0`) verified.
- **Strict Ops Boundary (`OPS_GUIDE.md` / `WORKFLOW_3AGENT.md`)**:
  - DSH MUST NOT edit any algorithm, evaluation, test, or shell script file, and MUST NOT execute `git commit` or `git push`.
  - NEVER print, echo, or write SSH passwords or `/root/relay_key` into any log or report.
  - On any failure or abort, preserve raw logs, shut down the GPU, and fill `tab_cloud/ops/RUN_REPORT_e2e_v71_stage2_dev250.md`.

---

## 1. Exact Upload Manifest & Local MD5 Checksums (9 Files)

Upload all 9 files below via `tab_cloud/ssh_run.py` (create `/root/autodl-tmp/our_method` if absent) and verify `9/9` exact remote `md5sum` match:

| # | Local Path (under `TAB-3D-Grounding-Project/`) | Remote Path | Bytes | Local MD5 |
|---|---|---|---:|---|
| 1 | `our_method/__init__.py` | `/root/autodl-tmp/our_method/__init__.py` | 815 | `2e322111de4f59a0a300777358529b54` |
| 2 | `our_method/v7_frontend.py` | `/root/autodl-tmp/our_method/v7_frontend.py` | 23871 | `85efefaaaf8ce4eb3cd561c3cb3b3685` |
| 3 | `our_method/view_consensus.py` | `/root/autodl-tmp/our_method/view_consensus.py` | 64442 | `05a752688c6738c73ea762077e2fb502` |
| 4 | `our_method/sparf_frustum.py` | `/root/autodl-tmp/our_method/sparf_frustum.py` | 29375 | `930cbb4a4fc4dda167efbd1cde655ee8` |
| 5 | `our_method/sparf_factor_graph.py` | `/root/autodl-tmp/our_method/sparf_factor_graph.py` | 42499 | `027048cba02b9edccad87f8bc533aed0` |
| 6 | `tab_cloud/e2e_harness_eval.py` | `/root/autodl-tmp/tab_cloud/e2e_harness_eval.py` | 175966 | `10d52baf40df0c2751bc8dc1c8efe485` |
| 7 | `tab_cloud/run_e2e_v7_dev250.sh` | `/root/autodl-tmp/tab_cloud/run_e2e_v7_dev250.sh` | 3312 | `5ab0fa311aa344fbb2f5c9c374bcab4d` |
| 8 | `tab_cloud/tests/test_e2e_v7_unified.py` | `/root/autodl-tmp/tab_cloud/tests/test_e2e_v7_unified.py` | 25616 | `e9ea5469cb00a23bad5a56d4e8146698` |
| 9 | `tab_cloud/holdout_data/cached_parse_dev250_v2.jsonl` | `/root/autodl-tmp/tab_cloud/cached_parse_dev250_v2.jsonl` | 60134 | `82a645377d6f3f1c5f613ab39d8cd6b2` |

---

## 2. Pre-Flight Environment, LF Check & Remote Unit Test Gate

1. Check GPU & disk (`nvidia-smi` >= 12 GB VRAM; `df -h /root/autodl-tmp` >= 8 GB free; verify `/root/anno_250_with_gt.json`, `/root/autodl-tmp/scannet-dataset`, `/root/autodl-tmp/scannet-frames`, `/root/autodl-tmp/models/sam3`, `/root/relay_key` exist).
2. Confirm pure LF on `run_e2e_v7_dev250.sh` (`awk '/\r/{exit 1}'`) and `chmod +x /root/autodl-tmp/tab_cloud/run_e2e_v7_dev250.sh`.
3. Verify `9/9` remote MD5 checksums match Section 1 verbatim.
4. Run remote CPU unit test gate (~3s):
   ```bash
   TAB_DIR=/root/autodl-tmp/tab-agent OUR_METHOD_DIR=/root/autodl-tmp/our_method \
     PYTHONPATH=/root/autodl-tmp:/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud \
     /root/autodl-tmp/tabenv/bin/python -m unittest /root/autodl-tmp/tab_cloud/tests/test_e2e_v7_unified.py -v
   ```
   **GATE**: Must print `Ran 10 tests ... OK`. If ANY test fails, STOP and shut down.

---

## 3. Quick 10-Query Pre-Flight API Smoke (~5 min, `AUTO_SHUTDOWN=0`)

Before committing ~2.5–3 hours on full 250 queries, run a fast 10-query end-to-end sanity smoke covering V7-1/V7-2/V7-3/controls/idx=93 into a separate smoke file:
```bash
mkdir -p /root/autodl-tmp/e2e_results
AUTO_SHUTDOWN=0 \
ONLY_IDX="3,4,32,37,72,93,99,126,195,248" \
CACHED_PARSE=/root/autodl-tmp/tab_cloud/cached_parse_dev250_v2.jsonl \
OUT_FILE=/root/autodl-tmp/e2e_results/smoke10_e2e_v71.jsonl \
IMG_DIR=/root/autodl-tmp/e2e_results/imgs_smoke10_v71 \
bash /root/autodl-tmp/tab_cloud/run_e2e_v7_dev250.sh \
  > /root/autodl-tmp/e2e_results/run_smoke10_e2e_v71.log 2>&1
```

**Smoke Gate (Must Pass Before Full 250 Run)**:
- Exit code `0`, `E2E_V71_DONE` in log, `wc -l smoke10_e2e_v71.jsonl == 10`, `0` `runtime_error` / `status != ok` rows, and `smoke10_e2e_v71.jsonl.usage.jsonl` is non-empty!
- If smoke fails (e.g., API 401/403/500 or Traceback), STOP immediately, pull `run_smoke10_e2e_v71.log`, shut down GPU, and report!

---

## 4. Full Dev-250 E2E-v7.1 Evaluation (~2.5–3.5 hours, `AUTO_SHUTDOWN=1`)

Launch detached (`AUTO_SHUTDOWN=1` gives 15-min grace period after completion):
```bash
nohup env \
  AUTO_SHUTDOWN=1 \
  CACHED_PARSE=/root/autodl-tmp/tab_cloud/cached_parse_dev250_v2.jsonl \
  OUT_FILE=/root/autodl-tmp/e2e_results/results_e2e_full250_v71.jsonl \
  IMG_DIR=/root/autodl-tmp/e2e_results/imgs_v71 \
  bash /root/autodl-tmp/tab_cloud/run_e2e_v7_dev250.sh \
  > /root/autodl-tmp/e2e_results/run_e2e_v71_dev250.log 2>&1 &
```

- Monitor every 15 minutes (`wc -l /root/autodl-tmp/e2e_results/results_e2e_full250_v71.jsonl`, `tail -n 10 /root/autodl-tmp/e2e_results/run_e2e_v71_dev250.log`, `nvidia-smi`).
- Wait until `E2E_V71_DONE` appears and `wc -l == 250`.
- Pull ALL artifacts immediately to local `TAB-3D-Grounding-Project/tab_cloud/e2e_results/`:
  1. `smoke10_e2e_v71.jsonl` + `run_smoke10_e2e_v71.log`
  2. `results_e2e_full250_v71.jsonl`
  3. `results_e2e_full250_v71.jsonl.manifest.json`
  4. `results_e2e_full250_v71.jsonl.usage.jsonl`
  5. `summary_e2e_v71.txt`
  6. `run_e2e_v71_dev250.log`
- Confirm AutoDL instance is shut down & billing stopped (`shutdown -h now` + verify SSH `NoValidConnectionsError` -> `CONFIRMED_OFFLINE`).

---

## 5. Mandatory Receipt: `tab_cloud/ops/RUN_REPORT_e2e_v71_stage2_dev250.md`

Record verbatim:
1. GPU model, free disk, and `9/9` MD5 verification table.
2. Remote `test_e2e_v7_unified.py` output (`10/10 OK`).
3. 10-query smoke gate summary (10/10 status, `oracle_iou` & `pred_iou` counts, `usage.jsonl` line count).
4. Full Dev-250 completion time, `wc -l` (`250`), local pulled file paths + MD5s, and raw contents of `summary_e2e_v71.txt` + `RECONCILE` line.
5. Final GPU shutdown confirmation (`CONFIRMED_OFFLINE`).
