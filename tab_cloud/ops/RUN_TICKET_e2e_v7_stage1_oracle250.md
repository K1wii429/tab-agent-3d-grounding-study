# RUN_TICKET: E2E-v7 Stage 1 Oracle-Only Zero-API Gate & Stage 2 Full Dev-250

- **Ticket ID**: `e2e_v7_stage1_oracle250`
- **Date**: 2026-12-27
- **Coordinator**: Antigravity -> **Executor**: DSH (AutoDL Cloud Ops Specialist)
- **Strict Ops Boundary (`OPS_GUIDE.md` / `WORKFLOW_3AGENT.md`)**:
  - DSH MUST NOT edit any algorithm, evaluation, test, or shell script file, and MUST NOT execute `git commit` or `git push`.
  - If any upload MD5 check, remote unit test, or runtime step fails, STOP immediately, preserve raw logs, shut down the GPU if idle, and write exact logs into `tab_cloud/ops/RUN_REPORT_e2e_v7_stage1_oracle250.md` for Antigravity adjudication.
  - NEVER print, echo, or write SSH passwords or `/root/relay_key` into any log or report.

---

## 1. Exact Upload Manifest & Local MD5 Checksums (7 Files)

Upload all 7 files below via `tab_cloud/ssh_run.py` and verify exact remote `md5sum` match (`7/7` exact match required before running tests):

| # | Local Path (under `TAB-3D-Grounding-Project/`) | Remote Path | Bytes | Local MD5 |
|---|---|---|---:|---|
| 1 | `TAB-Agent/agent/tools/v7_frontend.py` | `/root/autodl-tmp/tab-agent/agent/tools/v7_frontend.py` | 22897 | `06c6b3f2d0c49f530da0f52aada36ec2` |
| 2 | `TAB-Agent/agent/tools/sparf_frustum.py` | `/root/autodl-tmp/tab-agent/agent/tools/sparf_frustum.py` | 29375 | `930cbb4a4fc4dda167efbd1cde655ee8` |
| 3 | `tab_cloud/e2e_harness_eval.py` | `/root/autodl-tmp/tab_cloud/e2e_harness_eval.py` | 175417 | `611bd9e96b594a06c3c537bbf1ad4018` |
| 4 | `tab_cloud/run_e2e_v7_oracle250.sh` | `/root/autodl-tmp/tab_cloud/run_e2e_v7_oracle250.sh` | 3160 | `fe9e7673895cdc441c4ded9a7eb9e241` |
| 5 | `tab_cloud/run_e2e_v7_dev250.sh` | `/root/autodl-tmp/tab_cloud/run_e2e_v7_dev250.sh` | 3135 | `8c8d97f442680e7c3ff2e32ef70c91fe` |
| 6 | `tab_cloud/tests/test_e2e_v7_unified.py` | `/root/autodl-tmp/tab_cloud/tests/test_e2e_v7_unified.py` | 25531 | `164ea13a71de5d23f9a7b72493a4c950` |
| 7 | `tab_cloud/holdout_data/cached_parse_dev250_v2.jsonl` | `/root/autodl-tmp/tab_cloud/cached_parse_dev250_v2.jsonl` | 60134 | `82a645377d6f3f1c5f613ab39d8cd6b2` |

---

## 2. Pre-Flight Environment & Remote Unit Test Gate

1. Check GPU & disk (`nvidia-smi` >= 12 GB VRAM; `df -h /root/autodl-tmp` >= 10 GB free; verify `/root/anno_250_with_gt.json`, `/root/autodl-tmp/scannet-dataset`, `/root/autodl-tmp/scannet-frames`, `/root/autodl-tmp/models/sam3`, `/root/relay_key` exist).
2. Set executable permissions on shell scripts and confirm pure LF (`file /root/autodl-tmp/tab_cloud/run_e2e_v7_*.sh` has no CRLF):
   ```bash
   chmod +x /root/autodl-tmp/tab_cloud/run_e2e_v7_oracle250.sh /root/autodl-tmp/tab_cloud/run_e2e_v7_dev250.sh
   ```
3. Verify all 7 remote MD5 checksums match Section 1 (`7/7` exact match).
4. Run remote CPU unit test gate (~2s):
   ```bash
   TAB_DIR=/root/autodl-tmp/tab-agent PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud \
     /root/autodl-tmp/tabenv/bin/python -m unittest /root/autodl-tmp/tab_cloud/tests/test_e2e_v7_unified.py -v
   ```
   **GATE**: Must print `Ran 10 tests ... OK`. If ANY test fails, STOP and report raw output.

---

## 3. Stage 1: Dev-250 Oracle-Only Zero-API Gate (~25–30 min GPU, $0 API!)

Launch detached with `AUTO_SHUTDOWN=0` so GPU stays alive if Stage 1 passes:
```bash
mkdir -p /root/autodl-tmp/e2e_results
nohup env AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_e2e_v7_oracle250.sh \
  > /root/autodl-tmp/e2e_results/run_e2e_v7_oracle250.log 2>&1 &
```

- Monitor every 5 minutes (`wc -l /root/autodl-tmp/e2e_results/results_e2e_v7_oracle250.jsonl`, `tail -n 10 /root/autodl-tmp/e2e_results/run_e2e_v7_oracle250.log`, `nvidia-smi`).
- Wait until `E2E_V7_ORACLE250_DONE` appears and `wc -l == 250`.
- Pull Stage 1 artifacts immediately to local `TAB-3D-Grounding-Project/tab_cloud/e2e_results/`:
  - `results_e2e_v7_oracle250.jsonl`
  - `results_e2e_v7_oracle250.jsonl.manifest.json`
  - `run_e2e_v7_oracle250.log`
  (Do NOT pull the large `v7_pool_dev250/` directory unless Antigravity later requests it.)

### Stage 1 Hard Go/No-Go Decision Rule (Read Tail of `run_e2e_v7_oracle250.log`)
- **PASS CONDITION**: `n=250` AND `kept_ora@0.5 >= 145` (`58.00%`, target `>= 147 / 58.80%`) AND `avg_n_clusters <= 10.0`.
- **IF FAIL (`kept_ora@0.5 < 145` OR `avg_n_clusters > 10.0` OR any runtime error)**:
  - **DO NOT run Stage 2!**
  - Immediately execute `shutdown -h now`, verify SSH offline, fill `RUN_REPORT_e2e_v7_stage1_oracle250.md`, and report to user for Antigravity diagnosis.
- **IF PASS (`kept_ora@0.5 >= 145` AND `avg_n_clusters <= 10.0`)**:
  - Proceed directly to Stage 2 without shutting down the GPU!

---

## 4. Stage 2: Full Dev-250 E2E-v7 Run (Only If Stage 1 PASSED)

Launch detached with `AUTO_SHUTDOWN=1` (15-min grace period after completion):
```bash
nohup env AUTO_SHUTDOWN=1 CACHED_PARSE=/root/autodl-tmp/tab_cloud/cached_parse_dev250_v2.jsonl \
  bash /root/autodl-tmp/tab_cloud/run_e2e_v7_dev250.sh \
  > /root/autodl-tmp/e2e_results/run_e2e_v7_dev250.log 2>&1 &
```

- Monitor every 10 minutes (`wc -l /root/autodl-tmp/e2e_results/results_e2e_full250_v7.jsonl`, `tail -n 10 /root/autodl-tmp/e2e_results/run_e2e_v7_dev250.log`).
- Wait until `E2E_V7_DONE` appears and `wc -l == 250`.
- Pull ALL Stage 2 artifacts to local `TAB-3D-Grounding-Project/tab_cloud/e2e_results/`:
  - `results_e2e_full250_v7.jsonl`
  - `results_e2e_full250_v7.jsonl.manifest.json`
  - `results_e2e_full250_v7.jsonl.usage.jsonl`
  - `summary_e2e_v7.txt`
  - `run_e2e_v7_dev250.log`
- Confirm AutoDL instance is shut down & billing stopped (`shutdown -h now` + verify SSH `NoValidConnectionsError`).

---

## 5. Mandatory Receipt: `tab_cloud/ops/RUN_REPORT_e2e_v7_stage1_oracle250.md`

Record in `RUN_REPORT_e2e_v7_stage1_oracle250.md`:
1. GPU model, free disk space, and `7/7` MD5 verification table.
2. Remote `test_e2e_v7_unified.py` output (`10/10 OK`).
3. Stage 1 summary lines verbatim (`primary_ora@0.5`, `raw_ora@0.5`, `kept_ora@0.5`, `avg_n_clusters`, `n_pushed_over_4`, `best_oracle_source_on_hits`) and Gate decision (`PASS -> Stage 2` or `FAIL -> Shutdown`).
4. If Stage 2 ran: completion time, `wc -l`, local pulled file paths + MD5, raw tail of `summary_e2e_v7.txt`.
5. Final GPU shutdown confirmation (`CONFIRMED_OFFLINE`).
