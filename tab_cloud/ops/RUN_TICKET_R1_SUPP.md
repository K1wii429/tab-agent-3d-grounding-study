# RUN_TICKET_R1_SUPP — Round-1 大修补充实验云端执行工单（R7 / R1 / 可选 R2）

- **目标脚本与模式**：
  - **Phase A（单张 RTX 3090 24 GB 即可完成，默认必跑）**：
    - `Job 1 — R7`：零 VLM API 成本同掩码前端组件消融（`MODE=components`）与帧数缩放诊断（`MODE=k_scale`, `k ∈ {12, 24, 48}`）。
    - `Job 2 — R1`：推理配置对齐对照（`E2E-Frozen` 算法 + `TAB-Base` 主推理参数：`TAB_THINKING=0 / 640px / 1024 max_tokens` + `--profile_stages` 独占阶段耗时与峰值显存剖析，仅 ~834 次调用，预计 ~1–1.5 小时）。
  - **Phase B（可选，独立高显存实例：80 GB A100/A800 或双 48 GB 卡）**：
    - `Job 3 — R2`：本地 vLLM `Qwen/Qwen3-VL-32B-Instruct` 零 API 成本复测（`dev250` + `nr3d250`），详见第 5 节。
- **范围与绝对禁令**：
  - 严禁修改任何代码、脚本、参数或冻结历史结果文件（`results_e2e_full250_v63.jsonl` 仅作只读解析缓存上传，严禁覆盖修改）。
  - 严禁执行 `git commit` 或 `git push`。
  - 严禁把 SSH 密码、API Key 或 `/root/relay_key` 明文写入磁盘、报告或终端回显。
  - 遇单测失败、MD5 不符、冒烟报错、Traceback/OOM/401：立即停下并原样拉回日志交由用户与 Antigravity 裁决，严禁热修代码。
- **回执输出**：完成后填写 `TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_R1_SUPP.md`。

---

## 0. 本地基准变量（Windows PowerShell 5.1）

```powershell
$PY_LOCAL = 'C:\Users\K1wii\Work\tabenv\Scripts\python.exe'
$ROOT = 'd:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project'
$SSH = "$ROOT\tab_cloud\ssh_run.py"

$env:TAB_SSH_HOST = '<填入用户提供的 host>'
$env:TAB_SSH_PORT = '<填入用户提供的端口>'
$env:TAB_SSH_USER = 'root'
$env:TAB_SSH_PASSWORD = '<填入用户提供的单引号密码>'
```

PowerShell 5.1 提醒：用 `;` 串接命令并检查 `$LASTEXITCODE`，不要使用 `&&` 或 `||`；向 `ssh_run.py run '...'` / `kick '...'` 传参时避免内层双引号 `"`。

---

## 1. Phase A — 阶段 0：环境预检、上传 12 个文件、MD5 与单测门禁

### 1.1 预检 AutoDL 环境
```powershell
& $PY_LOCAL $SSH check
```
准入门槛：GPU 显存 >= 24 GB，`/root/autodl-tmp` 剩余空间 >= 15 GB，ScanNet 场景数 >= 115（`DS` 与 `FR` 均就绪），`/root/anno_250_with_gt.json` 与 `/root/relay_key` 存在。

### 1.2 上传 12 个已验收文件
```powershell
& $PY_LOCAL $SSH put "$ROOT\TAB-Agent\agent\tools\view_consensus.py" /root/autodl-tmp/tab-agent/agent/tools
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\e2e_results\results_e2e_full250_v63.jsonl" /root/autodl-tmp/e2e_results

& $PY_LOCAL $SSH put "$ROOT\tab_cloud\e2e_harness_eval.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\ablate_clustering_frontend.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_r1_confound_check.sh" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_r2_qwen3vl32b.sh" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_r7_frontend_ablation.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_r7_frontend_ablation.sh" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\test_r1_gpu_scripts.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\test_view_consensus.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\audit_r1_revision.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\test_audit_r1_revision.py" /root/autodl-tmp/tab_cloud
```

### 1.3 核对 LF 换行、可执行权限与精确 MD5
本地已验收 MD5 清单（远端必须逐项完全一致）：
- `view_consensus.py`: `05a752688c6738c73ea762077e2fb502`
- `results_e2e_full250_v63.jsonl`: `712444d4603621c62c41cdd608435583`
- `e2e_harness_eval.py`: `8e2b011d0e0b6b1a564518f240dfbb94`
- `ablate_clustering_frontend.py`: `407320bfba75cedc7273ae1c34e6606e`
- `run_r1_confound_check.sh`: `17857888a81ef9cc0a467e8f4aaf140a`
- `run_r2_qwen3vl32b.sh`: `85cf1816167572c1f3b4eb8d9d5b6e73`
- `run_r7_frontend_ablation.py`: `f98d6d3b8a94db72b4980df6b6b01f11`
- `run_r7_frontend_ablation.sh`: `bc88bb51dbc4a020602e052d9b535f87`
- `test_r1_gpu_scripts.py`: `c6a46ab586b8da353d2a6384fec24241`
- `test_view_consensus.py`: `f484be1c240f07f87ea01540675ee502`
- `audit_r1_revision.py`: `e09869a2618f4e8484984a5f5325b73a`
- `test_audit_r1_revision.py`: `d4535c7a5af4323750e455597e15afee`

```powershell
& $PY_LOCAL $SSH run 'chmod +x /root/autodl-tmp/tab_cloud/run_r1_confound_check.sh /root/autodl-tmp/tab_cloud/run_r2_qwen3vl32b.sh /root/autodl-tmp/tab_cloud/run_r7_frontend_ablation.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_r1_confound_check.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_r2_qwen3vl32b.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_r7_frontend_ablation.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_r7_frontend_ablation.py && md5sum /root/autodl-tmp/tab-agent/agent/tools/view_consensus.py /root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl /root/autodl-tmp/tab_cloud/e2e_harness_eval.py /root/autodl-tmp/tab_cloud/ablate_clustering_frontend.py /root/autodl-tmp/tab_cloud/run_r1_confound_check.sh /root/autodl-tmp/tab_cloud/run_r2_qwen3vl32b.sh /root/autodl-tmp/tab_cloud/run_r7_frontend_ablation.py /root/autodl-tmp/tab_cloud/run_r7_frontend_ablation.sh /root/autodl-tmp/tab_cloud/test_r1_gpu_scripts.py /root/autodl-tmp/tab_cloud/test_view_consensus.py /root/autodl-tmp/tab_cloud/audit_r1_revision.py /root/autodl-tmp/tab_cloud/test_audit_r1_revision.py && echo SCRIPT_CHECK_OK'
```

### 1.4 远端单元测试门禁（必须全部 PASS）
```powershell
& $PY_LOCAL $SSH run 'PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud TAB_DIR=/root/autodl-tmp/tab-agent /root/autodl-tmp/tabenv/bin/python -m unittest discover -s /root/autodl-tmp/tab_cloud -p test_r1_gpu_scripts.py -v' 300
& $PY_LOCAL $SSH run 'PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud TAB_DIR=/root/autodl-tmp/tab-agent /root/autodl-tmp/tabenv/bin/python -u /root/autodl-tmp/tab_cloud/test_view_consensus.py' 300
```
准入门槛：`test_r1_gpu_scripts.py` 输出 `Ran 14 tests ... OK`（exit 0）；`test_view_consensus.py` 输出 `ALL_VIEW_CONSENSUS_TESTS_PASSED`（exit 0）。

---

## 2. Phase A — Job 1：`R7` 同掩码前端组件消融与 `k_frames` 缩放（零 VLM API 成本）

### 2.1 `MODE=components`（固定 24 帧，5 个变体共享同一批 SAM3 掩码）

**冒烟测试（8 条，`AUTO_SHUTDOWN=0`）**：
```powershell
& $PY_LOCAL $SSH run 'rm -rf /root/autodl-tmp/e2e_results/r7_frontend_ablation/components/cached_parse/smoke'
& $PY_LOCAL $SSH kick 'MODE=components CACHED_PARSE=/root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_r7_frontend_ablation.sh > /root/autodl-tmp/e2e_results/run_r7_components_smoke.log 2>&1'
```
冒烟硬门禁：
- 日志含 `VLM=off` 与 `R7_ABLATION_DONE`，无 Traceback / OOM；
- `/root/autodl-tmp/e2e_results/r7_frontend_ablation/components/cached_parse/smoke/components_k24.jsonl` 精确 8 行合法 JSON；
- 每行 `variants` 含齐 `aabb_union`, `vc_full`, `vc_no_mutex`, `vc_no_depth`, `vc_containment`，且含非空 `frame_ids` 与 `min_c`。

**全量 250 条（`AUTO_SHUTDOWN=0`，因续跑 2.2 与 Job 2）**：
```powershell
& $PY_LOCAL $SSH kick 'MODE=components CACHED_PARSE=/root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_r7_frontend_ablation.sh > /root/autodl-tmp/e2e_results/run_r7_components_full.log 2>&1'
```
监控至 `R7_ABLATION_DONE` 且 `/root/autodl-tmp/e2e_results/r7_frontend_ablation/components/cached_parse/components_k24.jsonl` 满 **250 行**（无重无漏）。

### 2.2 `MODE=k_scale`（`k_frames ∈ {12, 24, 48}` 均匀采样）

**冒烟测试（8 条，`AUTO_SHUTDOWN=0`）**：
```powershell
& $PY_LOCAL $SSH run 'rm -rf /root/autodl-tmp/e2e_results/r7_frontend_ablation/k_scale/cached_parse/smoke'
& $PY_LOCAL $SSH kick 'MODE=k_scale CACHED_PARSE=/root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_r7_frontend_ablation.sh > /root/autodl-tmp/e2e_results/run_r7_kscale_smoke.log 2>&1'
```
冒烟硬门禁：日志含 `R7_ABLATION_DONE`，`.../k_scale/cached_parse/smoke/k_scale_k{12,24,48}.jsonl` 各精确 8 行合法 JSON，含 `frame_ids`、`aabb_union`、`vc_full`。

**全量 250 条（`AUTO_SHUTDOWN=0`，因续跑 Job 2）**：
```powershell
& $PY_LOCAL $SSH kick 'MODE=k_scale CACHED_PARSE=/root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_r7_frontend_ablation.sh > /root/autodl-tmp/e2e_results/run_r7_kscale_full.log 2>&1'
```
监控至 `R7_ABLATION_DONE` 且 `k_scale_k12.jsonl`, `k_scale_k24.jsonl`, `k_scale_k48.jsonl` 各满 **250 行**。

---

## 3. Phase A — Job 2：`R1` 推理对齐对照 + 阶段耗时剖析（~834 次调用，~1–1.5h）

### 3.1 冒烟测试（8 条，`AUTO_SHUTDOWN=0`）
```powershell
& $PY_LOCAL $SSH run 'rm -rf /root/autodl-tmp/e2e_results/r1_confound_nothink640/smoke'
& $PY_LOCAL $SSH kick 'ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_r1_confound_check.sh > /root/autodl-tmp/e2e_results/run_r1_smoke.log 2>&1'
```
冒烟硬门禁：
- 日志横幅明确显示 `thinking=0 max_side=640 max_tokens=1024 temperature=0 multi_image=1 profile_stages=1`；
- 日志含 `R1_CONFOUND_DONE`，无 Python Traceback / OOM / 401；
- `/root/autodl-tmp/e2e_results/r1_confound_nothink640/smoke/results.jsonl` 精确 8 行合法 JSON，每行含 `stage_timings`（全部字段非负且 `unattributed_s >= 0`）与有限 `peak_vram_mb`。
- **放行规则**：若用户话术授权“冒烟通过后不停机直接续跑全量”，在逐项验证通过后直接启动 3.2；否则停下来等待复核。

### 3.2 全量 250 条（`AUTO_SHUTDOWN=1`，900 秒兜底停机）
```powershell
& $PY_LOCAL $SSH kick 'AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_r1_confound_check.sh > /root/autodl-tmp/e2e_results/run_r1_full.log 2>&1'
```
分级监控：
- `N < 180`：每 15 分钟检查行数与日志尾部；
- `180 <= N < 235`：每 8 分钟检查；
- `N >= 235`：每 2–3 分钟检查，确保脚本退出后 900 秒兜底关机前拉回全部产物。
完成标记：`R1_CONFOUND_DONE` 且 `/root/autodl-tmp/e2e_results/r1_confound_nothink640/results.jsonl` 满 **250 行**。

---

## 4. Phase A — 产物拉回、本地校验、显式关机与回执

### 4.1 创建本地目标目录并拉回全部文件
```powershell
New-Item -ItemType Directory -Force -Path "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\components\cached_parse" | Out-Null
New-Item -ItemType Directory -Force -Path "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\k_scale\cached_parse" | Out-Null
New-Item -ItemType Directory -Force -Path "$ROOT\tab_cloud\e2e_results\r1_confound_nothink640" | Out-Null

# R7 components
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r7_frontend_ablation/components/cached_parse/components_k24.jsonl "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\components\cached_parse"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r7_frontend_ablation/components/cached_parse/components_k24.jsonl.manifest.json "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\components\cached_parse"

# R7 k_scale
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k12.jsonl "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\k_scale\cached_parse"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k12.jsonl.manifest.json "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\k_scale\cached_parse"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k24.jsonl "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\k_scale\cached_parse"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k24.jsonl.manifest.json "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\k_scale\cached_parse"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k48.jsonl "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\k_scale\cached_parse"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k48.jsonl.manifest.json "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation\k_scale\cached_parse"

# R1 confound check + profiler
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r1_confound_nothink640/results.jsonl "$ROOT\tab_cloud\e2e_results\r1_confound_nothink640"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/r1_confound_nothink640/results.jsonl.manifest.json "$ROOT\tab_cloud\e2e_results\r1_confound_nothink640"

# All logs
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_r7_components_smoke.log "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_r7_components_full.log "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_r7_kscale_smoke.log "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_r7_kscale_full.log "$ROOT\tab_cloud\e2e_results\r7_frontend_ablation"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_r1_smoke.log "$ROOT\tab_cloud\e2e_results\r1_confound_nothink640"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_r1_full.log "$ROOT\tab_cloud\e2e_results\r1_confound_nothink640"
```

### 4.2 本地 JSONL 完整性校验
```powershell
& $PY_LOCAL -c "import json,pathlib; root=pathlib.Path(r'$ROOT\tab_cloud\e2e_results'); files=['r7_frontend_ablation/components/cached_parse/components_k24.jsonl','r7_frontend_ablation/k_scale/cached_parse/k_scale_k12.jsonl','r7_frontend_ablation/k_scale/cached_parse/k_scale_k24.jsonl','r7_frontend_ablation/k_scale/cached_parse/k_scale_k48.jsonl','r1_confound_nothink640/results.jsonl']; [print(f,len(rows),len({int(r['idx']) for r in rows}),'ok' if len(rows)==250 and {int(r['idx']) for r in rows}==set(range(250)) else 'BAD') for f in files for rows in [[json.loads(l) for l in (root/f).read_text(encoding='utf-8').splitlines() if l.strip()]]]"
```
硬门槛：5 个 `.jsonl` 全部打印 `250 250 ok`；且 `r1_confound_nothink640/results.jsonl` 每行含非空 `stage_timings` 与 `peak_vram_mb`。

### 4.3 确认关机停费并填写回执
```powershell
& $PY_LOCAL $SSH run 'sync; shutdown -h now'
```
等待 30 秒后复验 `& $PY_LOCAL $SSH check` 超时断开，填写 `TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_R1_SUPP.md`（仅记录事实、耗时、字节数、重试次数、完整性校验结果与关机证明，严禁做科研指标涨跌解读）。

---

## 5. 可选 Phase B — `R2` 本地 `Qwen/Qwen3-VL-32B-Instruct`（独立高显存实例）

> 仅在用户另行租用 **80 GB A100/A800**（`MODE=bf16_80g`，推荐，与官方无量化 BF16 对齐）或 **双 48 GB 卡**（`MODE=bf16_tp2`）后执行；严禁在 24 GB 3090 上启动。`MODE=awq_48g` 仅作无 80 GB 卡时备选且必须显式披露量化影响。

1. **前置确认**：同第 1 节上传并校验 `view_consensus.py`、`e2e_harness_eval.py`、`run_r2_qwen3vl32b.sh` 等文件；若运行 `SPLIT=nr3d250`，还需确认 `/root/autodl-tmp/tab_cloud/data_nr3d/nr3d_250_with_gt.json` 已就位。
2. **启动本地 vLLM**（监听 `127.0.0.1:8000/v1`，**必须为 `cuda:0` 上的 SAM3 `fp16` 预留 >= 6–8 GB 可用显存**，例如调整 `--gpu-memory-utilization`）：确认 `curl -s http://127.0.0.1:8000/v1/models` 返回精确 model ID。
3. **冒烟 -> 全量**：
   - `MODE=bf16_80g SPLIT=dev250 ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_r2_qwen3vl32b.sh > /root/autodl-tmp/e2e_results/run_r2_dev_smoke.log 2>&1`
   - 冒烟通过后跑 `SPLIT=dev250`（`AUTO_SHUTDOWN=0`）与 `SPLIT=nr3d250`（`AUTO_SHUTDOWN=1`），完成标记 `R2_QWEN3VL32B_DONE`。
4. **拉回 `/root/autodl-tmp/e2e_results/r2_qwen3vl32b/` 下全部 `results.jsonl` + `.manifest.json` 与日志**，校验 250 行无重无漏后执行 `sync; shutdown -h now` 停费并追加记录到 `RUN_REPORT_R1_SUPP.md`。
