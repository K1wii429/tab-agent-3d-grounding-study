# RUN_TICKET_SUITE_B — Suite B 场景严格零重叠 ScanRefer Holdout 250 云端执行工单

- **目标配置**：`E2E-Frozen`（冻结版 `E2E-v6.3 + alt_fp_path`，严格零调参）
- **核心使命**：在 **26 个与 Dev-115 场景完全零重叠** 的全新 ScanRefer Val 场景（`n=250`，`unique=107`，`multiple=143`，`seed=2026`）上完成 `E2E-Frozen` 盲测，为顶会论文补齐最终泛化实证。
- **范围与成本硬边界**：
  - 本工单 **仅执行** `prep`、`e2e`（8 条独立冒烟 -> 250 条全量）与 `audit`。
  - **严禁启动 `STEP=base`**（API 版 `TAB-Base` 耗时约 35 小时且高额费用，经研发侧决定暂不执行）。
  - 严禁修改任何代码、脚本或配置参数，严禁执行 `git commit` / `git push`。
- **回执输出**：完成后填写 `TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_SUITE_B.md`。

---

## 0. 本地基准变量（PowerShell 5.1）

```powershell
$PY_LOCAL = 'C:\Users\K1wii\Work\tabenv\Scripts\python.exe'
$ROOT = 'd:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project'
$SSH = "$ROOT\tab_cloud\ssh_run.py"

$env:TAB_SSH_HOST = '<填入用户提供的 host>'
$env:TAB_SSH_PORT = '<填入用户提供的端口>'
$env:TAB_SSH_USER = 'root'
$env:TAB_SSH_PASSWORD = '<填入用户提供的单引号密码>'
```

---

## 1. 阶段 0：预检、同步脚本、上传 8 个本地打包场景并校验

### 1.1 预检 AutoDL 环境
```powershell
& $PY_LOCAL $SSH check
```
准入门槛：GPU 正常识别，`/root/autodl-tmp` 剩余空间 >= 15 GB（当前已有 133 场景，本次新增仅 ~464 MB），`/root/anno_250_with_gt.json` 与 `/root/relay_key` 就位。

### 1.2 上传并校验脚本（确保远端与本地 `#016` 后完全一致）
```powershell
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\download_scenes_bulk.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\build_scanrefer_holdout.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\audit_validation_suites.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\e2e_harness_eval.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\gt_b4_harness.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_benchmark.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_suite_b_holdout.sh" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\test_view_consensus.py" /root/autodl-tmp/tab_cloud
```
校验 LF 换行与 MD5（必须逐项完全一致）：
- `download_scenes_bulk.py`: `412b0383a11ba1edca1dd5349cd35116`
- `build_scanrefer_holdout.py`: `4cbacb964cafe19860ae5991e00e2819`
- `audit_validation_suites.py`: `960ca216d57c853f5ed9757f7846af3b`
- `e2e_harness_eval.py`: `dd818cf5104f57686c43c4a0b11b9358`
- `gt_b4_harness.py`: `878db7d3b890f9307a85e8cd393b0ac6`
- `run_benchmark.py`: `13e68cda2776e1c665ccfcd798960587`
- `run_suite_b_holdout.sh`: `b5bcf445a2d70286997ab084f001b375`
- `test_view_consensus.py`: `f484be1c240f07f87ea01540675ee502`

```powershell
& $PY_LOCAL $SSH run 'chmod +x /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_benchmark.py && md5sum /root/autodl-tmp/tab_cloud/download_scenes_bulk.py /root/autodl-tmp/tab_cloud/build_scanrefer_holdout.py /root/autodl-tmp/tab_cloud/audit_validation_suites.py /root/autodl-tmp/tab_cloud/e2e_harness_eval.py /root/autodl-tmp/tab_cloud/gt_b4_harness.py /root/autodl-tmp/tab_cloud/run_benchmark.py /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh /root/autodl-tmp/tab_cloud/test_view_consensus.py && echo SCRIPT_CHECK_OK'
```

### 1.3 上传 Holdout 清单与本地预打包的 8 个新场景（零云端外网下载耗时）
本地已通过 `build_scanrefer_holdout.py` 构建完成严格零重叠切分（`overlap=0`），并已在本地零 GPU 费下载打包仅缺的 8 个新场景（`scene0015_00, scene0164_00, scene0342_00, scene0441_00, scene0490_00, scene0595_00, scene0684_00, scene0701_00`，其余 18 场景已存在于远端 133 场景中）。

1. 上传 Holdout 切分文件（无需上传原始 6.3 MB `ScanRefer_filtered_val.json`）：
```powershell
& $PY_LOCAL $SSH run 'mkdir -p /root/autodl-tmp/tab_cloud/holdout_data'
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\holdout_data\scanrefer_holdout_250.json" /root/autodl-tmp/tab_cloud/holdout_data
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\holdout_data\scenes_holdout_250.txt" /root/autodl-tmp/tab_cloud/holdout_data
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\holdout_data\scanrefer_holdout_250.json.manifest.json" /root/autodl-tmp/tab_cloud/holdout_data
```
校验切分文件 MD5：
- `scanrefer_holdout_250.json`: `3c30f5424fb5c79c52bb66a2fd9e483c`
- `scenes_holdout_250.txt`: `f23ea4765393a1f8e17d2cc37f4f3a1c`
- `scanrefer_holdout_250.json.manifest.json`: `ebb89f8ff31c5cf647fee1a5c9ec6b40`

2. 上传 `suite_b_missing_8_scenes.tar`（`499,793,920` 字节 / `476.64 MB`，MD5 `8208b529196458fb25cfaadac0c83f58`）并解压：
```powershell
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\local_scene_cache\suite_b_missing_8_scenes.tar" /root/autodl-tmp
& $PY_LOCAL $SSH run 'md5sum /root/autodl-tmp/suite_b_missing_8_scenes.tar && tar -xf /root/autodl-tmp/suite_b_missing_8_scenes.tar -C /root/autodl-tmp && rm -f /root/autodl-tmp/suite_b_missing_8_scenes.tar && echo DS=$(ls -d /root/autodl-tmp/scannet-dataset/scene* | wc -l) FR=$(ls -d /root/autodl-tmp/scannet-frames/scene* | wc -l)' 300
```
准入门槛：tar MD5 严格等于 `8208b529196458fb25cfaadac0c83f58`，解压后 `DS=141`、`FR=141`。

### 1.4 远端 35 项单元测试 + `STEP=prep` 挂载精确 GT
```powershell
& $PY_LOCAL $SSH run 'PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud /root/autodl-tmp/tabenv/bin/python -u /root/autodl-tmp/tab_cloud/test_view_consensus.py' 300
& $PY_LOCAL $SSH run 'mkdir -p /root/autodl-tmp/e2e_results/suite_b_holdout && STEP=prep AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh > /root/autodl-tmp/e2e_results/run_suite_b_prep.log 2>&1 && cat /root/autodl-tmp/e2e_results/run_suite_b_prep.log' 600
```
准入门槛：
- 单测输出 `ALL_VIEW_CONSENSUS_TESTS_PASSED` 且退出码 0；
- `STEP=prep` 日志确认 `待下载 0` 且 `[holdout] Attached exact gt_bbox to 250 rows`。

---

## 2. 阶段 1：8 条独立冒烟门禁（`AUTO_SHUTDOWN=0`）

```powershell
& $PY_LOCAL $SSH run 'rm -f /root/autodl-tmp/e2e_results/suite_b_holdout/smoke_e2e.jsonl /root/autodl-tmp/e2e_results/suite_b_holdout/smoke_e2e.jsonl.manifest.json && rm -rf /root/autodl-tmp/e2e_results/suite_b_holdout/imgs_smoke'
& $PY_LOCAL $SSH kick 'STEP=e2e ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0 E2E_OUT=/root/autodl-tmp/e2e_results/suite_b_holdout/smoke_e2e.jsonl E2E_IMG=/root/autodl-tmp/e2e_results/suite_b_holdout/imgs_smoke bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh > /root/autodl-tmp/e2e_results/run_smoke_suite_b.log 2>&1'
```

冒烟通关硬门禁（8 条全部跑完后校验）：
- `smoke_e2e.jsonl` 精确 8 行（`idx=0..7`），8/8 条为有限正尺寸 6-float `pred_bbox`，非零簇、零 Traceback / OOM / 鉴权报错；
- 均耗时 `<= 150 s/q`；
- 拉回 `smoke_e2e.jsonl` 与 `run_smoke_suite_b.log` 至 `tab_cloud\e2e_results\suite_b_holdout\`；
- **放行规则**：若用户在下发本任务时要求“冒烟通过后不停机直接续跑全量”，则在本地脚本校验 8/8 硬门禁通过后直接进入阶段 2；否则停机暂停或等待研发 Agent 复核指令。

---

## 3. 阶段 2：Suite B 全量 250 条 `E2E-Frozen` + `audit` + 拉回停机

### 3.1 全量运行（预计 ~6 小时，开启 `AUTO_SHUTDOWN=1` 兜底停机）
```powershell
& $PY_LOCAL $SSH kick 'STEP=e2e AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh > /root/autodl-tmp/e2e_results/run_suite_b_e2e.log 2>&1'
```
监控至 `SUITE_B_DONE` 且 `results_e2e_holdout.jsonl` 满 **250 行**（若中途网关读超时触发异常退出或中断，重跑同一命令可无缝断点续跑，但严禁手动修改代码）。

### 3.2 纯 CPU 零重叠审计（若实例已兜底自动关机，可无卡模式开机执行；若未关机则直接跑）
```powershell
& $PY_LOCAL $SSH run 'STEP=audit AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh > /root/autodl-tmp/e2e_results/run_suite_b_audit.log 2>&1 && cat /root/autodl-tmp/e2e_results/suite_b_holdout/summary_suite_b_holdout.txt' 120
```
准入门槛：`overlap=0`、`n=250 dup=0 miss=0 extra=0`。

### 3.3 拉回产物与本地完整性校验
将以下全部产物拉回至本地（前一项写入 `tab_cloud\holdout_data\`，其余写入 `tab_cloud\e2e_results\suite_b_holdout\`）：
- `/root/autodl-tmp/tab_cloud/holdout_data/scanrefer_holdout_250.json`（已挂载精确 `gt_bbox` 版，必须拉回覆盖本地未挂载版！）
- `/root/autodl-tmp/e2e_results/suite_b_holdout/results_e2e_holdout.jsonl`
- `/root/autodl-tmp/e2e_results/suite_b_holdout/results_e2e_holdout.jsonl.manifest.json`
- `/root/autodl-tmp/e2e_results/suite_b_holdout/summary_suite_b_holdout.txt`
- `/root/autodl-tmp/e2e_results/run_suite_b_prep.log`
- `/root/autodl-tmp/e2e_results/run_smoke_suite_b.log`
- `/root/autodl-tmp/e2e_results/run_suite_b_e2e.log`
- `/root/autodl-tmp/e2e_results/run_suite_b_audit.log`

本地校验 `results_e2e_holdout.jsonl` 精确 250 行、`idx` 0–249 无重无漏、`dup=0 miss=0`。

### 3.4 确认关机停费并填写回执
```powershell
& $PY_LOCAL $SSH run 'sync; shutdown -h now'
```
等待 30 秒后复验 `& $PY_LOCAL $SSH check` 报超时断开，并在 `TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_SUITE_B.md` 如实记录过程、耗时、日志校验、文件清单及关机证明（严禁对指标做科研涨跌解读或触发任何 Git 命令）。
