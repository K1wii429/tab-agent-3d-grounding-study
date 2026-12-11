# RUN_TICKET_v63 — E2E-v6.3 云端执行工单

- **版本标识**：`E2E-v6.3`
- **门禁模式**：两段式（16 条冒烟 -> 研发 Agent 复核 -> 全量 250）
- **运维手册**：`TAB-3D-Grounding-Project\tab_cloud\ops\OPS_GUIDE.md`
- **回执输出路径**：`TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_v63.md`

---

## 1. 本地基准变量（PowerShell 5.1）

```powershell
$PY_LOCAL = 'C:\Users\K1wii\Work\tabenv\Scripts\python.exe'
$ROOT = 'd:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project'
$SSH = "$ROOT\tab_cloud\ssh_run.py"

$env:TAB_SSH_HOST = 'connect.nmb2.seetacloud.com'
$env:TAB_SSH_PORT = '<填入用户提供的端口>'
$env:TAB_SSH_USER = 'root'
$env:TAB_SSH_PASSWORD = '<填入用户提供的密码>'
```

---

## 2. 阶段 0：预检、上传与远端单测

### 2.1 预检 AutoDL 环境
```powershell
& $PY_LOCAL $SSH check
```
准入门槛：GPU 正常识别、`/root/autodl-tmp` 剩余空间 >= 10 GB、`scannet-frames=115`、`scannet-dataset=115`、4 个核心文件均存在（若新开卡后台仍在拷贝数据盘，等待拷贝完成后复检）。

### 2.2 上传 5 个增量文件到 `/root/autodl-tmp/tab_cloud` 与 MD5 校验
```powershell
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\e2e_harness_eval.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\gt_b4_harness.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\offline_eval_audit.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\test_view_consensus.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_e2e_v63.sh" /root/autodl-tmp/tab_cloud
```

预期 MD5（上传后务必逐一核对一致）：
- `e2e_harness_eval.py`：`3fd1f48dd6dfd00256181bf7ecd57309`
- `gt_b4_harness.py`：`dd8020ee4ae2b609c598d1a161107d27`
- `offline_eval_audit.py`：`41b058fcddcfc7261690cc36775b15e7`
- `test_view_consensus.py`：`267c4ca2fb54bbc079bac8b53fb2f85e`
- `run_e2e_v63.sh`：`bc98c4c5ac379b967dc61d3870d72929`

### 2.3 校验脚本换行符、权限与 MD5
```powershell
& $PY_LOCAL $SSH run 'chmod +x /root/autodl-tmp/tab_cloud/run_e2e_v63.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_e2e_v63.sh && md5sum /root/autodl-tmp/tab_cloud/e2e_harness_eval.py /root/autodl-tmp/tab_cloud/gt_b4_harness.py /root/autodl-tmp/tab_cloud/offline_eval_audit.py /root/autodl-tmp/tab_cloud/test_view_consensus.py /root/autodl-tmp/tab_cloud/run_e2e_v63.sh && echo LF_OK'
```
准入门槛：输出 `LF_OK`、5 项 MD5 全一致且退出码为 0。

### 2.4 远端单元测试（28 项）
```powershell
& $PY_LOCAL $SSH run 'PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud /root/autodl-tmp/tabenv/bin/python /root/autodl-tmp/tab_cloud/test_view_consensus.py' 300
```
准入门槛：必须输出 `ALL_VIEW_CONSENSUS_TESTS_PASSED` 且退出码为 0（云端跳过 Test 2 本地数据属正常）。

---

## 3. 阶段 1：16 条针对性冒烟测试（`AUTO_SHUTDOWN=0`）

目标样本：`7,11,25,73,88,90,111,114,130,136,139,143,149,185,227,248`（涵盖直通 3～4 簇、M2 保护样本及 `nc>=5` 双视角分歧/丢分样本，预计耗时 14～22 分钟）。

### 3.1 清理旧冒烟文件并后台启动
```powershell
& $PY_LOCAL $SSH run 'rm -f /root/autodl-tmp/e2e_results/smoke_v63_16.jsonl /root/autodl-tmp/e2e_results/smoke_v63_16.jsonl.manifest.json /root/autodl-tmp/e2e_results/run_smoke_v63.log'
& $PY_LOCAL $SSH kick 'ONLY_IDX=7,11,25,73,88,90,111,114,130,136,139,143,149,185,227,248 AUTO_SHUTDOWN=0 OUT_FILE=/root/autodl-tmp/e2e_results/smoke_v63_16.jsonl IMG_DIR=/root/autodl-tmp/e2e_results/imgs_smoke_v63 bash /root/autodl-tmp/tab_cloud/run_e2e_v63.sh > /root/autodl-tmp/e2e_results/run_smoke_v63.log 2>&1'
```

### 3.2 监控冒烟进度
```powershell
& $PY_LOCAL $SSH run 'wc -l /root/autodl-tmp/e2e_results/smoke_v63_16.jsonl 2>/dev/null; tail -n 15 /root/autodl-tmp/e2e_results/run_smoke_v63.log'
```
每 3～5 分钟检查一次，直到日志出现 `E2E_V63_DONE` 且 `smoke_v63_16.jsonl` 达到 16 行。

### 3.3 拉回冒烟产物并停机等待复核
```powershell
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/smoke_v63_16.jsonl "$ROOT\tab_cloud\e2e_results\"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/smoke_v63_16.jsonl.manifest.json "$ROOT\tab_cloud\e2e_results\"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_smoke_v63.log "$ROOT\tab_cloud\e2e_results\"
```
到本地后校验 `smoke_v63_16.jsonl` 恰好 16 行合法 JSON 且无 Traceback。填写 `RUN_REPORT_v63.md` 的阶段 1，**然后停止并提示用户通知研发 Agent 复核结果，未获放行前严禁启动阶段 2**（阶段 1 保持开机等待放行）。

---

## 4. 阶段 2：全量 250 条评测（仅在用户确认阶段 1 放行后执行）

预计耗时 4.0～5.2 小时。脚本默认开启 `AUTO_SHUTDOWN=1`（900 秒断线兜底关机）。

### 4.1 清理旧结果并后台启动全量
```powershell
& $PY_LOCAL $SSH run 'rm -f /root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl /root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl.manifest.json /root/autodl-tmp/e2e_results/run_v63.log /root/autodl-tmp/e2e_results/summary_e2e_v63.txt'
& $PY_LOCAL $SSH kick 'AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_e2e_v63.sh > /root/autodl-tmp/e2e_results/run_v63.log 2>&1'
```

### 4.2 分级监控进度
```powershell
& $PY_LOCAL $SSH run 'wc -l /root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl 2>/dev/null; tail -n 15 /root/autodl-tmp/e2e_results/run_v63.log'
```
轮询节奏：`N < 200` 每 20～30 分钟一次；`200 <= N < 235` 每 10 分钟一次；`N >= 235` 每 3 分钟一次。

### 4.3 拉回全量产物并本地完整性校验
```powershell
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl "$ROOT\tab_cloud\e2e_results\"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/results_e2e_full250_v63.jsonl.manifest.json "$ROOT\tab_cloud\e2e_results\"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_v63.log "$ROOT\tab_cloud\e2e_results\"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/summary_e2e_v63.txt "$ROOT\tab_cloud\e2e_results\"
```
本地校验：250 行合法 JSON（`idx` 覆盖 0～249 无重复）、manifest 非空、日志含 `E2E_V63_DONE` 且无 Traceback。

### 4.4 显式关机与回执
确认 4 个文件全部落盘且校验通过后，立即执行关机：
```powershell
& $PY_LOCAL $SSH run 'sync; shutdown -h now'
```
复验 SSH 断开后补全 `TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_v63.md` 并向用户汇报。

---

## 5. 中止与上报标准（满足任一条立即暂停并带回日志）

1. 预检未通过（无 GPU、`/root/autodl-tmp` 剩余 < 10 GB、ScanNet 场景数 != 115、核心文件缺失）。
2. 远端 `test_view_consensus.py` 未通过或脚本非 LF 或 MD5 不一致。
3. 运行日志出现 Python `Traceback`、`CUDA out of memory` 或连续 API 鉴权/配额失败。
4. 后台进程消失且结果未达预期行数，或行数连续超过 15 分钟无增长且远端无活跃 Python 进程。
