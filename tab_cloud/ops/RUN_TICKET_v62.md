# RUN_TICKET_v62 — E2E-v6.2 云端执行工单

- **版本标识**：`E2E-v6.2`
- **门禁模式**：两段式（16 条冒烟 -> 研发 Agent 复核 -> 全量 250）
- **运维手册**：`TAB-3D-Grounding-Project\tab_cloud\ops\OPS_GUIDE.md`
- **回执输出路径**：`TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_v62.md`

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
准入门槛：GPU 正常识别、`/root/autodl-tmp` 剩余空间 >= 10 GB、`scannet-frames=115`、`scannet-dataset=115`、4 个核心文件均存在。

### 2.2 上传 5 个增量文件到 `/root/autodl-tmp/tab_cloud`
```powershell
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\e2e_harness_eval.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\gt_b4_harness.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\offline_eval_audit.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\test_view_consensus.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_e2e_v62.sh" /root/autodl-tmp/tab_cloud
```

### 2.3 校验脚本换行符与可执行权限
```powershell
& $PY_LOCAL $SSH run 'chmod +x /root/autodl-tmp/tab_cloud/run_e2e_v62.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_e2e_v62.sh && echo LF_OK'
```
准入门槛：输出 `LF_OK` 且退出码为 0。

### 2.4 远端单元测试（25 项）
```powershell
& $PY_LOCAL $SSH run 'PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud /root/autodl-tmp/tabenv/bin/python /root/autodl-tmp/tab_cloud/test_view_consensus.py' 300
```
准入门槛：必须输出 `ALL_VIEW_CONSENSUS_TESTS_PASSED` 且退出码为 0。未通过则立即中止并上报。

---

## 3. 阶段 1：16 条针对性冒烟测试（`AUTO_SHUTDOWN=0`）

目标样本：`7,11,25,65,67,73,92,119,137,144,149,155,173,203,246,249`（预计耗时 12～18 分钟）。

### 3.1 清理旧冒烟文件并后台启动
```powershell
& $PY_LOCAL $SSH run 'rm -f /root/autodl-tmp/e2e_results/smoke_v62_16.jsonl /root/autodl-tmp/e2e_results/smoke_v62_16.jsonl.manifest.json /root/autodl-tmp/e2e_results/run_smoke_v62.log'
& $PY_LOCAL $SSH kick 'ONLY_IDX=7,11,25,65,67,73,92,119,137,144,149,155,173,203,246,249 AUTO_SHUTDOWN=0 OUT_FILE=/root/autodl-tmp/e2e_results/smoke_v62_16.jsonl IMG_DIR=/root/autodl-tmp/e2e_results/imgs_smoke_v62 bash /root/autodl-tmp/tab_cloud/run_e2e_v62.sh > /root/autodl-tmp/e2e_results/run_smoke_v62.log 2>&1'
```

### 3.2 监控冒烟进度
```powershell
& $PY_LOCAL $SSH run 'wc -l /root/autodl-tmp/e2e_results/smoke_v62_16.jsonl 2>/dev/null; tail -n 15 /root/autodl-tmp/e2e_results/run_smoke_v62.log'
```
每 3～5 分钟检查一次，直到日志出现 `E2E_V62_DONE` 或 `smoke_v62_16.jsonl` 达到 16 行且进程结束。

### 3.3 拉回冒烟产物并停机等待复核
```powershell
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/smoke_v62_16.jsonl "$ROOT\tab_cloud\e2e_results\"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_smoke_v62.log "$ROOT\tab_cloud\e2e_results\"
```
到本地后校验 `smoke_v62_16.jsonl` 恰好 16 行合法 JSON 且无 Traceback。填写 `RUN_REPORT_v62.md` 的阶段 1，**然后停止并提示用户通知研发 Agent 复核结果，未获放行前严禁启动阶段 2**（注意阶段 1 设了 `AUTO_SHUTDOWN=0`，实例会保持开机以便复核通过后直接开跑全量；若用户决定暂不开全量，再按用户指示关机）。

---

## 3.5 阶段 1.5：参数回退补传与 3 条复验（通过后自动接续阶段 2）

说明：研发 Agent 复核阶段 1 后已回退 `run_e2e_v62.sh` 中两处激进参数（取消 `--subtype_broad_union` 与 `--core_preserve_orig`，将 `--core_max_orig_frames` 改回 `2`、`--core_min_vol_ratio` 改回 `0.90`）。Python 源码未修改，无需重传 `.py` 文件。

### 3.5.1 仅重新上传 `run_e2e_v62.sh` 并校验 LF 与权限
```powershell
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_e2e_v62.sh" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH run 'chmod +x /root/autodl-tmp/tab_cloud/run_e2e_v62.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_e2e_v62.sh && md5sum /root/autodl-tmp/tab_cloud/run_e2e_v62.sh && echo LF_OK'
```

### 3.5.2 跑 3 条快速复验（`11,119,137`，预计 2～3 分钟，`AUTO_SHUTDOWN=0`）
```powershell
& $PY_LOCAL $SSH run 'rm -f /root/autodl-tmp/e2e_results/smoke_v62_fix3.jsonl /root/autodl-tmp/e2e_results/smoke_v62_fix3.jsonl.manifest.json /root/autodl-tmp/e2e_results/run_smoke_v62_fix3.log'
& $PY_LOCAL $SSH kick 'ONLY_IDX=11,119,137 AUTO_SHUTDOWN=0 OUT_FILE=/root/autodl-tmp/e2e_results/smoke_v62_fix3.jsonl IMG_DIR=/root/autodl-tmp/e2e_results/imgs_smoke_v62_fix3 bash /root/autodl-tmp/tab_cloud/run_e2e_v62.sh > /root/autodl-tmp/e2e_results/run_smoke_v62_fix3.log 2>&1'
```

### 3.5.3 拉回并校验硬门槛（全过则直接自动开跑阶段 2，不再停顿等待）
```powershell
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/smoke_v62_fix3.jsonl "$ROOT\tab_cloud\e2e_results\"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_smoke_v62_fix3.log "$ROOT\tab_cloud\e2e_results\"
```
硬门槛（以下全部满足即通过，运维 Agent 在 `RUN_REPORT_v62.md` 补充记录阶段 1.5 后**立刻执行第 4 节全量 250**）：
1. `smoke_v62_fix3.jsonl` 恰好 3 行合法 JSON、全部 `status == "ok"`、日志含 `E2E_V62_DONE` 且无 Traceback。
2. `idx=11` 与 `idx=119` 均满足 `refine_applied == false`（确认 `core_max_orig_frames=2` 生效，不再误精修多帧簇）。
3. `idx=137` 满足 `pred_iou >= 0.50`（或若 VLM 另选候选，不存在 `pred_iou_pre_refine >= 0.50` 被精修打成 `pred_iou < 0.50` 的回退）。

若任一项未通过：立即中止，保留日志并更新 `RUN_REPORT_v62.md` 回报用户（保持开机或按风险关机并说明）。

---

## 4. 阶段 2：全量 250 条评测（仅在用户确认阶段 1 放行后执行）

预计耗时 3.2～4.0 小时。脚本默认开启 `AUTO_SHUTDOWN=1`（900 秒断线兜底关机）。

### 4.1 清理旧结果并后台启动全量
若远端已有同名残余文件，先确认是否需要清理后再启动：
```powershell
& $PY_LOCAL $SSH run 'rm -f /root/autodl-tmp/e2e_results/results_e2e_full250_v62.jsonl /root/autodl-tmp/e2e_results/results_e2e_full250_v62.jsonl.manifest.json /root/autodl-tmp/e2e_results/run_v62.log'
& $PY_LOCAL $SSH kick 'AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_e2e_v62.sh > /root/autodl-tmp/e2e_results/run_v62.log 2>&1'
```

### 4.2 分级监控进度
```powershell
& $PY_LOCAL $SSH run 'wc -l /root/autodl-tmp/e2e_results/results_e2e_full250_v62.jsonl 2>/dev/null; tail -n 15 /root/autodl-tmp/e2e_results/run_v62.log'
```
建议轮询节奏：`N < 200` 每 20～30 分钟查一次；`200 <= N < 235` 每 10 分钟查一次；`N >= 235` 每 3 分钟查一次，确保在 `E2E_V62_DONE` 后的 900 秒窗口内完成拉取。

### 4.3 拉回全量产物并本地完整性校验
```powershell
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/results_e2e_full250_v62.jsonl "$ROOT\tab_cloud\e2e_results\"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/results_e2e_full250_v62.jsonl.manifest.json "$ROOT\tab_cloud\e2e_results\"
& $PY_LOCAL $SSH get /root/autodl-tmp/e2e_results/run_v62.log "$ROOT\tab_cloud\e2e_results\"
```
本地校验要求：
1. `results_e2e_full250_v62.jsonl` 恰好 250 行且每行皆可 `json.loads`。
2. `results_e2e_full250_v62.jsonl.manifest.json` 存在且非空可读。
3. 严禁由运维 Agent 自行解读实验涨跌或修改评测表；由研发 Agent 运行 `offline_eval_audit.py` 出正式对比报告。

### 4.4 显式关机与回执
确认 3 个文件均已完整落盘后，立即主动关机停止计费：
```powershell
& $PY_LOCAL $SSH run 'shutdown -h now'
```
更新 `TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_v62.md` 后向用户汇报。

---

## 5. 中止与上报标准（满足任一条立即暂停并带回日志）

1. 预检未通过（无 GPU、`/root/autodl-tmp` 剩余 < 10 GB、ScanNet 场景数 != 115、核心文件缺失）。
2. 远端 `test_view_consensus.py` 未通过或脚本非 LF。
3. 运行日志出现 Python `Traceback`、`CUDA out of memory` 或连续 API 鉴权/配额失败。
4. 后台 `e2e_harness_eval.py` 进程消失且结果未达预期行数，或结果行数连续超过 15 分钟无增长且远端无活跃 Python 进程。
