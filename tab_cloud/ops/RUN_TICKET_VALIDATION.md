# RUN_TICKET_VALIDATION — 顶会三套件验证云端执行工单

- **目标版本**：`E2E-Frozen`（`E2E-v6.3` + 零额外调用开销 `alt_fp_path`，禁用 `--dual_view_always`）
- **门禁模式**：两段式（阶段 0 预检与 35 项单测 -> 阶段 1 各套件 8 条冒烟 `AUTO_SHUTDOWN=0` -> 研发 Agent 复核放行 -> 阶段 2 全量执行 `AUTO_SHUTDOWN=1`）
- **运维手册**：`TAB-3D-Grounding-Project\tab_cloud\ops\OPS_GUIDE.md`
- **方案规格**：`TAB-3D-Grounding-Project\tab_cloud\ops\TOP_VENUE_VALIDATION_PLAN.md`
- **回执输出**：分别写入 `RUN_REPORT_SUITE_A.md`、`RUN_REPORT_SUITE_B.md`、`RUN_REPORT_SUITE_C.md`

---

## 1. 本地基准变量（PowerShell 5.1）

```powershell
$PY_LOCAL = 'C:\Users\K1wii\Work\tabenv\Scripts\python.exe'
$ROOT = 'd:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project'
$SSH = "$ROOT\tab_cloud\ssh_run.py"

$env:TAB_SSH_HOST = 'connect.nmb2.seetacloud.com'
$env:TAB_SSH_PORT = '<填入用户提供的端口>'
$env:TAB_SSH_USER = 'root'
$env:TAB_SSH_PASSWORD = '<填入用户提供的单引号密码>'
```

---

## 2. 阶段 0：预检、上传与远端 35 项单测

### 2.1 预检 AutoDL 环境
```powershell
& $PY_LOCAL $SSH check
```
准入门槛：GPU 正常识别、`/root/autodl-tmp` 剩余空间 >= 10 GB（若同时跑 Suite B/C 下载新场景，建议预留 >= 15 GB）、`scannet-frames=115`、`scannet-dataset=115`、核心模型与标注文件齐全。

### 2.2 上传 11 个核心文件到 `/root/autodl-tmp/tab_cloud`
```powershell
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\gt_b4_harness.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\e2e_harness_eval.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\ablate_matched_pool.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\ablate_clustering_frontend.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\build_scanrefer_holdout.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\audit_validation_suites.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\test_view_consensus.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_benchmark.py" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_suite_a_ablation.sh" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_suite_b_holdout.sh" /root/autodl-tmp/tab_cloud
& $PY_LOCAL $SSH put "$ROOT\tab_cloud\run_suite_c_nr3d.sh" /root/autodl-tmp/tab_cloud
```
（如本地已有 `tab_cloud\data_nr3d\nr3d_val_250_refined.json`，确认远端 `/root/autodl-tmp/tab_cloud/data_nr3d/nr3d_val_250_refined.json` 已就位，否则一并上传。）

预期 MD5（上传后务必逐一核对完全一致）：
- `gt_b4_harness.py`：`878db7d3b890f9307a85e8cd393b0ac6`
- `e2e_harness_eval.py`：`dd818cf5104f57686c43c4a0b11b9358`
- `ablate_matched_pool.py`：`6dee894d1676a9a8a7cb7107da27a0d1`
- `ablate_clustering_frontend.py`：`407320bfba75cedc7273ae1c34e6606e`
- `build_scanrefer_holdout.py`：`4cbacb964cafe19860ae5991e00e2819`
- `audit_validation_suites.py`：`960ca216d57c853f5ed9757f7846af3b`
- `test_view_consensus.py`：`f484be1c240f07f87ea01540675ee502`
- `run_benchmark.py`：`13e68cda2776e1c665ccfcd798960587`
- `run_suite_a_ablation.sh`：`ab0a1c9aa625f026439c91451be7bd0e`
- `run_suite_b_holdout.sh`：`b5bcf445a2d70286997ab084f001b375`
- `run_suite_c_nr3d.sh`：`c8c1b40359b5e8dc7435752632c16ef6`

### 2.3 校验脚本 LF 换行、可执行权限与 MD5
```powershell
& $PY_LOCAL $SSH run 'chmod +x /root/autodl-tmp/tab_cloud/run_suite_*.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_suite_a_ablation.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_suite_c_nr3d.sh && awk ''/\r/{exit 1}'' /root/autodl-tmp/tab_cloud/run_benchmark.py && md5sum /root/autodl-tmp/tab_cloud/gt_b4_harness.py /root/autodl-tmp/tab_cloud/e2e_harness_eval.py /root/autodl-tmp/tab_cloud/ablate_matched_pool.py /root/autodl-tmp/tab_cloud/ablate_clustering_frontend.py /root/autodl-tmp/tab_cloud/build_scanrefer_holdout.py /root/autodl-tmp/tab_cloud/audit_validation_suites.py /root/autodl-tmp/tab_cloud/test_view_consensus.py /root/autodl-tmp/tab_cloud/run_benchmark.py /root/autodl-tmp/tab_cloud/run_suite_*.sh && echo LF_OK'
```

### 2.4 远端单元测试（35 项）
```powershell
& $PY_LOCAL $SSH run 'PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud /root/autodl-tmp/tabenv/bin/python -u /root/autodl-tmp/tab_cloud/test_view_consensus.py' 300
```
准入门槛：输出 `ALL_VIEW_CONSENSUS_TESTS_PASSED` 且退出码为 0（云端跳过 Test 2 属正常）。

---

## 3. Suite A：同池 2×2 与同掩码聚类消融（优先执行）

### 3.1 阶段 1：8 条独立冒烟（`AUTO_SHUTDOWN=0`，隔离至 `smoke_a` 目录）
```powershell
& $PY_LOCAL $SSH run 'rm -rf /root/autodl-tmp/e2e_results/smoke_suite_a /root/autodl-tmp/e2e_results/smoke_pool_a'
& $PY_LOCAL $SSH kick 'STEP=all ARM=all ONLY_IDX=7,11,88,90,111,130,143,227 AUTO_SHUTDOWN=0 OUT_DIR=/root/autodl-tmp/e2e_results/smoke_suite_a POOL_DIR=/root/autodl-tmp/e2e_results/smoke_pool_a bash /root/autodl-tmp/tab_cloud/run_suite_a_ablation.sh > /root/autodl-tmp/e2e_results/run_smoke_suite_a.log 2>&1'
```
监控至 `SUITE_A_DONE` 后拉回 `summary_suite_a_ablation.txt`、`clustering_aabb_vs_vc.jsonl`、`results_*.jsonl` 与 `run_smoke_suite_a.log`，交研发 Agent 复核放行。

### 3.2 阶段 2：Suite A 全量（推荐先跑 GPU 部分 `pool` + `cluster`，约 35–45 分钟，跑完可关机再由 CPU 跑 `backend`）
1. **GPU 阶段（导出冻结池 + 掩码聚类消融）**：
```powershell
& $PY_LOCAL $SSH kick 'STEP=pool AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_suite_a_ablation.sh > /root/autodl-tmp/e2e_results/run_suite_a_pool.log 2>&1'
```
待日志出现 `SUITE_A_DONE` 后紧接着跑 `cluster`（开启 `AUTO_SHUTDOWN=1`）：
```powershell
& $PY_LOCAL $SSH kick 'STEP=cluster AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_suite_a_ablation.sh > /root/autodl-tmp/e2e_results/run_suite_a_cluster.log 2>&1'
```
2. **零 GPU 后端 4 臂阶段（无卡/仅 CPU 环境即可执行）**：
```powershell
& $PY_LOCAL $SSH kick 'STEP=backend ARM=all AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_suite_a_ablation.sh > /root/autodl-tmp/e2e_results/run_suite_a_backend.log 2>&1'
```
3. **审计汇总**：
```powershell
& $PY_LOCAL $SSH run 'STEP=audit AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_suite_a_ablation.sh' 120
```
拉回产物：`/root/autodl-tmp/e2e_results/suite_a_ablation/` 下 `results_*.jsonl`、`clustering_aabb_vs_vc.jsonl`、`summary_suite_a_ablation.txt` 与对应 `.log`。

---

## 4. Suite B：场景隔离 ScanRefer Holdout 250（冻结零调参）

### 4.1 数据准备（下载 Holdout 缺失场景 + 挂载精确 GT + 校验零重叠）
```powershell
& $PY_LOCAL $SSH run 'STEP=prep AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh > /root/autodl-tmp/e2e_results/run_suite_b_prep.log 2>&1' 1800
```
检查日志确认 `overlap=0` 且 `Attached exact gt_bbox to 250 rows`。

### 4.2 阶段 1：8 条 Holdout 冒烟（`AUTO_SHUTDOWN=0`）
```powershell
& $PY_LOCAL $SSH kick 'STEP=e2e ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0 E2E_OUT=/root/autodl-tmp/e2e_results/suite_b_holdout/smoke_e2e.jsonl E2E_IMG=/root/autodl-tmp/e2e_results/suite_b_holdout/imgs_smoke bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh > /root/autodl-tmp/e2e_results/run_smoke_suite_b.log 2>&1'
```
校验 8 行无报错并经研发 Agent 复核后放行全量；若跑 `STEP=base` 冒烟（`ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0`），硬门禁必须满足：日志中零出现 `Found 0 skills` / `No skills found`，8/8 条输出有效正体积三维框（`|c|<=30, 0<d<=25`），零越界伪框，否则立即中止。

### 4.3 阶段 2：Holdout 全量 250（先 `e2e`，后同配 `base`，再 `audit`）
```powershell
& $PY_LOCAL $SSH kick 'STEP=e2e AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh > /root/autodl-tmp/e2e_results/run_suite_b_e2e.log 2>&1'
```
完成后执行同配 `TAB-Base` 与统计审计：
```powershell
& $PY_LOCAL $SSH kick 'STEP=base AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh > /root/autodl-tmp/e2e_results/run_suite_b_base.log 2>&1'
& $PY_LOCAL $SSH run 'STEP=audit AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh' 120
```
拉回产物：`results_e2e_holdout.jsonl`、`tab_base/results.jsonl`、`summary_suite_b_holdout.txt` 及 `.manifest.json`。

---

## 5. Suite C：Nr3D 完整 250 跨库零调参（补齐 18 个场景）

### 5.1 数据准备（补齐缺失 18 场景 -> 完整 250 条 GT）
```powershell
& $PY_LOCAL $SSH run 'STEP=prep AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_suite_c_nr3d.sh > /root/autodl-tmp/e2e_results/run_suite_c_prep.log 2>&1' 1800
```
检查日志确认 `[prepare_nr3d] 输出 250/250 条`。

### 5.2 阶段 1：8 条 Nr3D 冒烟（`AUTO_SHUTDOWN=0`）
```powershell
& $PY_LOCAL $SSH kick 'STEP=e2e ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0 E2E_OUT=/root/autodl-tmp/e2e_results/suite_c_nr3d/smoke_e2e.jsonl E2E_IMG=/root/autodl-tmp/e2e_results/suite_c_nr3d/imgs_smoke bash /root/autodl-tmp/tab_cloud/run_suite_c_nr3d.sh > /root/autodl-tmp/e2e_results/run_smoke_suite_c.log 2>&1'
```
如运行 `STEP=base` 冒烟，硬门禁必须满足：日志中零出现 `Found 0 skills` / `No skills found`，8/8 条有效正体积三维框（`|c|<=30, 0<d<=25`），零越界伪框，否则立即中止。

### 5.3 阶段 2：Nr3D 全量 250（先 `e2e`，后 `base`，再双口径 `audit`）
```powershell
& $PY_LOCAL $SSH kick 'STEP=e2e AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_suite_c_nr3d.sh > /root/autodl-tmp/e2e_results/run_suite_c_e2e.log 2>&1'
& $PY_LOCAL $SSH kick 'STEP=base AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_suite_c_nr3d.sh > /root/autodl-tmp/e2e_results/run_suite_c_base.log 2>&1'
& $PY_LOCAL $SSH run 'STEP=audit AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_suite_c_nr3d.sh' 120
```
拉回产物：`results_e2e_nr3d.jsonl`、`tab_base/results.jsonl`、`summary_suite_c_nr3d.txt` 及 `.manifest.json`。

---

## 6. 关机与中止红线
1. 每次阶段 2 拉回并校验本地行数与 JSON 完整后，立即执行 `& $PY_LOCAL $SSH run 'sync; shutdown -h now'` 并复验 SSH 断开。
2. 遇到任意单测失败、MD5/LF 异常、Traceback、OOM、`audit_validation_suites.py` 报场景重叠，或 `STEP=base` 冒烟出现 `Found 0 skills` / `No skills found` / 非法或越界 `pred_bbox`（`|c|>30` 或 `d<=0` 或 `d>25`），立即停机带回日志交研发 Agent 处理。
