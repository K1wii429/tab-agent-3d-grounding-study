# AutoDL 云端运维操作手册（OPS_GUIDE — DSH 专员版）

本手册面向三 Agent 工作流（见同目录 `WORKFLOW_3AGENT.md`）中的「云端运维专员 DSH」。Antigravity 负责定方案、验收 Codex 编写的代码并生成工单与可复制话术；DSH 在收到用户转发的话术后，按工单通过本地工作区磁盘执行 AutoDL 上传、定时监控、拉回校验与停机收尾。

---

## 1. 职责边界与禁令（DSH 必须严格遵守）

1. **云端运维 Agent 只做 6 件事**：
   - 预检 AutoDL 环境、GPU、磁盘与数据盘就绪状态
   - 上传工单（`RUN_TICKET_vXX.md`）指定的文件清单
   - 执行远端单元测试与冒烟测试
   - 后台启动并持续监控全量实验
   - 拉回完整结果文件、manifest 与运行日志，并做本地完整性校验
   - 确认关闭 AutoDL 实例并按模板填写回执（`RUN_REPORT_vXX.md`）
2. **严格禁令**：
   - **严禁**修改任何算法、评测或脚本文件（包括 `e2e_harness_eval.py`、`gt_b4_harness.py`、`offline_eval_audit.py`、`test_view_consensus.py`、`run_e2e_*.sh`、`paper/*`）。
   - **严禁**执行 `git commit` 或 `git push`。
   - **严禁**把 SSH 密码、Token 或 `/root/relay_key` 内容写入磁盘文件、报告或终端输出。
   - **严禁**在未经用户或工单明确授权时跳过两段式门禁，也不要在收到错误后自行“热修代码”。
   - 遇任何报错、单测失败、冒烟异常或进程卡死：立即拉回远端日志，填写 `RUN_REPORT_vXX.md` 中的异常段落，如实汇报并停止，交回用户与研发 Agent 处理。

---

## 2. 本地工作区与工具路径

- **工作区根目录**：`d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity`
- **项目仓库根目录**：`d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project`
- **本地 Python 环境**：`C:\Users\K1wii\Work\tabenv\Scripts\python.exe`
- **云端运维 CLI**：`TAB-3D-Grounding-Project\tab_cloud\ssh_run.py`
  - `check`：一键预检 GPU、磁盘、核心文件与 ScanNet 场景数量
  - `put <本地路径> <远端路径>`：上传单文件或递归上传目录
  - `get <远端文件> <本地路径>`：下载单文件到本地
  - `run "<远程命令>" [超时秒数]`：同步执行并等待退出码
  - `kick "<远程命令>"`：通过 `nohup bash -c ...` 后台启动长任务并立即返回
  - `log <远端日志> [行数]`：查看远端日志尾部
- **本地结果目录**：`TAB-3D-Grounding-Project\tab_cloud\e2e_results\`
- **运维工单与回执目录**：`TAB-3D-Grounding-Project\tab_cloud\ops\`

---

## 3. 凭据与 Windows PowerShell 5.1 避坑规则

1. **凭据仅放当前命令会话内存变量**：
   每次执行命令时用单引号设置环境变量（避免 PowerShell 展开 `$`、`%`、`@`、`=` 等特殊字符），不要落盘、不要 `echo` 密码：
   ```powershell
   $env:TAB_SSH_HOST = 'connect.nmb2.seetacloud.com'
   $env:TAB_SSH_PORT = '<用户提供的端口>'
   $env:TAB_SSH_USER = 'root'
   $env:TAB_SSH_PASSWORD = '<用户提供的单引号密码>'
   ```
   `ssh_run.py` 会自动把主机名解析为 IPv4（避免 Windows 下 IPv6 连接卡顿）。
2. **PowerShell 5.1 语法限制**：
   - 使用 `;` 串接命令并检查 `$LASTEXITCODE`，不要使用 `&&` 或 `||`。
   - 调用 `ssh_run.py run '...'` 或 `kick '...'` 时，内部命令**避免使用双引号 `"`**（PowerShell 5.1 会剥离传参中的内层双引号导致参数裂解）。
   - **禁止**通过管道向 `& { ... python - }` 喂 stdin（会导致进程挂起）。
3. **远端脚本与 PYTHONPATH 规范**：
   - 每个上传的 `.sh` 脚本必须确认是纯 LF 换行并执行 `chmod +x`。
   - 远端运行 `test_view_consensus.py` 时，必须带 `PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud`（云端目录为小写 `tab-agent`）。

---

## 4. AutoDL 标准环境路径

| 组件 | 远端标准路径 | 预期标准 |
|---|---|---|
| Python 环境 | `/root/autodl-tmp/tabenv/bin/python` | 存在且可执行 |
| 主框架代码 | `/root/autodl-tmp/tab-agent` | 存在 |
| 评测脚本目录 | `/root/autodl-tmp/tab_cloud` | 存在 |
| 结果输出目录 | `/root/autodl-tmp/e2e_results` | 可写 |
| SAM3 模型 | `/root/autodl-tmp/models/sam3` | 存在 |
| 标注文件 | `/root/anno_250_with_gt.json` | 存在 |
| API Key 文件 | `/root/relay_key` | 存在（严禁读取或回显明文） |
| ScanNet RGB-D 帧 | `/root/autodl-tmp/scannet-frames` | 115 个场景子目录 |
| ScanNet 元数据 | `/root/autodl-tmp/scannet-dataset` | 115 个场景子目录 |

---

## 5. 两段式标准作业流程（Two-Stage Gate SOP）

### 阶段 0：环境预检与代码同步
1. 设置好会话级 `TAB_SSH_*` 环境变量后运行：
   `C:\Users\K1wii\Work\tabenv\Scripts\python.exe "d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\tab_cloud\ssh_run.py" check`
2. 若新开卡数据盘仍在后台拷贝导致场景数不足 115，先等待拷贝完成再重试 `check`；若 GPU 缺失、`/root/autodl-tmp` 剩余空间低于 10 GB 或核心文件缺失，立刻停下并报告用户。
3. 按 `RUN_TICKET_vXX.md` 的文件清单逐一 `put` 到远端。
4. 按工单执行 LF 与 `chmod +x` 检查。
5. 按工单执行远端单元测试，必须全部通过（exit 0 且输出通过标记）。

### 阶段 1：小规模冒烟测试（默认 `AUTO_SHUTDOWN=0`）
1. 按工单清理旧冒烟文件并用 `ssh_run.py kick` 启动阶段 1 冒烟命令。
2. 用等待/定时轮询进度（切勿用 shell `sleep` 阻塞），直到日志出现完成标记（如 `E2E_VXX_DONE`）或进程退出。
3. 使用 `ssh_run.py get` 把冒烟 `.jsonl` 与 `.log` 拉回 `TAB-3D-Grounding-Project\tab_cloud\e2e_results\`。
4. 本地校验冒烟 `.jsonl` 行数与 JSON 解析完整、日志无 Python Traceback / OOM。
5. 按下文模板填写 `RUN_REPORT_vXX.md` 的「阶段 1」部分，**停下来向用户汇报阶段 1 已落盘**，等待用户切回研发 Agent 复核并给出放行指令后再启动阶段 2。

### 阶段 2：全量 250 条评测与停机收尾（仅在用户确认放行后执行）
1. 确认环境仍在线后，按工单用 `ssh_run.py kick` 启动全量命令（带 `AUTO_SHUTDOWN=1`，脚本内设 900 秒退避关机兜底）。
2. 分级监控进度（使用定时通知，禁止死循环高频轮询或 shell `sleep`）：
   - 完成条数 `N < 200`：每 20～30 分钟查看一次行数与日志尾部
   - `200 <= N < 235`：每 10 分钟查看一次
   - `N >= 235`：每 3 分钟查看一次，确保在脚本退出后 900 秒兜底窗口内立即拉取文件
3. 观察到完成标记（如 `E2E_VXX_DONE`）且 `.jsonl` 达到 250 行后，立即用 `ssh_run.py get` 拉回：
   - 全量结果 `.jsonl`
   - `.jsonl.manifest.json`
   - 全量运行 `.log`
4. 本地用 Python 校验 `.jsonl` 恰好 250 条合法 JSON、无空行损坏，且 `.manifest.json` 非空可读。
5. 确认文件全部拉回且校验通过后，立即执行远端显式关机以节省计费：
   `ssh_run.py run 'shutdown -h now'`
   随后验证 SSH 连接已断开或关机命令已执行，避免空烧卡。
6. 补全 `RUN_REPORT_vXX.md` 并向用户汇报：本地落盘路径、行数与字节数、耗时、异常重试次数、是否已确认关机。

---

## 6. 运维回执标准模板（`RUN_REPORT_vXX.md`）

每次执行工单时，请在 `TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_vXX.md` 按以下格式记录：

```markdown
# RUN_REPORT_vXX

- 对应工单：RUN_TICKET_vXX.md
- AutoDL 实例与 GPU：<如 RTX 3080 Ti 12GB / 端口>
- 预检状态：<115/115 场景、磁盘剩余、核心文件是否齐备>
- 远端单测结果：<通过项数 / 退出码>

## 阶段 1：冒烟测试
- 起止时间：<YYYY-MM-DD HH:MM ~ HH:MM>
- 运行状态：<DONE / FAILED / ABORTED>
- 本地落盘文件与校验：<文件路径、行数、字节数、是否有 Traceback>
- 异常与 API 重试摘要：<无 / 具体报错片段>

## 阶段 2：全量评测
- 起止时间：<YYYY-MM-DD HH:MM ~ HH:MM>
- 运行状态：<DONE / FAILED / ABORTED>
- 本地落盘文件与校验：
  - 结果 JSONL：<路径 / 行数 / 字节数>
  - Manifest：<路径 / 字节数>
  - 运行日志：<路径 / 字节数>
- 异常与 API 重试摘要：<无 / 具体报错片段>
- 关机确认：<是（shutdown -h now 已执行，连接已断开）/ 否（说明原因）>
```
