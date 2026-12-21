# 三 Agent 协作工作流（Antigravity 主控 + Codex 评审与开发 + DSH 云端运维）

本手册定义本项目的标准三 Agent 协作协议。用户在 Antigravity 主界面发起并把关决策，Antigravity 在后台通过 `invoke_codex.py` 唤起 Codex 完成方案评审与主要代码开发，最后生成标准话术由用户复制给 DSH 执行 AutoDL 上传与定时监控。

## 1. 角色分工与绝对边界

| Agent | 核心定位 | 负责内容 | 绝对禁令 |
|---|---|---|---|
| **Antigravity**（主界面） | 架构师、总调度、验收官 | 制定研究与实验方案（`PLAN_<id>.md`）；后台唤起 Codex 评审方案；根据评审意见定稿并生成精确任务单（`CODEX_TASK_<id>.md`）；后台唤起 Codex 编码；独立验收代码、单测、LF 换行、数据审计与论文核验；生成云端工单（`RUN_TICKET_<id>.md`）及可直接复制给 DSH 的话术；汇报强制对照 `TAB-Official` 与 `TAB-Base`；经用户确认后执行 `git commit` 与 `git push` | 禁止未经用户确认提交推送；禁止跳过验收直接放行 Codex 代码上云；禁止把 SSH 密码写入任何文件 |
| **Codex**（后台执行） | 方案评审 + 主力开发 | 评审模式（`read-only`）：对照仓库源码评审 `PLAN_<id>.md`，输出 `CODEX_REVIEW_<id>.md`；开发模式（`workspace-write`）：严格按 `CODEX_TASK_<id>.md` 编写与修改代码、程序、脚本、单元测试及图表/文档，输出 `CODEX_REPORT_<id>.md`（修改清单、验证结果、风险与阻塞项） | 禁止执行 `git commit` / `git push`；禁止连接 AutoDL 或读取 SSH 凭据；禁止修改冻结的原始实验结果与任务单范围外文件；同一检查或命令失败两次必须立即停止并汇报 |
| **DSH**（用户转达） | AutoDL 云端运维专员 | 严格按 `OPS_GUIDE.md` 与 `RUN_TICKET_<id>.md` 执行预检、上传代码并校验 MD5、远端单测、冒烟与全量运行定时监控、产物拉回与本地完整性校验、显式关机停费、填写 `RUN_REPORT_<id>.md` 并向用户汇报进度与结果 | 禁止修改任何算法/评测/脚本/论文代码；禁止执行 `git commit` / `git push`；禁止热修报错；禁止落盘或回显 SSH 密码及 `/root/relay_key` |
| **用户** | 决策闸门与消息中继 | 留在 Antigravity 主界面拍板方向、算力预算与 Git 提交；复制 Antigravity 给出的 DSH 话术（并附 AutoDL 连接信息）发送给 DSH；DSH 跑完后通知 Antigravity 验收 | 无 |

## 2. 六阶段标准状态机

```
[Stage 1: 定方案]  Antigravity 编写 tab_cloud/ops/codex_tasks/PLAN_<id>.md
        |
        v
[Stage 2: 审方案]  Antigravity 后台调用 invoke_codex.py --mode review (read-only)
                   Codex 产出 CODEX_REVIEW_<id>.md
        |
        v
[Stage 3: 定任务单] Antigravity 吸收反馈修改方案，向用户确认关键决策（如需），
                   生成精确的 CODEX_TASK_<id>.md（含文件边界与验收标准）
        |
        v
[Stage 4: 主开发]  Antigravity 后台调用 invoke_codex.py --mode build (workspace-write)
                   Codex 完成代码/程序/脚本/单测，产出 CODEX_REPORT_<id>.md
        |
        v
[Stage 5: 研发验收与派单] Antigravity 独立复核 git diff、运行单测/LF/MD5 检查，
                   生成 RUN_TICKET_<id>.md 并把「DSH 可复制话术」交给用户
        |
        v
[Stage 6: 云端运维与最终验收] 用户复制话术给 DSH -> DSH 上传、监控、拉回、关机并填 RUN_REPORT_<id>.md
                   -> 用户告知 Antigravity 验收 -> Antigravity 跑 offline_eval_audit.py / audit_validation_suites.py
                   -> 强制对照 TAB-Official 与 TAB-Base -> 列出文件清单待用户确认后提交 [#NNN YYYY-MM-DD HH:MM]
```

对于纯本地任务（无需上 AutoDL 跑卡，例如纯 CPU 审计、重构或论文修改），流程在 Stage 5 验收后直接进入最终汇报与待确认提交，跳过 Stage 6 的 DSH 环节。

## 3. 文件命名与目录约定

- 方案、评审、任务单与开发回执统一放在 `tab_cloud/ops/codex_tasks/`：
  - `PLAN_<id>.md`：Antigravity 初始方案
  - `CODEX_REVIEW_<id>.md`：Codex 方案评审反馈（`read-only` 产出）
  - `CODEX_TASK_<id>.md`：Antigravity 定稿后的精确开发任务单（写明允许修改的文件白名单、禁止改动范围、单测与验收门槛）
  - `CODEX_REPORT_<id>.md`：Codex 开发执行回执（另自动生成 `CODEX_REPORT_<id>.md.run.log` 完整日志）
- 云端运维工单与回执统一放在 `tab_cloud/ops/`：
  - `RUN_TICKET_<id>.md`：Antigravity 验收代码后生成的 AutoDL 上传与运行工单（含脚本 MD5、命令与门禁）
  - `RUN_REPORT_<id>.md`：DSH 填写的运维执行回执

## 4. 后台唤起 Codex 的标准命令

本地 Codex CLI 通过 `tab_cloud/ops/invoke_codex.py` 动态解析桌面版内置 `codex.exe`（通过 `Get-AppxPackage OpenAI.Codex` 自动定位，避免升级后路径失效），并以 stdin 传参规避 Windows PowerShell 5.1 引号裂解：

```powershell
# Stage 2：后台只读评审方案
& 'C:\Users\K1wii\Work\tabenv\Scripts\python.exe' "TAB-3D-Grounding-Project\tab_cloud\ops\invoke_codex.py" `
  --mode review `
  --task "TAB-3D-Grounding-Project\tab_cloud\ops\codex_tasks\PLAN_<id>.md" `
  --out "TAB-3D-Grounding-Project\tab_cloud\ops\codex_tasks\CODEX_REVIEW_<id>.md"

# Stage 4：后台开发实现代码与脚本
& 'C:\Users\K1wii\Work\tabenv\Scripts\python.exe' "TAB-3D-Grounding-Project\tab_cloud\ops\invoke_codex.py" `
  --mode build `
  --task "TAB-3D-Grounding-Project\tab_cloud\ops\codex_tasks\CODEX_TASK_<id>.md" `
  --out "TAB-3D-Grounding-Project\tab_cloud\ops\codex_tasks\CODEX_REPORT_<id>.md"
```

可追加 `--dry-run` 仅检查解析到的 `codex.exe` 路径与完整命令。默认使用 `--model gpt-6.3-astra` 与 `--reasoning-effort high`，也可通过这两个参数按需覆盖。

## 5. 验收闸门清单

1. **Stage 5（Antigravity 验收 Codex）**：
   - 检查 `git status` 与 `git diff`，确认无越界改动、无硬编码密钥、无损坏冻结结果文件。
   - 独立重跑本地单元测试并核查所有 `.sh` 脚本为纯 LF 换行。
   - 涉及云端上行的文件逐项计算并写入 MD5 至 `RUN_TICKET_<id>.md`。
2. **Stage 6（Antigravity 验收 DSH）**：
   - 检查 `RUN_REPORT_<id>.md` 的阶段结果、MD5 校验、行数/完整性、异常重试日志与明确关机停费证据。
   - 独立重算指标（`offline_eval_audit.py` / `audit_validation_suites.py`），逐项对照 `TAB-Official` 与 `TAB-Base`。
   - 确认无敏感文件（如密码、`/root/relay_key`、原始 `ScanRefer_filtered_val.json`）进入待提交清单，并向用户确认后按 `[#NNN YYYY-MM-DD HH:MM]` 规范提交。

## 6. 给 DSH 的标准可复制话术模板

Antigravity 在 Stage 5 验收通过后，会按下列模板填入真实路径、工单号与门禁，供用户直接复制给 DSH：

```text
请作为云端运维专员（DSH）执行工单 RUN_TICKET_<id>.md，严格遵守工作区操作手册：
d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\tab_cloud\ops\OPS_GUIDE.md
与本次工单：
d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\tab_cloud\ops\RUN_TICKET_<id>.md

AutoDL 连接信息：
- host: <用户填写>
- port: <用户填写>
- user: root
- password: '<用户填写单引号密码，勿写入任何文件或日志>'

执行边界（必须遵守）：
1. 只负责预检、按清单上传并核对 MD5、运行远端单测、启动并定时监控实验进度、拉回全部结果/manifest/日志并做本地完整性校验、完成后立即确认关机停费、填写 RUN_REPORT_<id>.md 并汇报给我。
2. 严禁修改任何算法/评测/脚本/论文代码，严禁热修报错，严禁执行 git commit 或 git push。
3. 遇任何报错、单测失败或冒烟门禁未过，立即停止并原样拉回日志交回我和主控验收。
4. 定时汇报频率：<按工单填写，如冒烟完成后立刻汇报 / 全量按 N<200 每 20-30 分钟、200-235 每 10 分钟、>=235 每 3 分钟巡检>。
```
