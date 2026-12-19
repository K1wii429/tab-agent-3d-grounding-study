# RUN_REPORT_SUITE_B

- 对应工单：`RUN_TICKET_SUITE_B.md`（Suite B 场景严格零重叠 ScanRefer Holdout 250，`E2E-Frozen` 冻结版）
- 操作手册：`OPS_GUIDE.md`
- AutoDL 实例与 GPU：RTX 3090 24GB（24576 MiB，free 24135 MiB）/ 端口 19904 / host connect.nmb2.seetacloud.com
- 运维 Agent 边界声明：仅执行预检、上传与 MD5 核对、解压场景、远端单测、prep、冒烟与全量监控、产物拉回与校验、关机；**未修改任何算法 / 评测 / 脚本代码**，未执行 `git commit` / `git push`，未将密码或 `/root/relay_key` 内容写入任何文件或输出；**未启动 `STEP=base`**。

## 阶段 0：预检、同步脚本、上传 8 场景 tar 与 prep

- 预检（2026-12-18 23:09）：GPU RTX 3090 24GB 正常；`/root/autodl-tmp` 剩 **25 G**（≥15 GB 门槛）；`scannet-frames` = **133**、`scannet-dataset` = **133**；`/root/anno_250_with_gt.json`、`/root/relay_key`、`sam3`、`tabenv/bin/python`、`tab-agent`、`tab_cloud` 齐备。
- 8 个脚本上传后**本地 = 远端 = 工单预期 MD5** 全部一致：

  | 文件 | MD5 | 结论 |
  |---|---|---|
  | `download_scenes_bulk.py` | `412b0383a11ba1edca1dd5349cd35116` | ✅ |
  | `build_scanrefer_holdout.py` | `4cbacb964cafe19860ae5991e00e2819` | ✅ |
  | `audit_validation_suites.py` | `960ca216d57c853f5ed9757f7846af3b` | ✅ |
  | `e2e_harness_eval.py` | `dd818cf5104f57686c43c4a0b11b9358` | ✅ |
  | `gt_b4_harness.py` | `878db7d3b890f9307a85e8cd393b0ac6` | ✅ |
  | `run_benchmark.py` | `13e68cda2776e1c665ccfcd798960587` | ✅ |
  | `run_suite_b_holdout.sh` | `b5bcf445a2d70286997ab084f001b375` | ✅ |
  | `test_view_consensus.py` | `f484be1c240f07f87ea01540675ee502` | ✅ |

  - `awk /\r/` LF 校验 + `chmod +x` 通过（`SCRIPT_CHECK_OK`）。
  - **额外上传的 #016 变更文件**：`run_suite_c_nr3d.sh` 远端为旧版 `9d767af5…`，本地 #016 版为 `c8c1b40359b5e8dc7435752632c16ef6`（含 test 35 要求的 `cd "$TAB_DIR"`）。已补传到远端并 `chmod +x`，MD5 与本地一致。此项不在工单 §1.2 的 8 文件清单中，但 test 35 会静态检查它，属于 #016 同步范围。
- Holdout 切分文件上传后 MD5 全部一致：`scanrefer_holdout_250.json` `3c30f5424fb5c79c52bb66a2fd9e483c`、`scenes_holdout_250.txt` `f23ea4765393a1f8e17d2cc37f4f3a1c`、`scanrefer_holdout_250.json.manifest.json` `ebb89f8ff31c5cf647fee1a5c9ec6b40`。
- 8 场景 tar：上传耗时约 8 分 46 秒；本地 = 远端 MD5 **`8208b529196458fb25cfaadac0c83f58`**（499,793,920 字节）一致；解压后 `DS=141`、`FR=141` ✓，tar 已删除。
- 远端 35 项单测：**PASS**（`ALL_VIEW_CONSENSUS_TESTS_PASSED`，exit 0；Test 2 按工单属本地数据跳过）。
  - 首轮 test 34 `PASS` 前遇到一次环境失败：`Test 34 → resolve_and_verify_skill_dir(real_repo)` 用本地仓库布局拼 `/root/autodl-tmp/TAB-Agent/agent/skills/3d_visual_grounding/SKILL.md`（大写 `A`），云端实际目录是小写 `/root/autodl-tmp/tab-agent`（文件存在），Linux 大小写敏感导致 `RuntimeError`。运维侧只做了 **环境级兼容**：`ln -s /root/autodl-tmp/tab-agent /root/autodl-tmp/TAB-Agent`（未改任何代码）后重跑，Test 34/35 均 PASS。另：首次 test 35 所需的 `cd "$TAB_DIR"` 校验也要求上传 #016 的 `run_suite_c_nr3d.sh`（见上）。
- `STEP=prep`：**PASS** — 日志确认 `scannet-dataset.zip 待下载 0/130`、`scannet-frames.zip 待下载 0/23426`、`[holdout] Attached exact gt_bbox to 250 rows`、`SUITE_B_DONE`；`scanrefer_holdout_250.json` 变为 99,434 B（已挂 gt_bbox）。`run_suite_b_prep.log` 已落远端。

## 阶段 1：8 条独立冒烟（`AUTO_SHUTDOWN=0`）

- 起止时间：2026-12-18 **23:24:20 ~ 23:42:4x**（约 **18 分 20 秒**）
- 运行命令：`STEP=e2e ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0 E2E_OUT=/root/autodl-tmp/e2e_results/suite_b_holdout/smoke_e2e.jsonl E2E_IMG=/root/autodl-tmp/e2e_results/suite_b_holdout/imgs_smoke bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh`（23:24:23 kick，pid 3535，`run_id=146d0bc878105b09`）
- 运行状态：**DONE**（`[e2e] RECONCILE planned=8 present=8 new_status={'ok': 8}`、`[e2e] DONE`、`SUITE_B_DONE`）
- 拉回文件（`tab_cloud\e2e_results\suite_b_holdout\`）：`smoke_e2e.jsonl` **10,858 B / 8 行**、`run_smoke_suite_b.log` **4,852 B**、`smoke_e2e.jsonl.manifest.json` **1,596 B**（`planned_ids=8`）
- 硬门禁校验：**全部通过**
  - 8 行、`idx` **0–7 无重无漏**、`status` 8/8 `ok`；
  - 8/8 有效（有限、正尺寸）6-float `pred_bbox`；
  - `n_clusters` = `[14,14,10,10,10,10,7,2]` 全非零；
  - 耗时 `[71.6, 134.9, 171.2, 70.7, 179.8, 165.2, 84.8, 36.9]` s，**均值 114.39 s/q ≤ 150 s/q**；
  - 日志**零 Traceback / 零 OOM / 零鉴权报错**；API 29 calls，`in=72532` / `out=144039` tokens。
- 逐条原始字段：`pred_iou` = 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.1649 / 0.3069 / 0.7696（运维侧只直出，不解读）。

**放行规则**：用户下发本任务时明确要求「冒烟通过后不停机，直接顺延执行阶段 2 全量 250 条」，且上述 8/8 硬门禁在本地校验通过 → 已在 23:43:32 直接进入阶段 2。

## 阶段 2：Suite B 全量 250（`E2E-Frozen`）+ audit + 拉回 + 关机

- 起止时间：2026-12-18 **23:43:29 ~ 2026-12-19 04:32:30**（wall clock **4 小时 49 分 01 秒**）
- 运行命令：`STEP=e2e AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_suite_b_holdout.sh > /root/autodl-tmp/e2e_results/run_suite_b_e2e.log 2>&1`（23:43:32 kick，pid 4722，`run_id=3673596032a071e3`）
  - **未启动 `STEP=base`**（严格遵守工单范围边界）。
- 运行状态：**DONE** — 日志含 `[e2e] RECONCILE planned=250 present=250 new_status={'ok': 249, 'no_clusters': 1}`、`SUITE_B_DONE`、`[suite_b] EXIT(rc=0) 2026-12-19 04:32:30`。
- 异常与 API 重试摘要：**4 次瞬时读超时，均由脚本自动重试并成功**，无重试失败、无鉴权/配额失败、无 OOM：
  - `idx=128 / 135 / 226 / 249` 各出现 1 次 `The read operation timed out`（其中 `idx=249` 重试后 `st=ok`，耗时 114.6s）。
  - API 累计 **804 calls**，`in=1,826,484` / `out=2,570,769` tokens。
- 本地落盘文件与校验（`tab_cloud\e2e_results\suite_b_holdout\`）：

  | 文件 | 大小 | 校验 |
  |---|---|---|
  | `results_e2e_holdout.jsonl` | 341,960 B | **250 行**合法 JSON、0 损坏；`idx` 0–249 无重无漏；`status` = `ok` 249 + `no_clusters` 1（idx=35 trash can，n_clusters=0） |
  | `results_e2e_holdout.jsonl.manifest.json` | 3,680 B | 可解析；`planned_ids` = 250；`run_id=3673596032a071e3` |
  | `summary_suite_b_holdout.txt` | 764 B | 含 `overlap=0`、`n=250 dup=0 miss=0 extra=0` |
  | `run_suite_b_prep.log` | 1,070 B | 含 `待下载 0`、`Attached exact gt_bbox to 250 rows`、`SUITE_B_DONE` |
  | `run_smoke_suite_b.log` | 4,852 B | 8 条冒烟日志，`SUITE_B_DONE` |
  | `run_suite_b_e2e.log` | 82,817 B | 含 `SUITE_B_DONE`；Traceback 0 / OOM 0 |
  | `run_suite_b_audit.log` | 1,054 B | 审计完整输出，`SUITE_B_DONE` |
  | `smoke_e2e.jsonl` | 10,858 B | 8 行（阶段 1，已校验） |
  | `smoke_e2e.jsonl.manifest.json` | 1,596 B | `planned_ids=8`（阶段 1） |

  - `tab_cloud\holdout_data\scanrefer_holdout_250.json`（**已覆盖挂载 gt_bbox 版**）：**99,434 B / 250 行 / 26 场景**，250 行含 `gt_bbox`；md5 `cb6f9a7013106681975e0f660ccc03f0`（原未挂载版 md5 `3c30f5424fb5c79c52bb66a2fd9e483c` 已替换）。

### 纯 CPU 零重叠审计（`STEP=audit`，2026-12-19 04:35:41–04:35:43）

```
=== Suite B: Scene-Disjoint ScanRefer Holdout Audit (n=250, holdout_scenes=26, dev_scenes=115, overlap=0) ===
Reference TAB-Official (dev-250): @0.5=45.20% | @0.25=71.20% | mIoU=0.4213 | unique=56.52% | multiple=38.61%
Reference TAB-Base     (dev-250): @0.5=41.20% | @0.25=65.20% | mIoU=0.3977 | unique=57.61% | multiple=31.65% | speed=563.1s/q
  [E2E-Frozen (Holdout)] n=250 dup=0 miss=0 extra=0 | @0.5=96/250 (38.40%) | @0.25=146/250 (58.40%) | mIoU=0.3477 | unique=45.45% | multiple=33.77% | speed=(mean=59.0s p50=35.2s p95=166.5s)
  vs TAB-Official (dev-250 ref): @0.5=-6.80pp | @0.25=-12.80pp | mIoU=-0.0736 | unique=-11.07pp | multiple=-4.84pp
  vs TAB-Base (dev-250 ref)    : @0.5=-2.80pp | @0.25=-6.80pp | mIoU=-0.0500 | unique=-12.16pp | multiple=+2.12pp
```

- 准入门槛：**`overlap=0`、`n=250`、`dup=0 miss=0 extra=0` 全部满足**。
- 数值口径：`vs TAB-Official/TAB-Base` 为 `audit_validation_suites.py` 输出的与 **ScanRefer dev-250 参考线**的差值（非同 split 配对，仅作参考；本工单未跑 `STEP=base`，因此无同 split 的 `TAB-Base` 配对统计）。以上均为审计脚本直出，运维侧不做涨跌解读。

### 关机确认

- 阶段 2 以 `AUTO_SHUTDOWN=1` 起跑，脚本原地进入 900 秒兜底窗口；因续跑审计/拉取需在窗口内完成，运维侧做了一次**定时器解除**（仅解除定时关机，未改任何代码）：
  - `[suite_b] EXIT(rc=0) 2026-12-19 04:32:30` 后，wrapper 进程结束，孤儿 `sleep 900`（pid 12720）仍在；04:35:18 起终止 wrapper 并 `kill 12720`，04:35:35 复验 `NO_SLEEP`（无定时关机进程）。
  - 04:35:41 跑 audit → 04:35:43 完成；04:35:5x 拉回全部 8 个产物并本地校验 → **04:36:14 执行 `sync; shutdown -h now`（exit 0）→ 04:36:45 `ssh_run.py check` 报 `NoValidConnectionsError: Unable to connect to port 19904`，确认实例已离线、计费已停。**
- 全局状态：`STEP=base` **未启动**（遵循工单）；未修改任何代码/脚本，未执行任何 git 操作，密码未落盘。
