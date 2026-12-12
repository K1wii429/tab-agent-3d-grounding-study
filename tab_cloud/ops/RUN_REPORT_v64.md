# RUN_REPORT_v64

- 对应工单：RUN_TICKET_v64.md（E2E-v6.4，两段式门禁）
- AutoDL 实例与 GPU：RTX 3090 24GB（24576 MiB，执行时 free 24135 MiB）/ 端口 19904 / host connect.nmb2.seetacloud.com
- 运维 Agent 边界声明：本次仅执行预检、上传与 MD5 核对、远端单测、冒烟启动与监控、产物拉回与本地校验；未修改任何算法 / 评测 / 脚本代码，未执行 `git commit` / `git push`，未将密码或 `/root/relay_key` 内容写入任何文件或输出。
- 预检状态（2026-12-11 10:40）：
  - GPU：RTX 3090 24GB 识别正常，free 24135 MiB
  - `/root/autodl-tmp`：50G 总容量，已用 25G，剩余 **26G**（≥ 10 GB 门槛）
  - `scannet-frames` = **115**，`scannet-dataset` = **115**
  - 4 个核心文件齐备：`/root/autodl-tmp/tabenv/bin/python`（venv，Python 3.10.8，torch 2.4.1+cu121）、`/root/autodl-tmp/models/sam3`、`/root/anno_250_with_gt.json`、`/root/relay_key`
  - 备注：v6.3 收尾关机后由用户重新开机，本次预检一次通过（无数据盘拷贝等待）
- 上传与 MD5 核对：5 个文件全部上传至 `/root/autodl-tmp/tab_cloud`，**本地与远端 MD5 逐一比对 5/5 全部命中工单预期**：

  | 文件 | 预期 MD5（工单） | 本地 | 远端 | 结论 |
  |---|---|---|---|---|
  | `e2e_harness_eval.py` | `d7445e7b487d1918e395854b69fac61e` | 同 | 同 | ✅ |
  | `gt_b4_harness.py` | `0c5753bfae0f56e477961712fccc2428` | 同 | 同 | ✅ |
  | `offline_eval_audit.py` | `68e196ed0cff6d3e1ff2660aebc2c9fe` | 同 | 同 | ✅ |
  | `test_view_consensus.py` | `e88b4eefe3785a8d6505e4c3a4603778` | 同 | 同 | ✅ |
  | `run_e2e_v64.sh` | `7cf274a518d5a8371c388356eec60124` | 同 | 同 | ✅ |

- LF 与权限：`run_e2e_v64.sh` 换行校验输出 `LF_OK`，`chmod +x` 生效（`-rwxr-xr-x`，2323 bytes），退出码 0。
- 远端单测结果：**通过**（29 项 = **28 PASS + 1 SKIP**），输出 `ALL_VIEW_CONSENSUS_TESTS_PASSED`，退出码 **0**。
  - SKIP 项为 `[Test 2] SKIP: 未找到 tab_workspace/scene0050_00/*.jpg`，工单 §2.4 已注明云端跳过属正常。
  - 新增 `Test 29` PASS：`dual_view_always=True` 时 `false_high` 样本仍走 1v1 并注入互补视角原图 `alt_fp_path`。

## 阶段 1：冒烟测试

- 起止时间：2026-12-11 **10:41:53 ~ 11:30:32**（wall clock **48 分 39 秒**；16 条 `elapsed_s` 合计 2152.0 秒，均值 **134.5s/条**，最长单条 285.6s）
  - 比工单预估的 22～32 分钟**明显偏长**，主因是 `idx=143` 一次 API 读超时（详见下）叠加本轮样本本身多候选重场景。
- 运行命令：`ONLY_IDX=11,25,62,63,79,96,102,116,121,130,143,147,153,200,224,228 AUTO_SHUTDOWN=0 OUT_FILE=/root/autodl-tmp/e2e_results/smoke_v64_16.jsonl IMG_DIR=/root/autodl-tmp/e2e_results/imgs_smoke_v64 bash /root/autodl-tmp/tab_cloud/run_e2e_v64.sh`（10:41:54 kick，pid 1535，`run_id=206b27ac9119c529`）
- 运行状态：**DONE**（日志出现 `[e2e] RECONCILE planned=16 present=16 new_status={'ok': 16}`、`[e2e] DONE`、`E2E_V64_DONE`）
- 本地落盘文件与校验：
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\smoke_v64_16.jsonl` → **16 行**（无空行）、**21974 bytes**；16/16 行 `json.loads` 成功、**0 行损坏**；`status` 全为 `ok`（16/16）；`idx` 集合与工单 `11,25,62,63,79,96,102,116,121,130,143,147,153,200,224,228` **完全一致、无重复**。
  - `...\smoke_v64_16.jsonl.manifest.json` → **1677 bytes**，可解析，`planned_ids` 长度 **16**，`run_id=206b27ac9119c529`；`cfg` 确认 **`dual_view_always=True`**、`shortlist_max_k=3`、`shortlist_pad_min=2`、`dual_view_min_clusters=5` 均已生效。
  - `...\run_smoke_v64.log` → **7740 bytes**，含 `E2E_V64_DONE`；**无 Python Traceback**、**无 CUDA out of memory**、Traceback/OOM/ERROR/Failed 行数 = **0**。
- 异常与 API 重试摘要：**1 次瞬时 API 读超时，已由脚本自动重试并成功，不影响结果完整性**。
  - 原文：`[e2e] idx=143 第1次异常: The read operation timed out`（11:26 前后）
  - 该条最终 `status=ok`、`pred_iou=0.785`，`idx=143` 行数在 11:18~11:26 之间停滞约 12 分钟后恢复推进；`run_smoke_v64.log` 中除该行外无其他异常行。
  - API 累计 **77 calls**，`in=204799` / `out=292116` tokens，**无鉴权 / 配额失败**。
- 原始指标（**仅机器字段直出，运维 Agent 不作涨跌解读**；正式对比由研发 Agent 按既定流程产出）：

  | idx | target_cls | status | pred_iou | oracle_iou | oracle_in_finalists | refine_applied | elapsed_s |
  |---|---|---|---|---|---|---|---|
  | 11 | chair | ok | 0.731 | 0.731 | True | False | 124.7 |
  | 25 | office chair | ok | 0.088 | 0.781 | False | False | 171.1 |
  | 62 | towel | ok | 0.593 | 0.593 | True | False | 131.4 |
  | 63 | table | ok | 0.000 | 0.567 | True | False | 72.9 |
  | 79 | chair | ok | 0.000 | 0.806 | False | False | 99.0 |
  | 96 | chair | ok | 0.000 | 0.507 | False | False | 149.3 |
  | 102 | chair | ok | 0.807 | 0.807 | True | False | 285.6 |
  | 116 | table | ok | 0.000 | 0.675 | True | False | 68.5 |
  | 121 | desk chair | ok | 0.000 | 0.784 | False | False | 167.5 |
  | 130 | chair | ok | 0.553 | 0.553 | True | False | 150.2 |
  | 143 | chair | ok | 0.785 | 0.785 | True | False | 157.8 |
  | 147 | chair | ok | 0.000 | 0.802 | False | False | 187.8 |
  | 153 | table | ok | 0.000 | 0.827 | True | False | 116.8 |
  | 200 | office chair | ok | 0.000 | 0.554 | True | False | 69.8 |
  | 224 | table | ok | 0.751 | 0.751 | True | False | 58.7 |
  | 228 | armchair | ok | 0.769 | 0.769 | True | False | 140.9 |

  - 16 条冒烟子集汇总：pred **Acc@0.5 = 7/16 = 0.4375**、pred **Acc@0.25 = 0.4375**（与 @0.5 相同，说明命中集之外全部恰为 0.000，无中间档）、pred **mIoU = 0.3173**；oracle **Acc@0.5 = 16/16 = 1.0000**、oracle mIoU = 0.7058、`oracle_in_finalists` = **11/16**。
  - 供研发 Agent 复核的定位线索（仅事实，不含结论）：
    1. **oracle 100% 达标但 pred 仅 43.75%**：16 条每条都存在 IoU≥0.5 的可用候选，却只有 7 条被选中，9 条失手——本轮子集是「选得对就全对」的情形，瓶颈集中在选择/精修而非候选存在性。
    2. **8 条 pred_iou 恰为 0.000**（`63,79,96,116,121,147,153,200`），且 `pred@0.25 == pred@0.5`，即这 8 条是**完全失配/零重叠**，不是「差一点过线」。
    3. 其中 `63,116,153,200` 的 `oracle_in_finalists=True`（正样本进了候选池却没被选）；`79,96,121,147` 的 `oracle_in_finalists=False`（池内无可用正样本 → 上游召回）。
    4. 与 v6.3 冒烟重叠的 4 条（11 / 25 / 130 / 143）对照：`11: 0.731→0.731`、`130: 0.553→0.553`、`143: 0.785→0.785` 完全一致；`25: 0.000→0.088` 有变化但仍未过线。
- 实例状态：阶段 1 使用 `AUTO_SHUTDOWN=0`，**实例保持开机**，等待用户/研发 Agent 复核后放行阶段 2（全量 250，工单预计 6.5～7.8 小时）。

## 阶段 2：全量评测

- 起止时间：未开始（门禁未放行）
- 运行状态：**PENDING**
- 本地落盘文件与校验：未开始
- 异常与 API 重试摘要：未开始
- 关机确认：否——按工单 §3.3 保持开机等待复核；若后续决定不跑全量，再按用户指示执行关机。