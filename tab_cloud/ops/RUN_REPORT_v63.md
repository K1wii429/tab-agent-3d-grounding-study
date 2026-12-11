# RUN_REPORT_v63

- 对应工单：RUN_TICKET_v63.md（E2E-v6.3，两段式门禁）
- AutoDL 实例与 GPU：RTX 3090 24GB（24576 MiB，执行时 free 24135 MiB）/ 端口 19904 / host connect.nmb2.seetacloud.com
- 运维 Agent 边界声明：本次仅执行预检、上传与 MD5 核对、远端单测、冒烟启动与监控、产物拉回与本地校验；未修改任何算法 / 评测 / 脚本代码，未执行 `git commit` / `git push`，未将密码或 `/root/relay_key` 内容写入任何文件或输出。
- 预检状态（2026-12-10 19:31）：
  - GPU：RTX 3090 24GB 识别正常，free 24135 MiB
  - `/root/autodl-tmp`：50G 总容量，已用 24G，剩余 **27G**（≥ 10 GB 门槛）
  - `scannet-frames` = **115**，`scannet-dataset` = **115**
  - 4 个核心文件齐备：`/root/autodl-tmp/tabenv/bin/python`（venv 6.3G，Python 3.10.8，torch 2.4.1+cu121，`cuda.is_available()=True`）、`/root/autodl-tmp/models/sam3`、`/root/anno_250_with_gt.json`、`/root/relay_key`；`tab-agent` 与 `tab_cloud` 目录均在
  - 备注：上一轮 v6.2 结束后实例已关机，本次开工前已由用户重新开机，预检一次通过（无数据盘拷贝等待）
- 上传与 MD5 核对：5 个文件全部上传至 `/root/autodl-tmp/tab_cloud`，**本地与远端 MD5 逐一比对 5/5 全部命中工单预期**：

  | 文件 | 预期 MD5（工单） | 本地 MD5 | 远端 MD5 | 结论 |
  |---|---|---|---|---|
  | `e2e_harness_eval.py` | `3fd1f48dd6dfd00256181bf7ecd57309` | 同 | 同 | ✅ 一致 |
  | `gt_b4_harness.py` | `dd8020ee4ae2b609c598d1a161107d27` | 同 | 同 | ✅ 一致 |
  | `offline_eval_audit.py` | `41b058fcddcfc7261690cc36775b15e7` | 同 | 同 | ✅ 一致 |
  | `test_view_consensus.py` | `267c4ca2fb54bbc079bac8b53fb2f85e` | 同 | 同 | ✅ 一致 |
  | `run_e2e_v63.sh` | `bc98c4c5ac379b967dc61d3870d72929` | 同 | 同 | ✅ 一致 |

- LF 与权限：`run_e2e_v63.sh` 换行校验输出 `LF_OK`，`chmod +x` 生效（`-rwxr-xr-x`，2300 bytes），退出码 0。
- 远端单测结果：**通过**（28 项 = **27 PASS + 1 SKIP**），输出 `ALL_VIEW_CONSENSUS_TESTS_PASSED`，退出码 **0**。
  - SKIP 项为 `[Test 2] SKIP: 未找到 tab_workspace/scene0050_00/*.jpg`，工单 §2.4 已注明「云端跳过 Test 2 本地数据属正常」。
  - 新增用例 `Test 26`（互补视角帧选择 55°→175°）、`Test 27`（选一/双视角高压场景）、`Test 28`（`shortlist_max_k=3` / `pad_min=2` 强制 chaired）均 PASS。

## 阶段 1：冒烟测试

- 起止时间：2026-12-10 **19:32:19 ~ 19:56:39**（wall clock **24 分 20 秒**；16 条 `elapsed_s` 合计 1288.7 秒，均值 80.5s/条，最长单条 165.0s）
- 运行命令：`ONLY_IDX=7,11,25,73,88,90,111,114,130,136,139,143,149,185,227,248 AUTO_SHUTDOWN=0 OUT_FILE=/root/autodl-tmp/e2e_results/smoke_v63_16.jsonl IMG_DIR=/root/autodl-tmp/e2e_results/imgs_smoke_v63 bash /root/autodl-tmp/tab_cloud/run_e2e_v63.sh`（19:32:20 kick，pid 1623，`run_id=afc9381569a2ba7b`）
- 运行状态：**DONE**（日志出现 `[e2e] RECONCILE planned=16 present=16 new_status={'ok': 16}`、`[e2e] DONE`、`E2E_V63_DONE`）
- 本地落盘文件与校验：
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\smoke_v63_16.jsonl` → **16 行**（无空行）、**22155 bytes**；16/16 行 `json.loads` 成功、**0 行损坏**；`status` 全为 `ok`（16/16）；`idx` 集合与工单 `7,11,25,73,88,90,111,114,130,136,139,143,149,185,227,248` **完全一致、无重复**。
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\smoke_v63_16.jsonl.manifest.json` → **1646 bytes**，可解析，`planned_ids` 长度 **16**，`run_id=afc9381569a2ba7b`；`cfg` 共 51 项，关键参数：`model=api:qwen3.5-35b-a3b`、`k_frames=24`、`thresh=0.45`、`tau_vc=0.55`、`m2_trigger_max_base=5`、`m2_max_add=3`、`m2_min_score=0.5`、`direct_finalist_max_n=4`、`no_tiebreak=true`、`core_max_orig_frames=2`、`core_min_vol_ratio=0.9`、`subtype_broad_union=false`、`core_preserve_orig=false`；v6.3 新增项已生效：**`shortlist_max_k=3`、`shortlist_pad_min=2`、`dual_view_verify=true`、`dual_view_min_clusters=5`**。
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\run_smoke_v63.log` → **5845 bytes**，含 `E2E_V63_DONE`；**无 Python Traceback**、**无 CUDA out of memory**、Traceback/OOM/ERROR/Failed 行数 = **0**。
- 异常与 API 重试摘要：**无异常、无重试、无鉴权/配额失败**。API 累计 **53 calls**，`in=126354` / `out=174832` tokens，全部正常返回；进程全程存活（轮询 8 次，无停滞）。
- 原始指标（**仅机器字段直出，运维 Agent 不作涨跌解读**；正式对比由研发 Agent 按既定流程产出）：

  | idx | target_cls | status | pred_iou | oracle_iou | oracle_in_finalists | refine_applied | elapsed_s |
  |---|---|---|---|---|---|---|---|
  | 7 | towel | ok | 0.670 | 0.670 | True | False | 32.4 |
  | 11 | chair | ok | 0.731 | 0.731 | True | False | 55.2 |
  | 25 | office chair | ok | 0.000 | 0.781 | **False** | False | 84.1 |
  | 73 | trash can | ok | 0.833 | 0.833 | True | False | 29.7 |
  | 88 | trash can | ok | 0.113 | 0.584 | **False** | True | 103.0 |
  | 90 | table | ok | 0.859 | 0.859 | True | False | 165.0 |
  | 111 | chair | ok | 0.000 | 0.559 | True | False | 142.9 |
  | 114 | desk chair | ok | 0.464 | 0.464 | False | False | 27.3 |
  | 130 | chair | ok | 0.553 | 0.553 | True | False | 61.0 |
  | 136 | sofa chair | ok | 0.846 | 0.846 | True | False | 78.8 |
  | 139 | table | ok | 0.435 | 0.435 | False | False | 38.1 |
  | 143 | chair | ok | 0.785 | 0.785 | True | False | 106.5 |
  | 149 | sink | ok | 0.347 | 0.645 | **False** | False | 123.5 |
  | 185 | desk | ok | 0.334 | 0.334 | False | False | 23.8 |
  | 227 | chair | ok | 0.576 | 0.576 | True | False | 83.3 |
  | 248 | monitor | ok | 0.595 | 0.595 | True | False | 134.1 |

  - 16 条冒烟子集汇总（困难/保护样本集，非全量代表）：pred **Acc@0.5 = 9/16 = 0.5625**、pred **Acc@0.25 = 0.8125**、pred **mIoU = 0.5087**；oracle **Acc@0.5 = 0.8125**、oracle mIoU = 0.6407、`oracle_in_finalists` = **10/16**。
  - 供研发 Agent 复核的定位线索（仅事实，不含结论）：`idx=25/88/149` 的 `oracle_in_finalists=False`（候选集内无可用正样本 → 上游召回问题）；`idx=111` 为 `oracle_in_finalists=True` 但 `pred_iou=0.000`（`oracle_iou=0.559`，后段选错）；`idx=88` 是唯一 `refine_applied=True` 的样本且 `pred_iou=0.113 < oracle 0.584`。
- 实例状态：阶段 1 使用 `AUTO_SHUTDOWN=0`，**实例保持开机**，等待用户/研发 Agent 复核后放行阶段 2（全量 250，预计 4.0～5.2 小时）。

## 阶段 2：全量评测

- 放行依据：研发 Agent 复核阶段 1 通过（16 条中 9 条命中 @0.5，5 条历史回退全部恢复，零报错零误杀），用户于 2026-12-10 20:21 正式放行。
- 起止时间：2026-12-10 **20:22:08 ~ 2026-12-11 03:01:22**（wall clock **6 小时 39 分 14 秒**；250 条 `elapsed_s` 合计 22005 秒，均值 **88.0s/条**，最长单条 616.6s）
- 运行命令：`AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_e2e_v63.sh > /root/autodl-tmp/e2e_results/run_v63.log 2>&1`（20:22:09 kick，pid 3603，`run_id=bb8f60004c0ca834`）
- 运行状态：**DONE**（250/250，日志末尾 `Saved audit report -> summary_e2e_v63.txt`、`E2E_V63_DONE`、`[v63] EXIT(rc=0) 2026-12-11 03:01:22`）
- 本地落盘文件与校验：
  - 结果 JSONL：`TAB-3D-Grounding-Project\tab_cloud\e2e_results\results_e2e_full250_v63.jsonl` → **250 行 / 341140 bytes**；250/250 行 `json.loads` 成功、**0 行损坏**、无空行；`idx` 覆盖 **0–249 全部 250 个、零重复**；`status` = `ok` 249 条 + `no_clusters` 1 条（`idx=57`，`cls=hairdryer`，与 v6.2 同一场景同一表现，属候选簇为空，非崩溃）。
  - Manifest：`...\results_e2e_full250_v63.jsonl.manifest.json` → **3649 bytes**，可解析，`planned_ids` 长度 **250**，`run_id=bb8f60004c0ca834`；`cfg` 确认 v6.3 新参数在全量中生效：**`shortlist_max_k=3`、`shortlist_pad_min=2`、`dual_view_verify=true`、`dual_view_min_clusters=5`**，且沿用 `core_max_orig_frames=2`、`subtype_broad_union=false`。
  - 运行日志：`...\run_v63.log` → **90148 bytes**，含 `E2E_V63_DONE`；**无 Python Traceback**、**无 CUDA out of memory**、Traceback/OOM/ERROR/Failed 行数 = **0**。
  - 云端审计摘要：`...\summary_e2e_v63.txt` → **5375 bytes**。
  - 本地补齐审计：`...\audit_full250_v63_local.txt` → **9010 bytes**（见下「官方审计」说明）。
- 异常与 API 重试摘要：**无异常、无重试、无鉴权/配额失败、无 OOM**。API 累计 **834 calls**，`in=1923839` / `out=2925265` tokens，全部正常返回；分级轮询 16 次，行数持续单调增长，无停滞。
- 关机确认：**是（两次）**。
  1. 首次为脚本兜底：`[v63] EXIT(rc=0) 03:01:22 - 900s to auto-shutdown`，实例按设计于约 03:16 关机，计费停止。
  2. 因运维会话在 01:02 后进入闲置，**DONE 时无人拉取**，结果留在持久化数据盘 `/root/autodl-tmp/e2e_results/`（未丢失）。用户于 2026-12-11 10:12 重新开机，运维 Agent 于 10:14:05 ~ 10:14:13 完成 4 个文件拉取与本地校验，10:14:38 执行 `sync; shutdown -h now`（命令因断电返回 -1 属预期），10:15:06 SSH 复验被拒（`NoValidConnectionsError: port 19904`），**实例已离线，计费已停**。
  - 流程教训（已记录）：`AUTO_SHUTDOWN=1` 的 900 秒窗口只解决省钱，不解决「拉取必须在线」。**后续全量应在 kick 时同步挂一个「DONE 后自动 SFTP 拉取」的远端/本地守护**，避免依赖 Agent 当场在线，否则会出现「跑完但未落地、需二次开机」的空窗（本次即为此情况，多耗一次开机与约 10 分钟人工介入，数据无损）。

### 官方审计（`offline_eval_audit.py` 输出，非运维 Agent 解读）

云端 `summary_e2e_v63.txt` 因云端缺少 `/root/autodl-tmp/tab_cloud/results_full250/results.jsonl` 基线文件，仅给出 `[MISSING FILE] TAB-Base`，未产出 v6.3 vs TAB-Base 对比。运维 Agent 在本地对同版本脚本做**只读执行**（未修改任何文件），补齐基线行，输出归档为 `tab_cloud\e2e_results\audit_full250_v63_local.txt`。以下数字全部为该脚本直出：

| 模型 | Acc@0.5 | Acc@0.25 | mIoU | unique | multiple | 速度 |
|---|---|---|---|---|---|---|
| **TAB-Official**（论文/官方释放） | 113/250 **45.20%** | 178/250 **71.20%** | **0.4213** | 52/92 56.52% | 61/158 38.61% | — |
| **TAB-Base**（复现基线） | 103/250 **41.20%** | 163/250 **65.20%** | **0.3977** | 53/92 57.6% | 50/158 31.6% | 563.1s/q |
| **E2E-v6.3**（本次） | 106/250 **42.40%** | 145/250 **58.00%** | **0.3547** | 47/92 51.1% | 59/158 37.3% | 88.0s/q |

逐项差值（pp = 百分点）：

| 对比 | Acc@0.5 | Acc@0.25 | mIoU | unique | multiple | 配对显著性 |
|---|---|---|---|---|---|---|
| v6.3 − TAB-Official | **−2.80pp** | −13.20pp | −0.0666 | −5.42pp | −1.31pp | McNemar p=0.4638（不显著）；bootstrap CI [−9.69, +3.81]pp |
| v6.3 − TAB-Base | **+1.20pp** | −7.20pp | −0.0430 | −6.50pp | +5.70pp | McNemar p=0.8043（不显著）；CI [−5.91, +8.16]pp |
| v6.2 → v6.3 | **+5.20pp**（93→106） | +3.20pp | +0.0259 | +2.2pp | +6.9pp | McNemar **p=0.0044（显著）**；CI [+1.71, +8.79]pp |

其他关键配对（脚本直出）：v6.3 vs v6.1 `+2.40pp`（p=0.2632）、v6.3 vs v5.2 `+3.20pp`（p=0.1516）；v6.2 vs TAB-Official `−8.00pp`（p=0.0225，显著负）；v6.2 vs TAB-Base `−4.00pp`（p=0.2750）。

原始指标补充：oracle Acc@0.5 = **52.80%**、oracle mIoU = 0.4577、`oracle_in_finalists` = **112/250（44.8%）**、`refine_applied` = 26/250、精修跨 0.5 门槛回退 = **0/250**。

> 说明：按工单 §4.3 第 3 条，正式实验结论与涨跌解读由研发 Agent 出；本节仅归档 `offline_eval_audit.py` 的机器输出。