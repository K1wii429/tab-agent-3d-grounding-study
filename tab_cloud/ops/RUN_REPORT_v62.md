# RUN_REPORT_v62

- 对应工单：RUN_TICKET_v62.md（E2E-v6.2，两段式门禁）
- AutoDL 实例与 GPU：RTX 3090 24GB（24576 MiB，执行时 free 24135 MiB）/ 端口 19904 / host connect.nmb2.seetacloud.com
- 运维 Agent 边界声明：本次仅执行预检、上传、远端单测、冒烟启动与监控、产物拉回与本地校验；未修改任何算法 / 评测 / 脚本代码，未执行 `git commit` / `git push`，未将密码或 `/root/relay_key` 内容写入任何文件或输出。
- 预检状态（最终态，2026-12-10 13:39）：
  - GPU：RTX 3090 24GB 识别正常
  - `/root/autodl-tmp`：50G 总容量，已用 24G，剩余 **27G**（≥ 10 GB 门槛）
  - `scannet-frames` = **115**，`scannet-dataset` = **115**
  - 4 个核心文件齐备：`/root/autodl-tmp/tabenv/bin/python`（venv，Python 3.10.8，torch 2.4.1+cu121，`cuda.is_available()=True`）、`/root/autodl-tmp/models/sam3`、`/root/anno_250_with_gt.json`、`/root/relay_key`
- 预检等待事件（已排除，非故障）：首次 `check`（13:36 左右）时 `tabenv` 视图为空、`ls /root/autodl-tmp/tabenv/bin/python` 报 No such file，判定为实例开机后数据盘后台拷贝未完成；约 3 分钟后复检 `du -sh tabenv` = 6.3G、`bin/` 与 python 均恢复，环境完整，故未按门禁中止。
- 上传与一致性校验：5 个增量文件全部上传至 `/root/autodl-tmp/tab_cloud`，本地/远端 MD5 逐一比对 **5/5 一致**：
  - `e2e_harness_eval.py` `a1757697d031dae047bb7f93ed7bac2b`
  - `gt_b4_harness.py` `85e3cc568a059826bcb82c559acadab0`
  - `offline_eval_audit.py` `9cd8dc0d7a809c9c43d7ec47114af574`
  - `test_view_consensus.py` `44ec62a92db09a015a7dd3ab4ae802e0`
  - `run_e2e_v62.sh` `92330fdd80cdaff4555a46ee10b95ce0`（阶段 1 用；**已被阶段 1.5 的 `33f75d1300a1c359caede85d4a1c63a8` 取代**）
- LF 与权限：`run_e2e_v62.sh` 换行校验输出 `LF_OK`，`chmod +x` 已生效（`-rwxr-xr-x`），退出码 0。
- 远端单测结果：**通过**（25 项 = 24 PASS + 1 SKIP），输出 `ALL_VIEW_CONSENSUS_TESTS_PASSED`，退出码 **0**。
  - SKIP 项为 `[Test 2] SKIP: 未找到 tab_workspace/scene0050_00/*.jpg`（该用例依赖本地单条复现点云目录，云端无此数据，属既有跳过逻辑，非本次失败）。

## 阶段 1：冒烟测试

- 起止时间：2026-12-10 13:41:08 ~ 13:58:47（wall clock 约 **17 分 39 秒**；16 条样本 `elapsed_s` 合计 1000.9 秒）
- 运行命令：`ONLY_IDX=7,11,25,65,67,73,92,119,137,144,149,155,173,203,246,249 AUTO_SHUTDOWN=0 OUT_FILE=/root/autodl-tmp/e2e_results/smoke_v62_16.jsonl IMG_DIR=/root/autodl-tmp/e2e_results/imgs_smoke_v62 bash /root/autodl-tmp/tab_cloud/run_e2e_v62.sh`（13:41:09 kick，pid 1973）
- 运行状态：**DONE**（日志末尾出现 `[e2e] RECONCILE planned=16 present=16 new_status={'ok': 16}`、`[e2e] DONE`、`E2E_V62_DONE`）
- 本地落盘文件与校验：
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\smoke_v62_16.jsonl`：**16 行**（无空行），**18417 bytes**，16/16 行 `json.loads` 成功，0 行损坏；`status` 全为 `ok`（16/16）；`idx` 集合与工单 `7,11,25,…,249` **完全一致**、无重复。
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\smoke_v62_16.jsonl.manifest.json`：**1526 bytes**，可解析，含 `run_id=dff4cd5cbf54679f`、`planned_ids` 16 项与完整 `cfg`（`model=api:qwen3.5-35b-a3b`、`k_frames=24`、`thresh=0.45`、`tau_vc=0.55` 等，与工单参数一致）。
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\run_smoke_v62.log`：**5342 bytes**，含 `E2E_V62_DONE`；**无 Python Traceback**、**无 CUDA out of memory**、无 Error/Failed/Exception 行（suspicious_lines=0）。
- 异常与 API 重试摘要：无异常、无重试、无鉴权/配额失败。API 调用统计：44 calls，累计 in=97562 / out=117791 tokens，均已正常返回。
- 原始指标（仅机器字段直出，**不做涨跌解读**；正式对比与审计由研发 Agent 运行 `offline_eval_audit.py`）：

  | idx | target_cls | status | pred_iou | oracle_iou | oracle_in_finalists | elapsed_s |
  |---|---|---|---|---|---|---|
  | 7 | towel | ok | 0.670 | 0.670 | True | 40.6 |
  | 11 | chair | ok | 0.307 | 0.731 | True | 53.8 |
  | 25 | office chair | ok | 0.000 | 0.781 | True | 108.8 |
  | 65 | bookshelf | ok | 0.000 | 0.000 | False | 105.4 |
  | 67 | chair | ok | 0.494 | 0.483 | False | 107.9 |
  | 73 | trash can | ok | 0.000 | 0.833 | True | 36.1 |
  | 92 | chair | ok | 0.000 | 0.559 | True | 56.9 |
  | 119 | towel | ok | 0.480 | 0.539 | True | 57.5 |
  | 137 | soap dispenser | ok | 0.496 | 0.652 | True | 30.0 |
  | 144 | chair | ok | 0.545 | 0.467 | False | 63.1 |
  | 149 | sink | ok | 0.639 | 0.645 | True | 92.0 |
  | 155 | end table | ok | 0.000 | 0.000 | False | 72.8 |
  | 173 | monitor | ok | 0.000 | 0.749 | True | 56.1 |
  | 203 | trash can | ok | 0.118 | 0.726 | True | 36.5 |
  | 246 | end table | ok | 0.000 | 0.000 | False | 49.2 |
  | 249 | pillow | ok | 0.272 | 0.272 | False | 34.2 |

  - 16 条冒烟子集（困难样本集）汇总：pred Acc@0.5 = 3/16 = 0.1875，pred Acc@0.25 = 8/16 = 0.5000，pred mIoU = 0.2514；oracle Acc@0.5 = 0.6250，oracle mIoU = 0.5067；`oracle_in_finalists` = 10/16；单条最长耗时 108.8s。
  - 提示研发 Agent 复核点时留意：`idx=65/155/246` 的 `oracle_iou=0.000`、`oracle_in_finalists=False`（候选集内不存在可用正样本，属上游候选召回问题，非后段选择问题）；`idx=11/25/73/92/173/203` 为 `oracle_in_finalists=True` 但 `pred_iou` 显著低于 `oracle_iou`（后段选错）。
- 实例状态：阶段 1 使用 `AUTO_SHUTDOWN=0`，**实例保持开机**，等待用户/研发 Agent 复核后放行全量 250。

## 阶段 1.5：参数回退补传与 3 条复验（11,119,137）

- 背景：研发 Agent 复核阶段 1 后回退 `run_e2e_v62.sh` 两处激进参数（移除 `--subtype_broad_union`、`--core_preserve_orig`，`--core_max_orig_frames` 改回 `2`、`--core_min_vol_ratio` 改回 `0.90`）。Python 源码未改，仅重传 shell 脚本，未重传任何 `.py`。
- 起止时间：2026-12-10 14:14 ~ 14:17:55（脚本补传 + 3 条复验合计约 3 分 40 秒；复验本体 14:15:09 ~ 14:17:52，约 **2 分 43 秒**）
- 补传校验：本地 MD5 = `33f75d1300a1c359caede85d4a1c63a8`，重传后远端 MD5 = `33f75d1300a1c359caede85d4a1c63a8`（**与预期一致**），`awk /\r/` 换行校验输出 `LF_OK`，权限 `-rwxr-xr-x`；远端 grep 确认 `--core_max_orig_frames 2`、`--core_min_vol_ratio 0.90` 已生效，`subtype_broad_union` / `core_preserve_orig` 已不存在。
- 运行状态：**DONE**（日志含 `[e2e] RECONCILE planned=3 present=3 new_status={'ok': 3}`、`[e2e] DONE`、`E2E_V62_DONE`）
- 本地落盘文件与校验：
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\smoke_v62_fix3.jsonl`：**3 行**、**3462 bytes**，3/3 `json.loads` 成功、0 损坏、`status` 全 `ok`。
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\smoke_v62_fix3.jsonl.manifest.json`：**1417 bytes**，可解析（`run_id=13788d69ed9655a8`）。
  - `TAB-3D-Grounding-Project\tab_cloud\e2e_results\run_smoke_v62_fix3.log`：**1818 bytes**，含 `E2E_V62_DONE`；**无 Traceback**、**无 CUDA OOM**、无 Error/Exception/Failed 行。
- 三条硬门槛判定：**全部通过（ALL_HARD_GATES_PASS = True）**

  | 门槛 | 判据 | 实测 | 结论 |
  |---|---|---|---|
  | 1 | 3 行合法 JSON、全 `status=ok`、日志含 DONE、无 Traceback | 3/3 行合法、`status` 全 `ok`、DONE 命中、traceback=False | **PASS** |
  | 2 | `idx=11`、`idx=119` 均 `refine_applied == false` | 11 → `False`（refine_views=0）、119 → `False`（refine_views=0） | **PASS** |
  | 3 | `idx=137` `pred_iou >= 0.50`（且不得出现 pre_refine≥0.50 被精修打到 <0.50 的回退） | `pred_iou = 0.5014`（≥0.50，且未跌破门槛） | **PASS** |

- 复验明细（原始字段）：

  | idx | target_cls | status | pred_iou | pred_iou_pre_refine | refine_applied | refine_views_used | oracle_iou |
  |---|---|---|---|---|---|---|---|
  | 11 | chair | ok | 0.731 | 0.731 | False | 0 | 0.731 |
  | 119 | towel | ok | 0.539 | 0.539 | False | 0 | 0.539 |
  | 137 | soap dispenser | ok | 0.501 | 0.652 | True | 6 | 0.652 |

- 与阶段 1（旧参数）同 idx 对照（仅字段直出）：

  | idx | pred_iou 旧→新 | pre_refine 旧→新 | refine_applied 旧→新 |
  |---|---|---|---|
  | 11 | 0.307 → **0.731** | 0.731 → 0.731 | True → **False** |
  | 119 | 0.480 → **0.539** | 0.539 → 0.539 | True → **False** |
  | 137 | 0.496 → **0.501** | 0.652 → 0.652 | True → True |

- 需研发 Agent 留意的风险提示（不构成放行否决，门槛已按工单字面判过）：`idx=137` 的 `pred_iou=0.5014` **仅比 0.50 门槛高 0.0014**，且精修仍把 `pre_refine=0.652` 拉到 `0.501`（差值 −0.150），说明该簇的精修环节仍在损害精度，只是刚好守住门槛。若全量结果里 `soap dispenser`/小物体类出现类似精修回退，建议复核 `refine_views=12` / `refine_thresh=0.45` 这条路径。
- 异常与 API 重试摘要：无异常、无重试、无鉴权/配额失败。

## 阶段 2：全量评测

- 起止时间：2026-12-10 **14:19:46 ~ 19:12:07**（wall clock **4 小时 52 分 21 秒**；250 条 `elapsed_s` 合计 16850 秒，均值 67.4s/条，最长单条 214.3s）
- 运行命令：`AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tab_cloud/run_e2e_v62.sh`（14:19:47 kick，pid 4434，`run_id=c4e0ec8dc6817a60`）
- 运行状态：**DONE**（250/250，日志末尾 `Saved audit report -> summary_e2e_v62.txt`、`E2E_V62_DONE`、`[v62] EXIT(rc=0) 2026-12-10 19:12:07`）
- 本地落盘文件与校验：
  - 结果 JSONL：`TAB-3D-Grounding-Project\tab_cloud\e2e_results\results_e2e_full250_v62.jsonl` → **250 行 / 286557 bytes**；250/250 行 `json.loads` 成功、**0 行损坏**、无空行；`idx` 覆盖 **0–249 全部 250 个且无重复**；`status` = `ok` 249 条 + `no_clusters` 1 条（`idx=57`，`cls=hairdryer`，候选簇为空，属数据侧无候选，非崩溃）。
  - Manifest：`TAB-3D-Grounding-Project\tab_cloud\e2e_results\results_e2e_full250_v62.jsonl.manifest.json` → **3531 bytes**，可解析，`planned_ids` 长度 **250**，`run_id=c4e0ec8dc6817a60`；`cfg` 复核确认回退参数在**全量中生效**：`core_max_orig_frames=2`、`subtype_broad_union=False`（`core_preserve_orig` 未出现）。
  - 运行日志：`TAB-3D-Grounding-Project\tab_cloud\e2e_results\run_v62.log` → **73065 bytes**，含 `E2E_V62_DONE`；**无 Python Traceback**、**无 CUDA out of memory**、Traceback/OOM/ERROR/Failed 行数 = **0**。
  - 附加产物（脚本自动生成，一并拉回）：`TAB-3D-Grounding-Project\tab_cloud\e2e_results\summary_e2e_v62.txt` → **1048 bytes**。
- 拉取时效：`E2E_V62_DONE` 于 19:12:07 出现，4 个文件于 **19:12:23 全部落盘**（DONE 后 16 秒），远早于 900 秒兜底窗口。
- 异常与 API 重试摘要：**无异常、无重试、无鉴权/配额失败、无 OOM**。API 累计 **639 calls**，`in=1440986` / `out=1977389` tokens，全部正常返回；进程全程存活（分级轮询 24 次，未见行数停滞或进程消失）。
- 磁盘监控：`/root/autodl-tmp` 剩余由 27G 降至 26G（全程仅涨约 1G），未逼近上限，无需中途清理。
- 关机确认：**是**。19:12:36 执行 `sync; shutdown -h now`（exit 0），19:13:02 复验 SSH 连接被拒（`NoValidConnectionsError: Unable to connect to port 19904`），实例已离线，未空烧 900 秒兜底窗口。
- 原始指标（**仅机器字段直出，运维 Agent 不作涨跌解读、不改评测表**；正式对比由研发 Agent 本地运行 `offline_eval_audit.py` 产出）：

  | 指标 | 全量 v6.2 原始值 |
  |---|---|
  | n | 250（scenes=115） |
  | pred Acc@0.5 | 93/250 = **37.20%** |
  | pred Acc@0.25 | 137/250 = **54.80%** |
  | pred mIoU | **0.3287** |
  | oracle Acc@0.5 | 52.40% |
  | oracle mIoU | 0.4543 |
  | `oracle_in_finalists` | 120/250（48.0%） |
  | `refine_applied` | 23/250 |
  | 精修使 IoU 下降 >0.05 的条数 | 1/250 |
  | 精修跨 0.5 门槛回退（pre≥0.5 → pred<0.5） | **0/250**（阶段 1.5 关注的回退风险在全量中未复现） |

- 需研发 Agent 注意的一处非致命问题：云端 `run_e2e_v62.sh` 第 71 行调用的 `offline_eval_audit.py` 默认结果目录为 `/root/autodl-tmp/tab_cloud/e2e_results/...`，而本次结果实际写在 `/root/autodl-tmp/e2e_results/...`，因此远端 `summary_e2e_v62.txt` 仅打印了 TAB-Official 行与 6 个 `[MISSING FILE]`，未产出 v6.2 对比段。**不影响 250 条结果文件本身的完整性**（已本地校验通过），正式对比请在本地对已拉回的 `results_e2e_full250_v62.jsonl` 运行 `offline_eval_audit.py`。该脚本本运维 Agent 未做任何修改（按禁令）。