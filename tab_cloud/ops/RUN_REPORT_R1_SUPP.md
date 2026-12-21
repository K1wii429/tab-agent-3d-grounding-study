# RUN_REPORT_R1_SUPP

- 对应工单：`RUN_TICKET_R1_SUPP.md`（Round-1 大修补充实验云端执行工单，Phase A）
- 操作手册：`OPS_GUIDE.md`
- AutoDL 实例与 GPU：RTX 3090 24GB（24576 MiB，free 24135 MiB）/ 端口 19904 / host connect.nmb2.seetacloud.com
- 运维 Agent 边界声明：仅执行预检、上传与 MD5 核对、LF/权限校验、远端单测、冒烟与全量监控、产物拉回与完整性校验、关机；**未修改任何算法 / 评测 / 脚本代码或冻结结果文件**，未执行 `git commit` / `git push`，未将密码或 `/root/relay_key` 内容写入任何文件或输出；**未启动第 5 节的 R2**。

## 总体结论：**Phase A 全部完成，5 个 250 行 jsonl 已落盘校验，实例已关机停费**

| 任务 | 冒烟 | 全量 250 行 | 状态 |
|---|---|---|---|
| R7 `MODE=components` | 8 行 + `R7_ABLATION_DONE`（通过） | **250 行** | ✅ |
| R7 `MODE=k_scale` | k12/k24/k48 各 8 行 + `R7_ABLATION_DONE`（通过） | 3 个文件各 **250 行** | ✅ |
| R1 推理对齐对照 | 8 行 + `R1_CONFOUND_DONE`（通过） | **250 行** | ✅ |

- 全部日志：**零 Traceback / 零 OOM / 零 401 / 未授权**。
- 5 个 250 行 jsonl 本地校验全部 `250 250 ok`（`idx` 0–249 无重无漏）。
- **本轮为「上轮 Gate FAILED 后修复测试的续跑」**：上轮 `test_r1_gpu_scripts.py` 的 `test_t12` 失败已按工单停下上报；研发修复后本轮只重传该测试（MD5 `c6a46ab586b8da353d2a6384fec24241`），14 项单测重跑 **14/14 PASS**。

---

## 阶段 0：预检、修复版单测门禁

### 1. 预检（2026-12-20 23:05）

- GPU：RTX 3090 24GB 正常（free 24135 MiB）
- `/root/autodl-tmp`：50G，已用 26G，剩余 **25G**
- ScanNet：`scannet-frames` = **141**、`scannet-dataset` = **141**
- `/root/anno_250_with_gt.json`、`/root/relay_key`、`sam3`、`tabenv`、`tab-agent`、`tab_cloud` 均在
- 同一实例，其余 11 个文件远端 MD5 **全部未变**（与上轮上传后一致），仅 `test_r1_gpu_scripts.py` 为旧版 `0d48adfec50903f32a3b79fd5750ddbc`

### 2. 重传修复版 `test_r1_gpu_scripts.py`

- 本地 MD5 = 远端 MD5 = **`c6a46ab586b8da353d2a6384fec24241`**（新预期）✓
- `awk /\r/` 校验 → `LF_OK` ✓

### 3. 门禁结果

| 门禁 | 命令/结果 | 结论 |
|---|---|---|
| 14 项新单测 `test_r1_gpu_scripts.py` | `Ran 14 tests in 0.237s` → `OK`，exit 0 | **PASS** |
| 35 项回归 `test_view_consensus.py` | `ALL_VIEW_CONSENSUS_TESTS_PASSED`，exit 0 | **PASS** |

- 修复生效：上轮 t10→t12 的顺序依赖失败（`urllib.request` 从 `sys.modules` 回滚后 mock 失效）已不再复现，整类 3 项 0.237s 全过。

---

## 阶段 1：R7 `MODE=components`（固定 24 帧，5 变体共享同掩码；VLM=off）

### 冒烟（8 条，`AUTO_SHUTDOWN=0`）

- 时间：**23:06:58 ~ 23:10:08**（约 3 分 10 秒）
- 状态：**DONE**（日志含 `VLM=off`、`R7_ABLATION_DONE`）
- 产物：`components/cached_parse/smoke/components_k24.jsonl` **51,068 B / 8 行**，8/8 合法 JSON，`idx` 0–7；每行 `variants` 五个键（`aabb_union`,`vc_full`,`vc_no_mutex`,`vc_no_depth`,`vc_containment`）齐（8/8）；`frame_ids` 非空（24 帧）；`min_c` 字段存在（值 2,18,0,10,2,9,5,3）。
  - 备注（仅事实）：`idx=2` 一行 `n_masks=0`、`min_c=0`（该样本在该路径下无掩码）；v6.3 全量里 `idx=2` 是 11 簇。非门禁拒绝项，供研发复核。

### 全量 250（`AUTO_SHUTDOWN=0`）

- 时间：**23:11:11 ~ 23:46:39**（约 35 分 28 秒）
- 状态：**DONE**（`R7_ABLATION_DONE`）
- 产物（`tab_cloud\e2e_results\r7_frontend_ablation\components\cached_parse\`）：
  - `components_k24.jsonl` **1,585,213 B / 250 行**；本地校验：250 行合法 JSON、`idx` 0–249 无重；250/250 行五变体齐
  - manifest **2,804 B**，`planned_ids=250`，`run_id=789eeeadea7d3ad3`
  - 日志 `run_r7_components_full.log` 9,429 B

---

## 阶段 1：R7 `MODE=k_scale`（k_frames ∈ {12,24,48} 均匀采样，VLM=off）

### 冒烟（8 条，`AUTO_SHUTDOWN=0`）

- 时间：**23:47:06 ~ 23:51:58**（约 4 分 52 秒）
- 状态：**DONE**（`R7_ABLATION_DONE`）
- 产物：`k_scale/cached_parse/smoke/k_scale_k{12,24,48}.jsonl` → **19,752 / 21,621 / 31,907 B**，每个 8 行合法 JSON、`idx` 0–7；每行含 `frame_ids` 与 `aabb_union`、`vc_full`（各 8/8）。

### 全量 250（`AUTO_SHUTDOWN=0`）

- 时间：**23:52:37 ~ 01:33:12**（约 1 小时 40 分 35 秒）
- 状态：**DONE**（`R7_ABLATION_DONE`）
- 产物（`tab_cloud\e2e_results\r7_frontend_ablation\k_scale\cached_parse\`）：

  | 文件 | 行数 | 字节 | manifest | run_id |
  |---|---|---|---|---|
  | `k_scale_k12.jsonl` | 250 | 596,158 | 2,730 B | a67f32b96f09e926 |
  | `k_scale_k24.jsonl` | 250 | 740,184 | 2,730 B | 17216287f1f42305 |
  | `k_scale_k48.jsonl` | 250 | 952,332 | 2,730 B | 9b6a1d3f976827ea |

  - 三个文件均本地校验 `250 250 ok`（`idx` 0–249 无重无漏）；日志 `run_r7_kscale_full.log` 27,043 B

---

## 阶段 2：R1 推理对齐对照 + 阶段耗时剖析（`TAB-Base` 推理参数）

配置（日志 banner 确认）：`thinking=0 max_side=640 max_tokens=1024 temperature=0 multi_image=1 profile_stages=1`。

### 冒烟（8 条，`AUTO_SHUTDOWN=0`）

- 时间：**01:34:07 ~ 01:38:19**（约 4 分 12 秒）
- 状态：**DONE**（`R1_CONFOUND_DONE`）
- 产物：`smoke/results.jsonl` **12,976 B / 8 行**合法 JSON、`idx` 0–7；`stage_timings` 8/8 合法（各字段非负且 `unattributed_s >= 0`）、`peak_vram_mb` 8/8 有限（约 2014–2212 MB）。
  - 示例 `stage_timings`：`t_parse_api_s 0.7581, t_sam3_s 16.2464, t_vc_cluster_s 0.408, t_fusion_bev_s 1.018, t_reason_api_s 1.4143, t_core_refine_s 0.0, unattributed_s 6.2964, query_total_s 26.1412`

### 全量 250（`AUTO_SHUTDOWN=1`）

- 时间：**01:38:57 ~ 约 03:04**（约 1 小时 25 分；03:04 写满 250 行并 `EXIT(rc=0)`）
- 状态：**DONE**（`R1_CONFOUND_DONE`）
- 产物（`tab_cloud\e2e_results\r1_confound_nothink640\`）：
  - `results.jsonl` **403,988 B / 250 行**；本地校验：250 行合法 JSON、`idx` 0–249 无重；`status` = `ok` 249 + `no_clusters` 1；`stage_timings` 250/250 合法、`peak_vram_mb` 250/250 有限
  - manifest **3,708 B**，`planned_ids=250`，`run_id=c2b5d4311c9d7e7f`
  - 日志 `run_r1_full.log` 85,379 B；API 累计调用 890 次（末行 `TOTAL in=1615618 out=65909`）

---

## 产物拉回与本地完整性校验

工单 §4.2 的校验命令结果（全部 `250 250 ok`）：

```
r7_frontend_ablation/components/cached_parse/components_k24.jsonl 250 250 ok
r7_frontend_ablation/k_scale/cached_parse/k_scale_k12.jsonl 250 250 ok
r7_frontend_ablation/k_scale/cached_parse/k_scale_k24.jsonl 250 250 ok
r7_frontend_ablation/k_scale/cached_parse/k_scale_k48.jsonl 250 250 ok
r1_confound_nothink640/results.jsonl 250 250 ok
R1 stage_timings valid: 250 / 250 | peak_vram finite: 250 / 250
```

- 5 个 manifest 均已落盘（2804 / 2730 / 2730 / 2730 / 3708 B），`planned_ids` 均为 250。
- 6 个运行日志均已拉回本地；全部无 Traceback / OOM / 401。

## 关机确认

- 阶段 2 以 `AUTO_SHUTDOWN=1` 起跑，`EXIT(rc=0)` 后进入 900 秒兜底关机窗口。为完成拉取与校验，运维侧解除定时器（仅解除定时关机，未改代码）：03:09:44 终止 wrapper 与孤儿 `sleep 900`（pid 11686），复验 `no_wrap` / `no_sleep`。
- **03:10:24** 执行 `sync; shutdown -h now`（exit 0）→ **03:10:56** `ssh_run.py check` 报 `NoValidConnectionsError: Unable to connect to port 19904` → **确认实例离线、计费已停**。

## 未执行项（按工单边界）

- **第 5 节 R2（本地 Qwen3-VL-32B，Phase B）：未启动**
- 未修改任何代码 / 脚本 / 冻结结果文件（`results_e2e_full250_v63.jsonl` 仅作只读解析缓存上传）；未执行任何 git 操作；密码 / 密钥未落盘。
