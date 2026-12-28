# RUN_REPORT_e2e_v7_stage1_oracle250

- 对应工单：`RUN_TICKET_e2e_v7_stage1_oracle250.md`（E2E-v7 Stage 1 Oracle-Only Zero-API Gate & Stage 2 Full Dev-250）
- 执行时间：2026-12-27 19:32 ~ 20:42（CST）
- AutoDL 实例与 GPU：`connect.nmb2.seetacloud.com` 端口 `20733` / **NVIDIA GeForce RTX 3080 Ti，12288 MiB，free 11912 MiB**
- 磁盘：`/root/autodl-tmp` 50G，已用 28G，**剩 23G**（门槛 ≥10G ✓）
- 预检：`scannet-frames` 141、`scannet-dataset` 141、`/root/anno_250_with_gt.json`、`/root/autodl-tmp/models/sam3`、`/root/relay_key` 均存在
- 边界声明：未修改任何算法/评测/测试/脚本文件；未执行 git 命令；未打印或落盘任何密码或 `/root/relay_key` 内容。

## 总体结论：**Stage 1 门禁 FAIL（kept_ora@0.5 = 142 < 145），未启动 Stage 2，已关机停费**

---

## 1. 上传与 7/7 MD5 核对

本地 7 个文件 MD5 与工单一致后上传；远端 `chmod +x` 两个 `.sh`，`awk /\r/{exit 1}` 检查通过 → **`LF_OK`**；远端 7/7 MD5 精确一致：

| # | 远端文件 | MD5 | 结果 |
|---|---|---|---|
| 1 | `/root/autodl-tmp/tab-agent/agent/tools/v7_frontend.py` | `06c6b3f2d0c49f530da0f52aada36ec2` | ✅ |
| 2 | `/root/autodl-tmp/tab-agent/agent/tools/sparf_frustum.py` | `930cbb4a4fc4dda167efbd1cde655ee8` | ✅ |
| 3 | `/root/autodl-tmp/tab_cloud/e2e_harness_eval.py` | `611bd9e96b594a06c3c537bbf1ad4018` | ✅ |
| 4 | `/root/autodl-tmp/tab_cloud/run_e2e_v7_oracle250.sh` | `fe9e7673895cdc441c4ded9a7eb9e241` | ✅ |
| 5 | `/root/autodl-tmp/tab_cloud/run_e2e_v7_dev250.sh` | `8c8d97f442680e7c3ff2e32ef70c91fe` | ✅ |
| 6 | `/root/autodl-tmp/tab_cloud/tests/test_e2e_v7_unified.py` | `164ea13a71de5d23f9a7b72493a4c950` | ✅ |
| 7 | `/root/autodl-tmp/tab_cloud/cached_parse_dev250_v2.jsonl` | `82a645377d6f3f1c5f613ab39d8cd6b2` | ✅ |

## 2. 远端单测门禁 `test_e2e_v7_unified.py`

```
test_01_v63_exact_backward_compat_and_code_sha ... ok
test_02_v7_run_id_sensitivity_and_thinking_budget_guard ... ok
test_03_soft_tier_primary_bit_exact_label_map_isolation ... ok
test_04_soft_tier_cross_frame_straddling_048_032_and_nested_object ... ok
test_05_soft_tier_cls_cache_isolation_and_dense_room_gate ... ok
test_06_soft_novel_monotonic_never_evicts_primary_and_dedups_m2 ... ok
test_07_v7_anchor_zoom_bridge_multi_anchor_disjoint_and_fallback ... ok
test_08_v7_fg_ranker_lifts_dense_gt_preserves_door_and_appearance_fallback ... ok
test_09_oracle_only_plus_dump_pool_dir_all_branches_and_full_anchors ... ok
test_10_redundant_030_fallback_skipped_when_soft_tier_active ... ok
----------------------------------------------------------------------
Ran 10 tests in 3.471s
OK   (exit 0)
```

命令：`TAB_DIR=/root/autodl-tmp/tab-agent PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud /root/autodl-tmp/tabenv/bin/python -m unittest .../tests/test_e2e_v7_unified.py -v`

## 3. Stage 1：Dev-250 Oracle-Only Zero-API Gate

- 启动：**2026-12-27 19:34:10**（日志头）/ kick 19:34:11（pid 1719），`AUTO_SHUTDOWN=0`，`--oracle_only --require_zero_api --dump_pool_dir ...`
- 完成：**约 20:37**（`results_e2e_v7_oracle250.jsonl` mtime 20:37；20:40:24 巡检看到 250 行 + 完成标记）
- 结束标记：`E2E_V7_ORACLE250_DONE`
- 对账行：`[e2e] RECONCILE planned=250 present=250 new_status={'oracle_only': 250}`；日志 **无 Traceback / 无 OOM**
- 汇总（逐字，`run_e2e_v7_oracle250.log` 末尾）：

```
=== E2E-v7 Stage 1 Oracle Gate Summary ===
n=250 | primary_ora@0.5=135 (54.00%) | raw_ora@0.5=145 (58.00%) | kept_ora@0.5=142 (56.80%)
avg_n_clusters=8.44 | n_pushed_over_4=43 | best_oracle_source_on_hits={'primary': 134, 'soft_tier': 5, 'm2_zoom': 2, 'subtype_union': 1}
E2E_V7_ORACLE250_DONE
```

### Gate 裁决：**FAIL → 不启动 Stage 2 → 关机**

| 条件 | 要求 | 实际 | 判定 |
|---|---|---|---|
| `n` | 250 | 250 | ✅ |
| `kept_ora@0.5` | ≥ 145（58.00%） | **142（56.80%）** | ❌ **差 3 条** |
| `avg_n_clusters` | ≤ 10.0 | 8.44 | ✅ |

按工单 §3「IF FAIL (`kept_ora@0.5 < 145` …) → DO NOT run Stage 2! → 立即 shutdown -h now」，**未启动 `run_e2e_v7_dev250.sh`**。

### 本地落盘（`tab_cloud\e2e_results\`）与校验

| 文件 | 字节 | MD5 | 校验 |
|---|---|---|---|
| `results_e2e_v7_oracle250.jsonl` | 210,632 | `cca127aea78a7f252e67371ac71adc70` | **250 行**合法 JSON（250 parsed / 0 bad）；`idx` 0–249 无重无漏；`status` = `oracle_only` 250/250 |
| `results_e2e_v7_oracle250.jsonl.manifest.json` | 4,375 | `f2593bc20f9cee71cf3dcda74650af5b` | 非空可读；`planned_ids` = 250；`run_id` = `4d12c29e7658a0bf` |
| `run_e2e_v7_oracle250.log` | 34,345 | `28fd2d8a29ae063e687d29a07c9d323a` | 含 `E2E_V7_ORACLE250_DONE`；无 Traceback、无 CUDA OOM |

- 本地复算：`primary@0.5=135`、`raw@0.5=145`、`kept@0.5=142`、平均 `n_clusters=8.436`，与远端汇总一致。
- 未拉取 `v7_pool_dev250/` 与 `imgs_v7_oracle250/`（工单要求除非 Antigravity 另行要求）。

## 4. Stage 2：Full Dev-250 E2E-v7

- **未运行**（Stage 1 门禁 FAIL）。`run_e2e_v7_dev250.sh` 未启动；无 `results_e2e_full250_v7.*` / `summary_e2e_v7.txt` 产物。

## 5. 关机确认

- **2026-12-27 20:41:18** 执行 `sync; shutdown -h now`（exit 0）
- **2026-12-27 20:41:51** `ssh_run.py check` 报 `NoValidConnectionsError: Unable to connect to port 20733 on 1.27.207.179`
- **状态：`CONFIRMED_OFFLINE`**（实例已离线、计费停止）

## 6. 交回 Antigravity 的诊断线索（仅事实，不含解读）

- 门禁差 3 条：`kept_ora@0.5=142` vs 目标 `145`；`raw_ora@0.5=145` 恰好等于 145，`primary_ora@0.5=135`。
- `avg_n_clusters=8.44` 满足 ≤10.0；`n_pushed_over_4=43`；命中来源 `{'primary': 134, 'soft_tier': 5, 'm2_zoom': 2, 'subtype_union': 1}`。
- 日志无 Traceback / OOM / 运行时错误（`new_status={'oracle_only': 250}`）。
