# CODEX_TASK_r1e_audit_r1r7 — 将已完成的 R1 与 R7 实测数据纳入单一事实审计脚本

## 1. 任务目标
扩展现有审计脚本 `tab_cloud/audit_r1_revision.py` 与单元测试 `tab_cloud/test_audit_r1_revision.py`，纳入已经完成拉回并通过完整性校验的 Phase A 两项实验：**R1**（推理对齐对照 + 独占阶段耗时与峰值显存剖析）与 **R7**（固定 24 帧同掩码组件消融含 `eq_min` 等簇数预算 + `k_frames ∈ {12, 24, 48}` 缩放）。必须保持 `schema_version = "1.0"` 且完整保留原有 13 个顶层键语义不变。

## 2. 严格文件白名单与禁令

**仅允许修改以下 2 个文件（纯 LF `\n`、UTF-8）**：
1. `tab_cloud/audit_r1_revision.py`
2. `tab_cloud/test_audit_r1_revision.py`

**严格禁令**：
- 严禁修改任何结果文件、`paper/*`、`TAB-Agent/*`、`tab_cloud/run_*.sh`、`tab_cloud/e2e_harness_eval.py`、`tab_cloud/test_r1_gpu_scripts.py` 或 `tab_cloud/test_view_consensus.py`。
- 严禁调用 `C:\Users\K1wii\Work\tabenv\Scripts\python.exe` 或申请沙盒提权（Stage 5 由 Antigravity 运行单测与复算）。
- 严禁执行 `git commit` / `git push` 或连接 AutoDL。

## 3. 真实输入文件路径与核对要点
所有路径相对于 `tab_cloud/`（即 `ROOT`）：
1. **R1**：
   - `e2e_results/r1_confound_nothink640/results.jsonl`（250 行，`idx` 0–249 无重无漏，`required_full=True`）
   - `e2e_results/r1_confound_nothink640/results.jsonl.manifest.json`（`run_id=c2b5d4311c9d7e7f`）
   - `e2e_results/run_r1_full.log`（注意位于 `e2e_results/` 根下，不在子目录中！用现有 `log_usage` 或兼容正则读取 `TOTAL in=... out=...`、`usage_lines`、`retry_lines`、`wall_clock_h`）
   - R1 每行关键字段：`pred_bbox`, `oracle_iou`, `pred_iou_single_view`, `pred_iou_pre_refine`, `pred_iou`, `pass1_conf`, `dual_view_triggered`, `dual_view_disagreed`, `rescue_triggered`, `rescue_succeeded`, `stage_timings`, `peak_vram_mb`, `status`。
2. **R7**：
   - `e2e_results/r7_frontend_ablation/components/cached_parse/components_k24.jsonl`（+ `.manifest.json`）
   - `e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k12.jsonl`（+ `.manifest.json`）
   - `e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k24.jsonl`（+ `.manifest.json`）
   - `e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k48.jsonl`（+ `.manifest.json`）
   - R7 每行结构：`idx`, `scene_id`, `type`, `n_masks`, `min_c`, `frame_ids`, `variants`（components 含 `aabb_union`, `vc_full`, `vc_no_mutex`, `vc_no_depth`, `vc_containment`；k_scale 含 `aabb_union`, `vc_full`）；每个 variant 含 `n_clusters`, `oracle_iou`, `oracle_iou_eq_min`, `oracle_iou_at_k`（键 `'5'`, `'10'`, `'14'`）。

请先读 `tab_cloud/audit_r1_revision.py` 与 `tab_cloud/e2e_results/run_r1_full.log` 开头和结尾，确认与现有 `Archive`、`log_usage`、`paired`、`binary`、`continuous`、`dev_metrics` 完美衔接。

## 4. `tab_cloud/audit_r1_revision.py` 精确新增规格

### 4.1 顶层键 `r1_confound_and_profiler`
- `coverage`: 使用现有 `coverage(r1_rows)`（严格要求 250 行与 `dev` 对齐）
- `manifest_run_id`: 来自 `results.jsonl.manifest.json`
- `config_overrides`: `{"TAB_THINKING": 0, "TAB_IMG_MAX_SIDE": 640, "TAB_API_MAX_TOKENS": 1024, "TAB_GEN_TEMPERATURE": 0, "TAB_FORCE_MULTI_IMAGE": 1, "profile_stages": True}`
- `metrics`: `dev_metrics(dev, r1_scores)`（与现有 `version_history` 口径完全一致，含 `acc50`, `acc25`, `miou`, `unique50`, `multiple50`, `unique25`, `multiple25` 等）
- `paired`:
  - `"R1 vs TAB-Base"`: `paired(dev, r1_scores, tab, True)`
  - `"R1 vs v6.3"`: `paired(dev, r1_scores, v63, True)`
  - `"R1 vs TAB-Official"`: `paired(dev, r1_scores, official, True)`
- `stage_timings`:
  - 校验 250/250 行均存在完整 8 个非负有限键：`t_parse_api_s`, `t_sam3_s`, `t_vc_cluster_s`, `t_fusion_bev_s`, `t_reason_api_s`, `t_core_refine_s`, `unattributed_s`, `query_total_s`。
  - 校验每行 `sum_exclusive <= query_total_s + 1e-3`（若越界抛 `ValueError`）。
  - 为每个键记录 `mean`, `p50`, `p95`, `max`, `sum_s`, `share_pct`（`100 * sum_s / sum_query_total_s`）。
- `peak_vram_mb`:
  - 校验 250/250 行均为有限非负数值，记录 `mean`, `p50`, `p95`, `max`, `min`。
- `token_accounting`:
  - 使用 `archive` 记录 `run_r1_full.log` SHA-256 并提取 `calls`, `input_tokens`, `output_tokens`, `total_tokens`, `retry_lines`, `wall_clock_h`（无明确起止时间则 `null`）。注意先核实 `run_r1_full.log` 的实际行格式再解析！若 `run_r1_full.log` 使用 `[usage]` 行，兼容现有 `log_usage`；否则针对其实际格式精确提取并在单测覆盖。
  - 计算 `compute_sum_h`（来自 250 条 `query_total_s` 求和 / 3600）、`mean_elapsed_s`, `p50_elapsed_s`, `p95_elapsed_s`。
  - 计算相对 `TAB-Base` 与 `v6.3` 的倍率：`calls_ratio_vs_base`（`base_calls / r1_calls`）、`input_savings_vs_base`（`base_in / r1_in`）、`output_savings_vs_base`（`base_out / r1_out`）、`speedup_vs_base_mean`、`speedup_vs_base_median`、`speedup_vs_v63_mean`、`savings_factor`（`{"1": ..., "4": ..., "6": ...}`，按 `C(r) = T_in + r * T_out`）。
- `backend_diagnostics`:
  - `pass1_conf_counts`: 按 `pass1_conf` 统计（缺失标 `'absent'`，字面 `'none'` 保留）。
  - `dual_view_triggered`, `dual_view_disagreed` 计数。
  - `sv_acc50_hits`, `sv_acc50`, `pre_refine_acc50_hits`, `pre_refine_acc50`, `final_acc50_hits`, `final_acc50`。
  - `cond_pre_refine`: 对 `unique` 和 `multiple` 分别统计 `oracle50_n`, `pre_refine_hits`, `pre_refine_rate`（`pre_refine_hits / oracle50_n`）。
  - `rescue_triggered`, `rescue_succeeded`。

### 4.2 顶层键 `r7_frontend_ablation`
- 校验全部 4 个 JSONL 均满 250 行、`idx` 0–249 无重无漏并对齐 `dev` 的 `(idx, scene_id)`，同时把 4 个 JSONL 与 4 个 `.manifest.json` 纳入 `archive.sources`。
- `components`:
  - `manifest_run_id`: 来自 `components_k24.jsonl.manifest.json`。
  - `n_masks_zero_count`, `n_masks_zero_idxs`（排序整数列表）。
  - `variants`: 对 `("aabb_union", "vc_full", "vc_no_mutex", "vc_no_depth", "vc_containment")` 各自计算：
    - `top14`: `{"oracle50", "oracle50_hits", "oracle25", "oracle25_hits", "miou"}`
    - `eq_min`: `{"oracle50", "oracle50_hits", "oracle25", "oracle25_hits", "miou"}`
    - `at_k5_oracle50`, `at_k10_oracle50`, `mean_n_clusters`
  - `paired_vs_vc_full`: 对其余 4 个变体（`aabb_union`, `vc_no_mutex`, `vc_no_depth`, `vc_containment`），分别计算 `vc_full - variant` 在 `top14` 与 `eq_min` 上的：
    - `oracle50`: `binary(dev, vc >= 0.5, other >= 0.5)`
    - `oracle_iou`: `continuous(dev, vc, other)`
- `k_scale`:
  - `by_k`: 对 `"12"`, `"24"`, `"48"` 各自记录 `manifest_run_id`, `mean_n_masks`, 及 `aabb_union` 与 `vc_full` 的：
    - `oracle50`, `oracle50_hits`, `oracle25`, `oracle25_hits`, `miou`, `unique50`, `multiple50`, `unique25`, `multiple25`, `eq_min50`, `mean_n_clusters`。
  - `paired_vc_transitions`: 对 `("24_vs_12", "48_vs_24", "48_vs_12")` 计算 `vc_full` 的：
    - `oracle50`: `binary(dev, hi >= 0.5, lo >= 0.5)`
    - `oracle25`: `binary(dev, hi >= 0.25, lo >= 0.25)`
    - `oracle_iou`: `continuous(dev, hi, lo)`
  - `paired_vc_vs_aabb_by_k`: 对 `"12"`, `"24"`, `"48"` 计算 `vc_full - aabb_union` 的 `oracle50` (`binary`), `multiple50` (`binary` on `multiple` subset), `oracle_iou` (`continuous`)。

### 4.3 `limitations.notes` 与 `render(report)` 更新
- 更新 `limitations.notes` 中旧句 `"No stage timings, reasoning split, failed-call tokens, peak VRAM or invoice."`，明确区分：`R1` 现已记录独占阶段耗时与峰值显存（其余历史 run 仍无）；仍无推理/正文 Token 拆分、失败重试计费明细与实际账单。
- 在 `render(report)` 顶部表格区追加简洁的 `R1 confound & profiler` 与 `R7 frontend ablation` 摘要表，随后仍完整输出全量树状字段。

## 5. `tab_cloud/test_audit_r1_revision.py` 精确新增测试
保留全部既有 13 个测试不变，新增至少 3 个纯 CPU 合成测试：
1. `test_r1_stage_timings_vram_and_cost`: 验证独占阶段和校验（合法通过、超 `query_total_s + 1e-3` 抛 `ValueError`）、`peak_vram_mb` 统计、`C(r=1,4,6)` 与 `share_pct` 计算、以及日志缺失 `wall_clock_h` 时保持 `None`。
2. `test_r7_components_top14_vs_eq_min`: 验证 `components_k24` 中 `top14` 与 `eq_min` 指标分离正确、`n_masks_zero_idxs` 准确、缺行/重复 `idx` 抛 `ValueError`。
3. `test_r7_k_scale_transitions`: 验证 `k_scale` 的 `24_vs_12` / `48_vs_24` / `48_vs_12` 配对差分方向（高 `k` 减低 `k`）与 `vc_full - aabb_union` 的 `multiple50` 计算准确。

## 6. 交付要求
将简洁交付报告写入 `tab_cloud/ops/codex_tasks/CODEX_REPORT_r1e_audit_r1r7.md`，列出 Status（DONE/BLOCKED/FAILED）、改动摘要、静态检查（UTF-8 / LF / 语法）与待 Antigravity Stage 5 执行的命令。完成后结束，不做任何 Git 或云端操作。
