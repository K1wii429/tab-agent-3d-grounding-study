# CODEX_TASK_r1a_audit — Round-1 审稿大修单一可信源审计脚本与单元测试

## 1. 任务目标
编写纯 CPU、IEEE `float64` 全精度的审计复算脚本 `tab_cloud/audit_r1_revision.py` 及配套单元测试 `tab_cloud/test_audit_r1_revision.py`，直接从已归档的 JSONL / manifest / log 计算并输出结构化 JSON（`tab_cloud/e2e_results/audit_r1_revision.json`）与可读文本报告（`tab_cloud/e2e_results/audit_r1_revision.txt`），作为后续图表重绘（`r1b_figures`）与主稿大修（`r1d_manuscript`）的单一可信源。

## 2. 严格文件白名单与禁令

**仅允许创建或修改以下文件**：
1. `tab_cloud/audit_r1_revision.py`（纯 Python stdlib + `numpy`，不要依赖 `scipy`；纯 LF 换行；UTF-8）
2. `tab_cloud/test_audit_r1_revision.py`（使用 stdlib `unittest`；纯 LF 换行；UTF-8）
3. `tab_cloud/e2e_results/audit_r1_revision.json`（仅在运行环境具备 Python 时生成；若沙盒无 Python，留待 Antigravity Stage 5 运行生成）
4. `tab_cloud/e2e_results/audit_r1_revision.txt`（同上）

**严格禁止**：
- 修改、删除或重命名任何历史归档 `.jsonl`、`.manifest.json`、`.log`、`anno_*.json`、`holdout_data/*`、`data_nr3d/*`、`paper/*`、`test_view_consensus.py`、`audit_validation_suites.py`、`run_*.sh`。
- 执行 `git commit` 或 `git push`，或连接 AutoDL / 读取 SSH 凭据。
- 使用 `suite_a_clustering_aabb_vs_vc.jsonl`（该文件为 0 行空文件！必须显式读取 `suite_a_full_clustering_aabb_vs_vc.jsonl`）。
- 对连续型指标 `mIoU` 调用 McNemar 检验！
- 将缺失字段当作 `0` 或将 `sum(elapsed_s)` 冒充精确 `wall_clock_h`！

注：本机 `C:\Users\K1wii\Work\tabenv\Scripts\python.exe` 位于 Codex 沙盒 ACL 之外。**严禁**尝试调用 `tabenv`，也**严禁**申请沙盒提权！请直接用 PowerShell `Get-Content` / `Select-String` 查看必要的源码与文件片段，专注把 `tab_cloud/audit_r1_revision.py` 与 `tab_cloud/test_audit_r1_revision.py` 写得严谨、零语法错误、无外部 `scipy` 依赖；Stage 5 将由 Antigravity 使用 `tabenv` 独立运行全量测试并生成 `audit_r1_revision.json` 与 `audit_r1_revision.txt`（本任务中 `CODEX_REPORT_r1a_audit.md` 由外层 `invoke_codex.py -o` 自动写入，你只需返回最终 Markdown 总结）。

### 已预核实的精确字段（无需再探测 `tabenv`）
- `results_full250/results.jsonl`: `['idx','scene_id','object_id','object_name','query','type','gt_bbox','pred_bbox','iou','status','seconds']`
- `results_full250/usage.jsonl`: `['ts','in','out','total_in','total_out','calls']`
- `e2e_results/results_e2e_full250_v21.jsonl`: `['idx','scene_id','target_cls','anchors','n_clusters','pick','oracle_iou','pred_iou','pred_bbox','why','elapsed_s','type']`
- `e2e_results/results_e2e_full250_v63.jsonl` / `holdout` / `nr3d`: 含 `pred_iou_single_view`, `pred_iou_pre_refine`, `pred_iou_core_only`, `pred_iou`, `pred_iou_raw`, `oracle_iou`, `raw_oracle_iou`, `n_raw_clusters`, `n_clusters`, `anchors`, `explicit_anchors`, `pass1_conf`, `rescue_triggered`, `rescue_succeeded`, `status`, `elapsed_s`, `type`
- `manifest.json`: 顶层键 `['run_id','planned_ids','cfg']`（`cfg` 为配置字典，v6.3 含 51 键）
- `data_nr3d/nr3d_val_250_refined.json`: `['scene_id','object_name','object_id','description','easy_or_hard','dep_or_indep']`；精确 GT 与 `TAB-Official` 匹配请优先核查并使用 `data_nr3d/nr3d_250_with_gt.json` 与 `e2e_results/suite_c_nr3d/summary_suite_c_nr3d.txt` / `audit_validation_suites.py` 的 `audit_nr3d` 口径
- `holdout_data/scanrefer_holdout_250.json`: `['idx','scene_id','object_id','object_name','description','type','in_nr3d_scenes','ann_id','gt_bbox']`
- `e2e_results/run_v63.log`: 含 `START ... 2026-12-10 20:22:08` 与 `EXIT(rc=0) 2026-12-11 03:01:22`
- `suite_a_backend_{world,hbev}/results_*.jsonl`: `['idx','scene_id','arm','run_id','status','n_clusters','pick','pred_bbox','why','elapsed_s']`

## 3. 已核实的输入文件清单（相对 `tab_cloud/`）

- Dev-250 GT 与 `TAB-Official`：`anno_250_with_gt.json`（250 条，115 场景；含 `idx`, `scene_id`, `gt_bbox`, `type`, `description`, `paper_iou`）
- `TAB-Base`：`results_full250/results.jsonl`（250 条，耗时字段为 `seconds`）、`results_full250/usage.jsonl`、`run_full250.sh`
- Dev-250 历史版本（**严格逐一加载并记录覆盖率**）：
  - `e2e_results/results_e2e_full250_v21.jsonl`（250 条，full）
  - `e2e_results/results_e2e_full250_v31.jsonl`（151 条，**partial**，缺新版字段！）
  - `e2e_results/results_e2e_full250_v43.jsonl`（250 条，full）
  - `e2e_results/results_e2e_full250_v52.jsonl`（250 条，full）
  - `e2e_results/results_e2e_full250_v60.jsonl`（250 条，full）
  - `e2e_results/results_e2e_full250_v61.jsonl`（250 条，full）
  - `e2e_results/results_e2e_full250_v62.jsonl`（250 条，full）
  - `e2e_results/results_e2e_full250_v63.jsonl`（250 条，full）
  - `e2e_results/smoke_v64_16.jsonl`（16 条，**smoke**）
- Manifest 与运行日志：
  - `e2e_results/results_e2e_full250_v63.jsonl.manifest.json`、`e2e_results/run_v63.log`、`run_e2e_v63.sh`
  - `e2e_results/suite_b_holdout/results_e2e_holdout.jsonl.manifest.json`、`e2e_results/suite_b_holdout/run_suite_b_e2e.log`
  - `e2e_results/suite_c_nr3d/results_e2e_nr3d.jsonl.manifest.json`、`e2e_results/suite_c_nr3d/run_suite_c_e2e.log`
- Suite A `[A2]`（**显式 full 文件**）：`e2e_results/suite_a_full_clustering_aabb_vs_vc.jsonl`（250 条）
- Suite A `[A1]` 2×2：`e2e_results/suite_a_backend_world/results_world_notbl.jsonl`、`e2e_results/suite_a_backend_hbev/results_hbev_notbl.jsonl`、`e2e_results/suite_a_backend_world/results_world_tbl.jsonl`、`e2e_results/suite_a_backend_hbev/results_hbev_tbl.jsonl`
- Suite B Holdout-250：`holdout_data/scanrefer_holdout_250.json`（250 条，26 场景，`in_nr3d_scenes` 布尔字段）、`e2e_results/suite_b_holdout/results_e2e_holdout.jsonl`
- Suite C Nr3D-250：`data_nr3d/nr3d_val_250_refined.json`（250 条，99 场景；请核查实际字段名如 `difficulty`/`hardness`, `view_dep`/`is_view_dep`, `scene_id`, `gt_bbox`, `target_id` 或复用 `audit_validation_suites.py` 中的 `audit_nr3d` 解析逻辑！）、`e2e_results/suite_c_nr3d/results_e2e_nr3d.jsonl`

**复算函数复用规范**：可 `import audit_validation_suites as avs` 复用 `is_valid_bbox`, `iou_3d_exact`, `mcnemar_exact`, `scene_clustered_bootstrap_binary`, `interaction_2x2_bootstrap`, `match_nr3d_id`, `is_directional_query`（确保与现有审计完全一致）。对 Nr3D 判定 `dev_overlap` vs `unseen` 时，集合取 Dev-250 `anno_250_with_gt.json` 的 `scene_id`。

## 4. `audit_r1_revision.json` 必须包含的 12 个顶层键（`schema_version: "1.0"`）

1. `schema_version`: `"1.0"`
2. `sources`: 每个输入文件的相对路径、SHA-256、字节数、行数、唯一 `idx` 数。对所有标为 `required_full` 的文件强制校验：空文件（0 行）、缺行、重复 `idx` 立即抛 `ValueError`！
3. `coverage`: 各切分（`dev_base`, `dev_v63`, `holdout_e2e`, `nr3d_e2e` 及所有版本）的 `n_observed`, `n_expected`, `coverage`, `evaluation_scope`（`full_250` / `partial` / `smoke`）, `comparable_to_full250`（bool）, `status_counts`（统计 `ok`, `no_clusters`, `inv_box` 等）。
4. `paired_statistics`: Dev-250 上 `E2E-v6.3` vs `TAB-Base` 及 vs `TAB-Official`：
   - 二值指标（`acc50`, `acc25`, `unique50`, `multiple50`）：`a_hits`, `b_hits`, `n`, `a_pct`, `b_pct`, `diff_pp`, `b_wins`（a对b错）, `c_wins`（b对a错）, `mcnemar_exact_p`, `scene_boot_ci95_pp`（`B=10000, seed=42`）。
   - 连续指标 `miou`：`a_mean`, `b_mean`, `diff`, `scene_boot_ci95`, `scene_signflip_perm_p`（**按 `scene_id` 整体翻转符号**，`B=10000, seed=42`，绝不对 `mIoU` 用 McNemar！）。
   - `mde_80pct_power`: 按双侧 `alpha=0.05`、80% 统计功效计算的配对二值最小可检测效应（使用正态近似 `z_alpha=1.95996, z_beta=0.84162` 基于观测不一致比例 `p_disc = (b+c)/n`，同时显式记录 `alpha`, `power`, `two_sided`, `p_disc`, `note`）。
5. `cluster_diagnostics`:
   - 强制校验 `overlap = set(dev_scenes) & set(holdout_scenes)` 为空（非空直接抛 `AssertionError`）。
   - Dev-250（115 场景）与 Holdout-250（26 场景）各自的 `n_queries`, `n_scenes`, `min/mean/max_q_per_scene`, `icc`（二值 `@0.5` 单因素 ANOVA 组内相关系数）, `deff`（`1 + (m_bar - 1) * max(icc, 0)`，同时记录原始 `icc` 及 Kish-style/不平衡簇大小校正 `m_eff`）, `n_eff`。
   - Holdout `@0.5` 的 Wilson 95% CI 与场景聚类 Bootstrap 95% CI（`B=10000, seed=42`）。
   - `Holdout - Dev` `@0.5` 非配对比较：并列 `iid_z_test`（仅供对照历史数值 `z=-0.911, p=0.3621`）与主检验 **`scene_clustered_bootstrap`**（`diff_pp`, `ci95_pp`, `two_sided_p`）。
   - Holdout `18` 个 `in_nr3d_scenes=True`（`n=182`）vs `8` 个 `in_nr3d_scenes=False`（`n=68`）：同时报告 **query-weighted** 与 **scene-weighted** 均值差、场景聚类 Bootstrap 95% CI，以及**以场景为置换单位**的双侧置换检验 p 值（`B=10000, seed=42`，注明可交换性假设与“非因果分层”）。
6. `version_history`: 按时间/版本顺序列出 `v2.1`, `v3.1`, `v4.3`, `v5.2`, `v6.0`, `v6.1`, `v6.2`, `v6.3`, `v6.4_smoke`；每行含 `n_observed`, `n_expected`, `coverage`, `evaluation_scope`, `comparable_to_full250`, `acc50`, `acc25`, `miou`, `unique50`, `multiple50`, `mean_elapsed_s`（缺失为 `null`）；单列配对 `v6.3 vs v6.2` 与 `v6.2 vs TAB-Official`、`v6.3 vs TAB-Official` McNemar 结果（标注 winner's-curse 风险）。
7. `suite_a`:
   - `a2_clustering`：显式读取 `suite_a_full_clustering_aabb_vs_vc.jsonl`（校验 250 条）；`AABB-Union` 与 `View-Consensus` 的 `oracle50`, `oracle25`, `oracle_miou`, `mean_clusters`, 精确 McNemar 与场景聚类 CI。
   - `a1_backend_2x2`：4 个 cell（`world_notbl`, `hbev_notbl`, `world_tbl`, `hbev_tbl`）的 `@0.5`, `@0.25`, `mIoU`, `dir@0.5`, `non_dir@0.5`；**全部 5 组 cell 对比**（`hbev_notbl vs world_notbl`, `world_tbl vs world_notbl`, `hbev_tbl vs world_tbl`, `hbev_tbl vs hbev_notbl`, `hbev_tbl vs world_notbl`）；**汇总主效应**（Heading-Up pooled：`0.5*((h10+h11)-(h00+h01))`；Table pooled：`0.5*((h01+h11)-(h00+h10))`，含场景聚类 95% CI 与符号翻转 p 值）；以及 `2x2` 交互效应与场景聚类 95% CI。
   - `a0_dual_view`：`SingleView (pre)` → `DualView (pre)` → `DualView+CoreRefine` 精确配对结果。
   - `holm_bonferroni`: 对两个显式声明的检验族分别计算 Holm-Bonferroni 校正 p 值：(a) `displayed_7_family`（`A2`, `hbev_notbl vs world_notbl`, `world_tbl vs world_notbl`, `hbev_tbl vs world_notbl`, `2x2` 交互不计二值则改为 `hbev_tbl vs hbev_notbl`, `hbev_tbl vs world_tbl`, `A0 DV vs SV` — 清晰列出每个检验名与原始 p/校正 p！）；(b) `primary_3_confirmatory`（`A2 VC vs AABB`, `A1 hbev_tbl vs world_notbl`, `A0 DV vs SV`）。
8. `refinement`:
   - Dev-250 与 Holdout-250 严格互斥的 **pre-refine vs post-refine** 阶段分解（`ALL`, `unique`, `multiple`）：分别给出 `oracle50`, `oracle25`, `hit_pre`, `be_or_ref_miss_pre`, `core_refine_cross_threshold_rescues`（含具体 `idx` 列表，校验 Dev `idx=1` 与 Holdout `idx=88`！）, `core_refine_cross_threshold_regressions`, `hit_final`, `topk_truncated`, `tightness_025_050`, `frontend_miss_lt025`, `zero_cluster`，保证 **`hit_pre + be_or_ref_miss_pre == oracle50`** 与总行数严格闭合（用内部 assert 验证！）。
   - `rescue_triggered` / `rescue_succeeded` 统计（Dev-250、Holdout-250、Nr3D-250），以及 `pass1_conf` 全量缺失率与分布摘要。
   - `no_active_rescue_counterfactual`: 显式输出 `null` 与原因（JSONL 无反事实字段）。
9. `token_accounting`:
   - 解析 `TAB-Base`（`results_full250/usage.jsonl` + `results.jsonl` 的 `seconds` 字段）和 `E2E-Frozen` Dev/Holdout/Nr3D（`run_*.log` 中全部 `[usage]` 行与最终 `TOTAL` 行，同时统计日志中的 `读超时/异常` 重试行数并注明无法判断失败重试是否消耗计费 token！）。
   - 输出 `calls`, `input_tokens`, `output_tokens`, `total_tokens`, `input_ratio_vs_base`, `output_ratio_vs_base`, `total_ratio_vs_base`。
   - **明确定义定价公式** `C(r) = T_input + r * T_output`（`r` 为输出单价相对输入单价的倍数，`r in {1, 4, 6}`），输出各运行相对 `TAB-Base` 的 `C(r)` 节省倍数 `C_base(r) / C_run(r)`。
   - 区分 `compute_sum_h`（累计查询耗时 `sum(elapsed_s)/3600`）与 `wall_clock_h`（仅从日志起止时间戳解析得出；若日志缺起止时间戳则置 `null` 并写原因）。
   - 对未记录字段统一显式置 `null` 并附 `reason`：`reasoning_tokens_split`, `retry_failed_tokens`, `stage_timings`, `peak_vram_mb`, `billed_usd`。
10. `geo_refine`:
    - 在 Dev-250 上离线对比 `TAB-Base` 与 `E2E-v2.1` / `E2E-v6.3` 的分支策略：
      - `standard_e2e`（`IoU>=0.50 -> B_e2e`, `[0.30,0.50) -> avg`, `<0.30 -> B_tab`）
      - `swap_tab`（`IoU>=0.50 -> B_tab`, `[0.30,0.50) -> avg`, `<0.30 -> B_tab`）
      - `swap_avg`（`IoU>=0.50 -> avg`, `[0.30,0.50) -> avg`, `<0.30 -> B_tab`）
      - `always_avg`（双方都有框则无条件平均）
    - 阈值敏感性网格：`(low, high)` 取 `(0.20, 0.40), (0.25, 0.45), (0.30, 0.50), (0.35, 0.55), (0.40, 0.60)`。
    - 解释为何 `v2.1` 与 `v6.3` 的 `unique@0.5` 同为 `64.13% (59/92)`：统计 `IoU>=0.50`、`[0.30,0.50)`、`<0.30` 三分支样本数、命中数及两版本在 `unique` 上的交集/差异条数（`idx` 列表）。
    - 标注 `out_of_sample_validated: false`（仅 Dev-250）。
11. `nr3d`:
    - 复算并对齐 `overall`, `easy`, `hard`, `dep`, `indep`, `dev_overlap`, `unseen` 的 `OfficialMatch`（含 Wilson 95% CI）、`IoU@0.5`、`IoU@0.25`、`mIoU` 与 `conversion_rate = iou50 / official_match`。
    - `indep` vs `dep`（以及 `easy` vs `hard`）诊断：`mean_n_clusters`, `at_cap_14_rate`, `raw_gt_14_trunc_rate`, `has_anchors_rate`, `has_explicit_anchors_rate`, `no_clusters_count`。
12. `configuration_diff`:
    - 读取三份 `manifest.json` 的全部配置键（union），列出共同键数、值一致键数与差异键明细（如 `dual_view_always: null vs false`）。
    - 解析 `run_full250.sh` 与 `run_e2e_v63.sh` 中的 `export TAB_THINKING=`, `export TAB_IMG_MAX_SIDE=`, `export TAB_API_MAX_TOKENS=` 行，输出显式对照表（标明来源行号与 `e2e_harness_eval.py` / `gt_b4_harness.py` 局部覆写说明）。
13. `limitations`: 明确列出数据层面的所有 `null` 项与未配对局限，绝不隐藏或臆测。

## 5. `tab_cloud/test_audit_r1_revision.py` 必须覆盖的测试（`T01`–`T09`）
使用临时目录（`tempfile.TemporaryDirectory`）构造合成测试数据，覆盖：
- `T01`: Suite A 显式加载 full 文件且校验 250 条唯一 `idx`（非空且不误选 0 行空文件）。
- `T02`: 传入 0 行空 JSONL 时抛出明确 `ValueError`。
- `T03`/`T04`: `coverage` 正确标记 `partial`（`151/250`, `comparable_to_full250=False`）与 `smoke`（`16/250`, `comparable_to_full250=False`）。
- `T05`: 配对校验在 `scene_id` 或 `idx` 不一致时抛错；Holdout 与 Dev 存在场景重叠时抛 `AssertionError`。
- `T06`: 缺失字段在输出中保留 `None`（JSON `null`），绝不静默转为 `0` 或 `0.0`。
- `T07`: 合成 `discordant pairs` 精确核验 `mcnemar_exact`（如 `b=7, c=0 -> 0.015625`）与 `mde_80pct_power`。
- `T08`: 合成聚类数据核验场景聚类 Bootstrap 固定 seed 可复现、同场景整体重采样、场景级符号翻转置换检验不调用 McNemar。
- `T09`: 合成 p 值数组核验 Holm-Bonferroni 单调性与精确调整值（如 `[0.0001, 0.0019, 0.0156, 0.0357]`）。
- `T10`: 核验定价公式 `C(r) = T_in + r * T_out`（确认 `r=6` 时输出权重是输入的 6 倍，非反向）。

## 6. 交付要求
- `CODEX_REPORT_r1a_audit.md` 列出：Status（DONE / BLOCKED / FAILED）、修改文件清单、因沙盒限制未执行而需 Antigravity 在 Stage 5 执行的命令、任何在读取仓库真实字段时发现的差异或假设说明。
- 所有 `.py` 文件保持纯 LF 换行与 UTF-8 编码。
