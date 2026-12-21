# CODEX_TASK_r1b_figures — 基于审计 JSON 的图表全面大修重绘

## 1. 任务目标
改写 `paper/generate_figures.py`，使其**严格从已验收的单一可信源 `tab_cloud/e2e_results/audit_r1_revision.json`**（`schema_version == "1.0"`）读取全部统计指标与错误分解数字，消除硬编码数字与过强标注，输出适合 ACL / EMNLP Main / CoRL 的 300 DPI PNG + PDF 图表。

## 2. 严格文件白名单与禁令

**仅允许修改**：
1. `paper/generate_figures.py`（纯 LF 换行；UTF-8）

**严格禁止**：
- 修改任何 `tab_cloud/*`、`TAB-Agent/*`、`paper/*.md` 或任何历史归档文件。
- 自行重新读取 `results_*.jsonl` 计算指标（`fig5` 定性原图 PNG/JPG 路径除外）。
- 在脚本中硬编码已存在于 `audit_r1_revision.json` 的统计数字；若必需字段缺失必须抛 `KeyError`/`ValueError` 显式失败。
- 调用 `C:\Users\K1wii\Work\tabenv\Scripts\python.exe` 或申请沙盒提权（Stage 5 由 Antigravity 运行 `generate_figures.py` 并直接肉眼检查全部 PNG）。
- 执行 `git commit` / `git push` 或连接 AutoDL。

## 3. `audit_r1_revision.json` 已核实的关键路径

- `audit['schema_version']` == `"1.0"`
- `audit['version_history']['versions']`：列表，按 `version`（`'v2.1'`, `'v4.3'`, `'v5.2'`, `'v6.3'` 等）取值，含 `acc50`, `acc25`, `miou`, `unique50`, `multiple50`, `mean_elapsed_s`, `comparable_to_full250`
- `audit['paired_statistics']['v6.3 vs TAB-Base']` 与 `['v6.3 vs TAB-Official']`：含 `acc50`, `acc25`, `miou`, `unique50`, `multiple50`（其中 `acc50['b_pct']` 为 TAB-Base/Official，`acc50['a_pct']` 为 v6.3）
- `audit['suite_a']['a2_clustering']`：`AABB-Union`, `View-Consensus`, `vc_vs_aabb`
- `audit['suite_a']['a1_backend_2x2']`：`cells`（`world_notbl`, `hbev_notbl`, `world_tbl`, `hbev_tbl`），`contrasts['hbev_tbl vs world_notbl']`，`interaction`（`interaction_pp`, `ci95_pp`）
- `audit['suite_a']['a0_dual_view']`：`single_view_pre`, `dual_view_pre`, `dual_view_core_refine`, `dv_vs_sv`
- `audit['suite_a']['holm_bonferroni']['primary_3_confirmatory']` 与 `['displayed_7_family']`
- `audit['refinement']['dev_v63']` 与 `['holdout_e2e']`：含 `ALL`, `unique`, `multiple`，每项含 `n`, `oracle50`, `oracle25`, `hit_pre`, `be_or_ref_miss_pre`, `topk_truncated`, `tightness_025_050`, `frontend_miss_lt025`, `zero_cluster`, `hit_final`, `core_refine_cross_threshold_rescues`, `core_refine_cross_threshold_rescues_idx`
- `audit['geo_refine']['v2.1']['strategies']['standard_e2e']` 与 `audit['geo_refine']['v6.3']['strategies']['standard_e2e']`：`acc50`, `acc25`, `miou`
- `audit['token_accounting']`：`dev_base`, `dev_v63`, `holdout_e2e`, `nr3d_e2e`，含 `calls`, `input_tokens`, `output_tokens`, `total_tokens`, `compute_sum_h`, `wall_clock_h`, `savings_factor`（键为 `'1'`, `'4'`, `'6'`）
- `audit['nr3d']['TAB-Official']` 与 `['E2E-Frozen']`：含 `overall`, `easy`, `hard`, `dep`, `indep`, `dev_overlap`, `unseen`，每项含 `n`, `official_match`, `official_match_wilson_ci95`（`[lo, hi]`，0~1 比例）
- `audit['cluster_diagnostics']`：`holdout['acc50']`, `holdout['n_scenes']`, `dev['acc50']`

注：所有 JSON 比率均为 0–1 小数（除 `*_pct` 与 `*_pp` 外），绘图时乘 `100.0` 转为百分比！注意避免除零与标签碰撞。

## 4. 逐图修改要求

1. **`fig1_method_architecture`**（范式解耦与架构图）：
   - 左框与右上框数字动态取自 `audit`（Dev-250 `TAB-Base` 耗时/调用数、`Suite A` `[A2]` 增益与 `p` 值、Geo-Refine `v6.3` `46.80%` 与 `p` 值）。
   - 右下 `E2E-Frozen (Standalone)` 框 4 行文字保持紧凑、绝不贴边溢出，**主加速比仅写配对 Dev-250 的 `6.40x`**（严禁出现跨切分 `9.55x`），明确展示总 token 节省 `21.5x`：
     - `Dev: 42.40% (mult +5.70pp)`
     - `6.40x faster | 81.7x fewer calls`
     - `Holdout (26 unseen): 38.40%`
     - `Nr3D: 58.40% (easy 72.1% tie)`
   - `[A1]` 标注同步改为 `CI [-5.11, +5.04]pp`，删除过度绝对的“Orthogonal”断言。

2. **`fig2_suite_a_causal_ablations`**（Suite A 全量 250 因果消融）：
   - 三个子图全部由 `audit['suite_a']` 动态驱动。
   - Panel (b) `[A1]` 标注箱改为克制表述：`Total gain: +7.60pp (+27/-8, p=0.0019)` + 第二行 `2x2 Interaction: +0.00pp, CI [-5.11, +5.04]pp`（去掉 `Orthogonal Additive` 绝对化断言）。

3. **`fig3_scanrefer_pareto_and_errors`**（Pareto 前沿与严密阶段分解）：
   - Panel (a)：Dev-250 配对 `v2.1, v4.3, v5.2, v6.3`, `TAB-Base`, `Geo-Refine (v2.1)`, `Geo-Refine (v6.3)` 全部从 `audit` 动态读取（`TAB-Official` 纸面 `46.4%` 与释放 `45.20%` 参考线保留）。确保标注无重叠、legend 不压数据点。
   - Panel (b)：严格消费 `audit['refinement']['dev_v63']` 与 `['holdout_e2e']` 的 **pre-refine 互斥分桶**：
     - `Hit@0.5 (Pre-Refine)` = `hit_pre`
     - `Backend Miss (Pre, Oracle>=0.5)` = `be_or_ref_miss_pre`
     - `Top-14 Truncated (Raw>=0.5)` = `topk_truncated`
     - `Coarse Extent (0.25<=Oracle<0.5)` = `tightness_025_050`
     - `Frontend Miss / Zero Cl. (<0.25)` = `frontend_miss_lt025 + zero_cluster`
     - 内部 `assert` 校验每根柱子 5 个分桶之和精确等于 `n`（100.0%），且 `hit_pre + be_or_ref_miss_pre == oracle50`！
     - 柱顶条件准确率标注改为：`Pre 95.8%\n(+1 ref)`, `Pre 69.0%\n(+1 ref)`, `Pre 88.2%`, `Pre 68.5%\n(+1 ref)`（由 `hit_pre / oracle50` 和 `core_refine_cross_threshold_rescues` 动态计算，仅当 rescue > 0 时追加 `(+k ref)`）。

4. **`fig4_nr3d_and_cost_ledger`**（Nr3D 迁移与完整输入/输出 Token 账单）：
   - Panel (a)：动态读取 `audit['nr3d']`，在 `TAB-Official` 与 `E2E-Frozen` 每根柱子上叠加 **Wilson 95% 置信区间误差棒**（`yerr` 按 `[val - lo, hi - val]` 计算，非负校验！）；蓝色标注框从 `Zero Overfitting: Unseen +1.9pp > Dev` 改为 **`No Observed Drop\n(Unseen vs Dev, n=40)`**，注意明确 `unseen` 是相对 ScanRefer Dev-115。
   - Panel (b)：保持 4 根对数柱 `TAB-Base (Dev)`, `E2E (Dev)`, `E2E (Holdout)`, `E2E (Nr3D)`，标注配对 Dev 节省倍数 **`81.7x fewer\n(paired Dev)`**（指向蓝色 Dev 柱，不用跨切分 Holdout 柱作为主倍数！）。
   - Panel (c)：**核心大修项（R8）**！改为并列双柱（Grouped Log-Scale）或清晰的堆叠柱，同时显示 **Input Tokens** 与 **Output/Thinking Tokens**：推荐 **对数坐标并列双柱**（每组 2 根窄柱：Input 深色、Output/Thinking 琥珀/橙色，避免对数坐标堆叠柱产生视觉比例误导！），并在柱顶清晰标出 `103.0M` / `1.3M`、`1.9M` / `2.9M`、`1.8M` / `2.6M`、`2.1M` / `3.2M`（单位 M），配合醒目但简洁的标注框显示 **配对 Dev 总 Token 省 `21.5x`（`C(r=4): 7.9x`）** 以及 **Output Token 为 Base 的 `2.22x`**。

5. **`fig5_qualitative_heading_bev`**：保持现有定性图逻辑不变。

## 5. 交付要求
- 仅改动 `paper/generate_figures.py`（纯 LF、UTF-8）。
- 在最终回复中列出所有读取的 JSON 字段路径、动态校验 `assert`、以及因沙盒限制留待 Antigravity Stage 5 执行的运行与视觉检查命令。
