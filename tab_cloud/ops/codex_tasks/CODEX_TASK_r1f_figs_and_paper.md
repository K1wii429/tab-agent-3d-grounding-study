# CODEX_TASK_r1f_figs_and_paper — 将已完成的 R1 与 R7 实测数据合入图表、主稿与可复现附录

## 1. 任务目标
基于已经完成并通过 Stage 5 验收的单一事实来源 `tab_cloud/e2e_results/audit_r1_revision.json`（含新增顶层键 `r1_confound_and_profiler` 与 `r7_frontend_ablation`，总计 15 个顶层键），更新论文绘图脚本、主稿与可复现附录，使 **R1**（推理对齐对照 + 独占阶段耗时与峰值显存剖析）与 **R7**（固定 24 帧同掩码组件消融含 `eq_min` + `k_frames ∈ {12, 24, 48}` 缩放）作为正式完成的实证结果进入论文。**仅保留 R2（本地 `Qwen/Qwen3-VL-32B-Instruct`）为待 80 GB 云端执行协议，绝不虚构任何 R2 结果。**

## 2. 严格文件白名单与禁令

**仅允许修改以下 3 个文件（全部纯 LF `\n`、UTF-8）**：
1. `paper/generate_figures.py`
2. `paper/draft_main_conference.md`
3. `paper/reproducibility_appendix.md`

**严格禁令**：
- 严禁修改 `tab_cloud/*`、`TAB-Agent/*`、`paper/review_round1/*` 或任何冻结结果文件。
- 严禁调用 `C:\Users\K1wii\Work\tabenv\Scripts\python.exe` 或申请沙盒提权（Stage 5 由 Antigravity 生成图片、人工看图验收并跑核验脚本）。
- 严禁执行 `git commit` / `git push` 或连接 AutoDL。
- **严禁硬编码审计数字到 `generate_figures.py`**：全部数值必须直接从 `audit_r1_revision.json` 动态读取！
- **严禁增删或修改参考文献条目**：保留 `draft_main_conference.md` 现有 22 条已核验参考文献不变，正文保持 exact 22/22 双向引用。
- **严禁在 `draft_main_conference.md` 正文泄漏任何内部文件路径或协作代号**（如 `tab_cloud/`、`TAB-Agent/`、`e2e_results/`、`audit_r1_revision`、`codex`、`DSH`、`d:\`、`C:\`）。

## 3. 必读输入
- `tab_cloud/e2e_results/audit_r1_revision.json`（重点读取新增的 `r1_confound_and_profiler` 与 `r7_frontend_ablation` 两节全部真实字段名与数值，同时核对既有 13 节）
- `paper/generate_figures.py`（检查现有 `fig1`–`fig5` 实现风格与 `fig3a` 坐标轴范围）
- `paper/draft_main_conference.md`
- `paper/reproducibility_appendix.md`

## 4. `paper/generate_figures.py` 精确修改要求
1. **更新 `fig3_scanrefer_pareto_and_errors` 的左侧面板 (a)**：
   - 从 `audit['r1_confound_and_profiler']` 动态读取 R1 的 `mean_elapsed_s`（约 `20.62 s`）和 `metrics['acc50']`（`36.00%`），在 ScanRefer Dev-250 精度-延迟图上绘制 **R1 (`t=0, 640px`)** 标记点与清晰无重叠标签（注意与 `v2.1 (34.4s, 33.2%)` 和 `E2E-Frozen (88.0s, 42.4%)` 拉开文字偏移，适当扩左边界使点不贴边）。
2. **新增三面板出版级图 `fig6_r1_and_r7_controls`**（输出 `paper/figures/fig6_r1_and_r7_controls.png` 与 `.pdf`，300 DPI，`bbox_inches='tight'`, `pad_inches=0.08`）：
   - **Panel (a) — R1 Exclusive Stage Latency & Peak VRAM**：水平条形图展示 7 个独占阶段均值耗时（从 `audit['r1_confound_and_profiler']['stage_timings']` 读取按耗时降序排列：`t_sam3_s`, `t_reason_api_s`, `unattributed_s`, `t_fusion_bev_s`, `t_parse_api_s`, `t_vc_cluster_s`, `t_core_refine_s`），每根柱右侧标注 `{mean:.2f}s ({share_pct:.1f}%)`；面板角落加清爽浅底注释框动态写出 `Total: {total:.2f} s/q | VRAM: {vmean/1024:.2f} GB mean / {vmax/1024:.2f} GB max` 与 `{sp:.1f}x faster | {tok:.1f}x fewer tokens vs TAB-Base`。
   - **Panel (b) — R7 Matched-Mask Component Ablation (`k=24`)**：分组柱状图比较 `Top-14 Oracle@0.5` 与 `Equalized-k (eq_min) Oracle@0.5`（5 组：`AABB-Union`, `VC-Contain`, `VC-NoDepth`, `VC-NoMutex`, `VC-Full`，全部从 `audit['r7_frontend_ablation']['components']` 读取），顶部留足余量并清晰标注 `VC-Full vs AABB-Union`: `+{d14:.2f}pp (p={p14:.4f})` 与 `eq_min: +{deq:.2f}pp (p={peq:.4f})`。
   - **Panel (c) — R7 Frame Budget Scaling (`k ∈ {12, 24, 48}`)**：折线+标记图动态读取 `audit['r7_frontend_ablation']['k_scale']['by_k']`，对比 `VC-Full`（实线）与 `AABB-Union`（虚线）在 `Oracle@0.5`、`Oracle@0.25`、`multiple@0.5` 三个指标上的变化曲线，图例放在底部或顶部空白外侧防遮挡，标注 `k=48` 终点百分比。
3. 保留 `fig1`, `fig2`, `fig3b`, `fig4`, `fig5` 样式与正确性不变；确保 `main()` 生成全部 6 张图并在末尾打印 `ALL_FIGURES_REGENERATED_OK`。
4. 编写严格一致性断言（如 `sum_share_pct` 接近 100、`eq_min <= top14` 合理、无 NaN）。

## 5. `paper/draft_main_conference.md` 精确修改要求
保持克制、准确、顶会审稿友好文风（**绝不恢复** `Pareto-Optimal Diagnosis`、`zero overfitting`、`paradigm law`、`proves clean orthogonal` 等已删禁用词；**保留**全部既有统计诚实披露，如 `@0.5 p=0.8043`、`@0.25 p=0.0300`、`mIoU p=0.0253`、Holdout `p=0.4806`）：

1. **Abstract, §1 (Intro), §7 (Conclusion)**：
   - 明确宣布 **R1** 与 **R7** 已完成并经独立复算审计，**仅 R2** 仍待 80 GB 云端执行。
   - 把 **R1** 核心发现精炼写入摘要/引言/结论：在推理参数严格对齐（`TAB_THINKING=0, 640px, 1024 max_tokens`）后，`R1` 将均值延迟压至 **`20.62 s/q`**（较 `TAB-Base` **27.31× 加速**），总 Token 降至 **`1.68M`**（**62.05× 更少**，含输出 Token 反而少 `20.00×`），但 `Acc@0.5` 降至 **`36.00%`**（相对 `TAB-Base` `-5.20pp, p=0.1480`；相对 `E2E-Frozen v6.3` `-6.40pp, p=0.0037`，其中 `multiple -8.23pp, p=0.0072`）。这一结果干净关闭了 `DA-C1` 混杂悬念：全局共识并不会在削弱思考与分辨率后免费击败主动探索，而是把 `68k` 轮廉价非思考调用置换成极少数高分辨率深度思考调用，在精度-算力前沿上形成了清晰的连续权衡。
   - 把 **R7** 核心发现精炼写入摘要/引言/结论：拉齐等簇数预算（`eq_min`）后，`vc_full` 仍以 `48.00%` 显著领先 `aabb_union` 的 `38.80%`（**`+9.20pp, p=0.0022`**；`top-14` 为 **`+10.80pp, p=0.00027`**），排除簇数不均混杂；帧数由 `12 -> 24 -> 48` 缩放时，`vc_full` `Oracle@0.5` 从 `37.60% -> 46.80% -> 54.80%`（`Oracle@0.25`: `59.60% -> 72.80% -> 79.20%`），而 `aabb_union` 在 `multiple@0.5` 上停滞于 `33.54%`（`k=48` 下落后 `vc_full` `52.53%` 达 `18.99pp`），直接证实覆盖率瓶颈并凸显高帧密度下视角共识的抗粘连价值。

2. **§2 (Related Work)**：
   - 将原句 `"A containment comparator and component tests are prepared for R7 (§6)."` 更新为已完成并指向 §5.3 的 R7 组件对照结果。

3. **§5.1 (Setup)**：
   - 更新 `Inference confound (DA-C1)` 段落：声明推理对齐对照 **R1**（含阶段耗时与显存剖析）及前端控制 **R7** 均已完成，仅 **R2**（本地 `Qwen3-VL-32B-Instruct`）待 80 GB 云端执行。

4. **§5.2 (Paired Dev-250 Results, Costs & R1 Stage Profiling)**：
   - 在 **Table 3** 增加 `R1 (aligned: t=0, 640px, 1024)` 行（全部数字直接对齐 `audit_r1_revision.json`）。
   - 在 **Table 4** 增加 `R1 vs TAB-Base` 与 `R1 vs E2E-Frozen` 配对对比行（`Acc@0.5`, `multiple@0.5`, `unique@0.5`, `Acc@0.25`, `mIoU`），并在文字中补充 `R1 vs TAB-Official`（`-9.20pp, p=0.0117`）。
   - 在 **Table 6** 增加 `R1 (Dev, aligned)` 行（`890` calls, `1,615,618` in, `65,909` out, `1,681,527` total, `C(r=1) 62.05×`, `C(r=4) 57.63×`, `C(r=6) 55.16×`, `compute_sum_h 1.4319 h`, `wall_clock_h —`）。
   - 新增 **R1 独占阶段耗时与峰值显存小表**（含全部 7 个独占阶段均值、`share_pct`、p50、p95 与 `peak_vram_mb`：均值 `2,063.9 MB` / 最大 `3,057.7 MB`）及简明后端机理剖析（神谕未变：`unique 49/92`, `multiple 84/158`；但 `multiple` 细化前条件准确率从 `69.0%` 跌至 `53.6%`，`pass1_conf=high` 从 `91` 跌至 `34`，`dual_view_triggered` 从 `104` 升至 `149`，`disagreed` `79`）。

5. **§5.3 (Suite A & R7 Matched-Mask Component Ablation + `k_frames` Scaling)**：
   - 新增 **R7 固定 24 帧同掩码组件消融表**（5 个变体：`aabb_union`, `vc_containment`, `vc_no_depth`, `vc_no_mutex`, `vc_full`，同时列出 `top-14`、`eq_min`、`at_k5`、`at_k10`、平均簇数及相对 `vc_full` 的配对 p 值与 CI）。如实解读：主效应来自跨视角共识图聚类本身（`+10.80pp` / `eq_min +9.20pp`），单个子组件（互斥、深度缓冲、包含率替代）方向一致（`vc_full` 高 `+0.40pp` 至 `+2.00pp`）但在当前样本量下未达名义显著。
   - 新增 **R7 `k_frames ∈ {12, 24, 48}` 缩放表**（`vc_full` 与 `aabb_union` 的 `Oracle@0.5`, `Oracle@0.25`, `mIoU`, `unique@0.5`, `multiple@0.5`, `eq_min@0.5`, 平均掩码数与簇数），配合配对跃迁统计（`24 vs 12`, `48 vs 24`, `48 vs 12`）。如实注明 R7 是纯基础扫描（无兜底扩帧，8 条查询 `n_masks=0`），与完整 E2E 流水线的 `k=24` 数值略有差异。
   - 嵌入 `![Figure 6. R1 stage profiling and R7 frontend controls](figures/fig6_r1_and_r7_controls.png)` 并编写精确图注。
   - 更新 **Figure 3** 图注以反映新加入的 `R1` 点。

6. **§6.1 (Limitations and Pending Control)**：
   - 移除将 R1 和 R7 写成 "pending" 的表述；总结 R1（推理预算置换成因）与 R7（覆盖率瓶颈与抗粘连）已解决的争议，明确当前**仅余 R2**（本地 `Qwen3-VL-32B-Instruct` 复测）待 80 GB 云端执行，同时保留无配对 Holdout/Nr3D `TAB-Base` 与 26 场景小样本聚集等既有局限。

7. **全局编号检查**：
   - 确保全文表格从 `Table 1:` 到末尾 `Table N:` 严格连续无跳号、无重号，所有正文引用表号与实际表号完全对应！
   - 确保所有 Figure 1–6 引用正确。

## 6. `paper/reproducibility_appendix.md` 精确修改要求
1. 更新首段说明：指出 R1 与 R7 现已纳入 `audit_r1_revision.json`（15 个顶层键），仅 R2 仍待执行。
2. 更新 **Table B1** 与 **Table C1**：注明 `R1` 为已完成对照运行，记录 `manifest run_id = c2b5d4311c9d7e7f`、`890` 次 `[usage]` 调用、`0` 次重试行、`wall_clock_h = null`（日志未记明确日期起止时间戳）、已记录 `stage_timings` 与 `peak_vram_mb`；保持 `E2E-Frozen` 历史缺字段边界诚实不变。
3. 更新 **Section D**：将 **R1** 与 **R7** 由 pending 改为 **completed**，精确列出：
   - R1：`run_id=c2b5d4311c9d7e7f`，独占阶段耗时与峰值显存（RTX 3090 24 GB，平均 `2,063.9 MB` / 峰值 `3,057.7 MB`）；
   - R7 components：`run_id=789eeeadea7d3ad3`（注记纯基础 24 帧扫描、无兜底扩帧，含 `8` 条 `n_masks=0` 查询如 `idx=2`，与完整 E2E 兜底行为区分）；
   - R7 k_scale：`k=12` `a67f32b96f09e926`、`k=24` `17216287f1f42305`、`k=48` `9b6a1d3f976827ea`；
   - **R2** 保持为 prepared and pending 80 GB cloud execution。
4. 更新附录内指向正文表号的交叉引用（如有变动）。

## 7. 交付要求
将简洁交付报告写入 `tab_cloud/ops/codex_tasks/CODEX_REPORT_r1f_figs_and_paper.md`（若受 3 文件白名单限制，直接作为最终回复输出即可，不越界写文件），列出：Status、3 个文件改动摘要、静态核查（UTF-8/LF、22/22 引用、零禁用词、零路径泄漏、表号连续、6/6 图链接、零硬编码、零虚构 R2 结果）以及待 Antigravity Stage 5 执行的命令。
