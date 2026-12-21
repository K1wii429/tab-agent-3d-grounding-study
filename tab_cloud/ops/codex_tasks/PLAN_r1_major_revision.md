# PLAN_r1_major_revision — 第 1 轮五席位盲审 Major Revision 总方案

- **任务编号**：`r1_major_revision`
- **基线提交**：`#018`（含 `#017` Suite B 完成态与 `paper/review_round1/` 五席位完整审稿包）
- **核心依据**：`paper/review_round1/editorial_decision_package.md`（10 项必改 `R1`–`R10`、5 项建议 `S1`–`S5`、5 项已证实 `DA-C1`–`DA-C5`）
- **目标**：在不改动任何冻结历史实验结果的前提下，通过双轨方案系统性关闭全部 5 项阻断级问题与 10 项必改项，准备可冲击 ACL / EMNLP Main / CoRL 的大修版本与低成本补测云端工单。

---

## 1. 轨道划分与执行顺序

### Track A：零 GPU 成本的本地复算、图表、文献与主稿大修（覆盖 `R3, R4, R5, R6, R8-local, R9, R10, S1–S4`）

1. **新增纯 CPU 审计复算脚本 `tab_cloud/audit_r1_revision.py`**
   - 从归档 JSONL/manifest/log 实时计算并输出可读文本报告 `tab_cloud/e2e_results/audit_r1_revision.txt`（及结构化 JSON `audit_r1_revision.json`）：
     1. **Dev-250 全指标配对统计**（`R3`）：`E2E-Frozen (v6.3)` vs `TAB-Base` 及 vs `TAB-Official` 的二值指标（`@0.5`, `@0.25`, `unique@0.5`, `multiple@0.5`）计算精确双侧 McNemar `p` 值与场景聚类 Bootstrap 95% CI（`B=10000, seed=42`）；连续指标 `mIoU` 仅使用配对场景聚类 Bootstrap 95% CI 与配对符号翻转置换检验 `p` 值（绝不对 `mIoU` 使用 McNemar）；并计算 80% 统计功效下的最小可检测效应（MDE）。
     2. **Holdout-250 聚类诊断与场景分层**（`R3, R4`）：计算 Dev-250（115 场景）与 Holdout-250（26 场景）的 `ICC`, `DEFF`, `N_eff`；用非配对场景聚类 Bootstrap p 值与 Wald/t 检验替代 i.i.d. z 检验；计算 18 个 Nr3D 重叠场景（`n=182`, `42.86%`）vs 8 个完全未见非 Nr3D 场景（`n=68`, `26.47%`）的场景聚类 CI 与置换检验 p 值。
     3. **完整版本轨迹与 Suite A 多重检验**（`R5`）：汇总 `v2.1, v3.1 (partial), v4.3, v5.2, v6.0, v6.1, v6.2, v6.3` 全量结果及 `v6.4` 冒烟摘要；输出 Suite A 表 4 全部 4 组 `2x2` 简单效应、汇总主效应及 Holm-Bonferroni 校正 p 值。
     4. **细化前后阶段分解与 `rescue_triggered` 审计**（`R10`）：修正 Dev `idx=1` 与 Holdout `idx=88` 的 `CoreRefine` 跨阈值救回，输出严格的 pre-refine 条件准确率（Dev `multiple 58/84=69.0%`, Holdout `multiple 50/73=68.5%`）与 `+1 CoreRefine rescue` 独立项；汇总三个数据集的 `rescue_triggered / rescue_succeeded`（当前初步统计：Dev `1/0`, Holdout `1/0`, Nr3D `4/3`）。
     5. **完整 Token 账单与挂钟耗时对照**（`R8-local`）：并列 `TAB-Base`, `E2E-Dev`, `E2E-Holdout`, `E2E-Nr3D` 的输入 token、输出/思考 token、总 token（倍数 `21.5x / 23.7x / 19.5x`），按 `1:1 / 1:4 / 1:6` 输出:输入定价比例做成本敏感性分析，并同时给出 compute-sum 与 wall-clock 耗时。
     6. **Geo-Refine 分支交换与阈值敏感性**（`S2`）：在 Dev-250 上离线对比 `IoU>=0.50 -> B_tab / avg / B_e2e` 以及阈值 `(0.20,0.40)..(0.40,0.60)`，并量化解释为何 `v2.1` 与 `v6.3` 的 `unique@0.5` 同为 `64.13% (59/92)`。
     7. **Nr3D `view-independent (-11.7pp)` vs `view-dependent (-6.3pp)` 归因**（`S4`）：统计两个子集的 `n_clusters`, `max_clusters=14` 截断率、锚点触发情况与 `ReferIt3D-Mesh-ID` 转换率。
     8. **52 项配置键 Diff 清单**（`R10`）：从三份 manifest 自动导出完整 52 项配置键及与 `TAB-Base`（`run_full250.sh`：`TAB_THINKING=0`, `TAB_IMG_MAX_SIDE=640`, `TAB_API_MAX_TOKENS=1024`）的对照表。

2. **图表更新（`paper/generate_figures.py`）**
   - `fig1`：主加速比仅保留配对 Dev-250 的 `6.40x`，标注Holdout 为 `38.40% @ 59.0s/q (26 unseen)`。
   - `fig3b`：条件准确率标注改为严格的 pre-refine + `+1 rescue` 形式，保证柱内数字加总与分母严格一致。
   - `fig4a`：把 `Zero Overfitting: Unseen +1.9pp > Dev` 改为 `No Observed Drop (n=40)`，并叠加 Wilson 95% 误差棒。
   - `fig4c`：改为输入 + 输出/思考 token **堆叠柱状图**（清晰展示总 token 节省 `21.5x / 23.7x / 19.5x` 及输出 token `1.95x–2.45x` 增长）。

3. **文献核验与主稿大修（`paper/draft_main_conference.md`）**
   - 标题去 `Pareto-Optimal Diagnosis`，改为严谨准确的 `Decoupling Active Exploration and Global 3D Spatial Consensus: Diagnosing and Accelerating Zero-GT-Mesh 3D Visual Grounding`。
   - 摘要、引言、结论全面撤回“outperforms on p=0.8043”“zero overfitting”“proves clean orthogonal”“paradigm law”，改为匹配统计证据的克制表述，显式列出 `@0.25 p=0.0300` 与 `mIoU CI [-0.0825, -0.0054]` 退化以及 `TAB_THINKING / 640px` 配置差异。
   - 第 2 节修正 `MaskClustering` 事实描述（免训练二维掩码图聚类，非稀疏三维卷积网络），扩充参考文献（核验并补入 `ScanNet`, `SAM/SAM3`, `Qwen3-VL/3.5`, `Open3D`, `ConceptGraphs`, `HOV-SG`, `OpenMask3D`, `LLM-Grounder`, `Agent3D-Zero`, `Transcrib3D` 等真实可核验文献；**严禁编造 DOI/页码**），增加外部公开指标背景表与表 1 扩展列。
   - 第 4 节统一 `max_center_gap`（源码 `view_consensus.py:217` 实为 3D AABB 最小表面间距上限 `0.45 m`，保留参数名注释以利复现）；补充简洁伪代码、`Pass 1` 置信度触发规则、`mutex` 重复豁免、`CoreRefine` 更新式与 `ReferIt3D-Mesh-ID` 映射公式。
   - 第 5 节补齐全部表 1–表 6 独立标题（引用原论文处写 `TAB paper Table 1`）；修复 `210/40 scenes -> queries` 与 `59+26=85 / 51+23=74`；将 VLM 仲裁失败独立为小节（`S1`）；将 Geo-Refine 降级为可选诊断探测（`S2`）。
   - 新增第 6 节 `Broader Impact, Stakeholders, and Deployment Safeguards`（`S3`）与完整附录 `Reproducibility Appendix`（52 项配置键、提示词要点、API 服务商/日期/重试政策、匿名代码仓库占位声明，并清除正文内部本地路径与研发代号，`R10`）。

---

### Track B：低成本云端 GPU 补测脚本与 DSH 工单（覆盖 `R1, R2, R7, R8-profiler`）

1. **可选最小侵入计时钩子（`tab_cloud/e2e_harness_eval.py`）**
   - 在完全保持默认行为、算法输出与现有 35 项单测兼容的前提下，增加可选环境变量/参数控制的阶段耗时记录（`t_sam3_s`, `t_vc_cluster_s`, `t_fusion_bev_s`, `t_parse_api_s`, `t_reason_api_s`, `t_core_refine_s`, `peak_vram_mb`），写入结果 JSONL 可选字段 `stage_timings`。
2. **`R1` 配置对等对照脚本 `tab_cloud/run_r1_confound_check.sh`**
   - 在 ScanRefer Dev-250 上运行冻结版 `E2E-Frozen` 并强制对齐 `TAB-Base` 推理参数：`TAB_THINKING=0`、`TAB_IMG_MAX_SIDE=640`、`TAB_API_MAX_TOKENS=1024`（仅 ~834 次调用，预计 ~1–1.5 小时，单卡 3090）。支持 `ONLY_IDX` 冒烟、`AUTO_SHUTDOWN` 与断点续跑，纯 LF。
3. **`R2` 本地 32B 基座复测脚本 `tab_cloud/run_r2_qwen3vl32b.sh`**
   - 修正显存预算：`Qwen/Qwen3-VL-32B-Instruct` 在 BF16 下仅权重即约 64 GB（单张 48 GB 卡无法容纳！）。脚本支持两种显式模式并打印显存准入门槛：`MODE=bf16_80g`（单张 A100/A800/H100 80 GB 或 `TP=2` 双 48 GB 卡，与官方无量化对齐）与 `MODE=awq_48g`（仅在无 80 GB 卡时作为备用，需明确记录量化模型名并披露量化影响）；零 API 成本运行冻结版 `E2E-Frozen` 于 ScanRefer Dev-250（~834 调用）与 Nr3D-250（~899 调用）。
4. **`R7` 前端组件消融与 `k_frames` 缩放脚本 `tab_cloud/run_r7_frontend_ablation.py` + `.sh`**
   - 在同一批 24 帧 SAM3 掩码上（零 VLM API 成本，仅本地 GPU/CPU）对比：`AABB-Union`、`View-Consensus (full)`、`no_mutex`、`no_depth_buffer`、等簇数预算 top-k、`MaskClustering`-style containment VC；并支持 `k_frames in {12, 24, 48}` 缩放诊断。
5. **单元测试与工单准备**
   - 在 `tab_cloud/test_view_consensus.py` 追加新脚本静态 LF / 语法 / 参数隔离测试与 `audit_r1_revision.py` 单元测试。
   - Antigravity 验收后生成 `tab_cloud/ops/RUN_TICKET_R1_SUPP.md` 及给 DSH 的标准可复制话术。

---

## 2. 请 Codex 重点评审的问题（Read-Only）

请严格对照当前仓库真实代码、脚本与数据文件（尤其是 `TAB-Agent/agent/tools/view_consensus.py`、`tab_cloud/e2e_harness_eval.py`、`tab_cloud/gt_b4_harness.py`、`tab_cloud/audit_validation_suites.py`、`tab_cloud/test_view_consensus.py`、`tab_cloud/run_full250.sh`、`tab_cloud/run_e2e_v63.sh` 及 `tab_cloud/e2e_results/` 目录），评审本方案并重点回答：

1. **代码可行性与符号风险**：`e2e_harness_eval.py` 的阶段耗时钩子、以及 `R7` 去掉 `mutex`/深度缓冲/containment VC 是否能干净通过参数开关实现而不破坏冻结版 `v6.3` 逻辑？哪些函数存在隐藏耦合？
2. **数据缺失与边界风险**：`v3.1`、`v6.4`、本地 `mask_cache`、`frozen_pool_dev250`、`suite_a_clustering_aabb_vs_vc.jsonl`、`results_e2e_full250_v63.jsonl` 实际包含哪些字段？哪些 Track A 统计项（如 `no_active_rescue`、`Pass 1` 置信度、精确 wall-clock、Retry token 计数）能否直接从现有归档精确算出，哪些缺字段需诚实标注？
3. **`R1` 与 `R2` 脚本参数陷阱**：对照 `run_full250.sh`、`run_e2e_v63.sh`、`e2e_harness_eval.py` 的真实环境变量与 CLI 参数，检查 `TAB_THINKING=0` / `TAB_IMG_MAX_SIDE=640` / `TAB_API_MAX_TOKENS=1024` 以及本地 vLLM `Qwen/Qwen3-VL-32B-Instruct` 接入方式是否存在硬编码陷阱或未生效路径（例如 `gt_b4_harness.py` 是否真读取了 `TAB_API_MAX_TOKENS`）。
4. **任务拆分建议**：按 Codex 首轮建议，将 Stage 4 拆分为 4 张边界清晰、下游消费上游 JSON 的独立工单：`CODEX_TASK_r1a_audit.md`（归档审计与全量统计 JSON）、`CODEX_TASK_r1b_figures.md`（仅读取审计 JSON 重绘图表）、`CODEX_TASK_r1c_gpu_scripts.md`（计时钩子、R1/R2/R7 脚本与回归单测）、`CODEX_TASK_r1d_manuscript.md`（主稿、文献核验、附录与口径统一）。请核查这一拆分及文件白名单是否合理。
5. **缺失测试与验收门槛**：请重点核查 `suite_a_clustering_aabb_vs_vc.jsonl` 与 `suite_a_full_clustering_aabb_vs_vc.jsonl` 的差异、`TAB_API_MAX_TOKENS` / `TAB_THINKING` / `TAB_IMG_MAX_SIDE` 在源码中的真实读取路径、`view_consensus.py` 消融开关耦合、以及有哪些关键回归检查必须在 Antigravity 验收阶段强制执行。
