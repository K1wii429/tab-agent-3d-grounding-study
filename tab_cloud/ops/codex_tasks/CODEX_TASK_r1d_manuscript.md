# CODEX_TASK_r1d_manuscript — 主稿大修、22 篇已核验文献补全与可复现附录

## 1. 任务目标
依据审稿汇总 `paper/review_round1/editorial_decision_package.md` 与单一事实来源 `tab_cloud/e2e_results/audit_r1_revision.json`（配套可读报告 `tab_cloud/e2e_results/audit_r1_revision.txt`），在不改动任何实验结果或图表脚本的前提下，完成 Round-1 Major Revision 中全部零 GPU 成本的论文写作与口径校准任务（关闭 `R3, R4, R5, R6, R8-local, R9, R10, S1–S4`），并新建完整的 `paper/reproducibility_appendix.md`。

## 2. 严格文件白名单与禁令

**仅允许编辑或创建以下 2 个文件（全部纯 LF 换行 `\n`、UTF-8）**：
1. `paper/draft_main_conference.md`（大修主稿）
2. `paper/reproducibility_appendix.md`（新建可复现附录）

**严格禁令**：
- 严禁修改 `paper/generate_figures.py`、`paper/figures/*`、`paper/review_round1/*`、`tab_cloud/*`、`TAB-Agent/*` 或任何冻结结果文件。
- 严禁调用 `C:\Users\K1wii\Work\tabenv\Scripts\python.exe` 或申请沙盒提权（Stage 5 由 Antigravity 运行 Python 核验脚本）。
- 严禁执行 `git commit` / `git push` 或连接 AutoDL / 读取 SSH 凭据。
- **严禁编造任何数字、作者名、DOI、页码或未执行的实验结果**。云端补测 `R1`、`R2`、`R7` 仅允许诚实表述为已实现脚本与协议、待云端 GPU 执行（prepared and pending cloud execution），绝不能写成已完成结果。

## 3. 必读输入（单一事实来源）
请先读取并严格对照以下文件核实每一个数字与实现细节（不要凭记忆改写）：
- `tab_cloud/e2e_results/audit_r1_revision.json` 及 `tab_cloud/e2e_results/audit_r1_revision.txt`（全部指标、p 值、CI、MDE、ICC/DEFF/N_eff、版本轨迹、Suite A 五组 A1 对比 + Holm-Bonferroni、细化前后精确分解、Token 与定价敏感性、Geo-Refine 分支交换与阈值敏感性、Nr3D 截断率与重复键、52 项 manifest 配置键与脚本环境变量差异）
- `paper/review_round1/editorial_decision_package.md`（确保逐条关闭 `R3–R6, R8-local, R9, R10, S1–S4`）
- `paper/draft_main_conference.md`（现行主稿）
- `TAB-Agent/agent/tools/view_consensus.py`（核实 `max_center_gap` 实为 AABB 最小表面间距上限 `0.45 m`，核实同帧 `mutex` 处理、`z_tol` 深度缓冲逻辑）
- `tab_cloud/e2e_harness_eval.py`（核实 `Pass 1` 置信度取值、`dual_view_verify` 触发条件、`CoreRefine` 更新规则、`ReferIt3D-Mesh-ID` 分配公式及局部 `TAB_THINKING / max_tokens` 覆盖）
- `tab_cloud/audit_validation_suites.py`（若 `ReferIt3D-Mesh-ID` 映射定义在此文件，一并核实以保证公式 100% 忠实源码）

## 4. `paper/draft_main_conference.md` 精确修改清单

### 4.1 标题（去夸大）
改为：
`# Decoupling Active Exploration and Global 3D Spatial Consensus: Diagnosing and Accelerating Zero-GT-Mesh 3D Visual Grounding`

### 4.2 摘要、引言（§1）与结论（§7）口径全面校准
- **彻底删除**下列过强或与统计检验不符的措辞：`Pareto-Optimal Diagnosis`、`outperforms`（用于 `p = 0.8043` 比较时）、`zero overfitting`、`paradigm law`、`proves clean orthogonal`、`statistical parity proves`、`entire ... traces`（改用克制表述）。
- **Dev-250 `E2E-Frozen` vs `TAB-Base` 如实披露**（数字一律与 `audit_r1_revision.json` 逐位一致）：
  - `Acc@0.5`：`42.40%` vs `41.20%`（`+1.20pp`，`+34/-31`，精确双侧 McNemar `p = 0.8043`，场景聚类 Bootstrap 95% CI `[-5.91, +8.16]pp`，80% 功效最小可检测效应 `MDE = 9.03pp`）：只能表述为数值略高但统计上无法区分 / 功效不足以证实优效，不可称“超越”。
  - `multiple@0.5`：`37.34%` vs `31.65%`（`+5.70pp`，`+27/-18`，McNemar `p = 0.2327`，CI `[-3.27, +14.10]pp`，`MDE = 11.89pp`）。
  - `unique@0.5`：`51.09%` vs `57.61%`（`-6.52pp`，`+7/-13`，McNemar `p = 0.2632`，CI `[-16.87, +3.92]pp`）。
  - **显式报告两项统计显著退化**：`Acc@0.25` 为 `58.00%` vs `65.20%`（`-7.20pp`，`+22/-40`，McNemar `p = 0.0300`，CI `[-14.13, -0.41]pp`）；`mIoU` 为 `0.3547` vs `0.3977`（`-0.0430`，CI `[-0.0825, -0.0054]`，配对场景符号翻转置换检验 `p = 0.0253`）。
- **前置披露推理配置混杂（`DA-C1`）**：在摘要、§5.1 与 §6 明确写出 `TAB-Base` 主运行使用 `TAB_THINKING=0`、`TAB_IMG_MAX_SIDE=640`、`TAB_API_MAX_TOKENS=1024`，而 `E2E-Frozen` 主推理调用使用 `TAB_THINKING=1`、`TAB_IMG_MAX_SIDE=1024`、`TAB_API_MAX_TOKENS=4096`（另有局部覆盖：query parse 为 `0/256`，single-cluster verify 为 `0/128`），因此当前配对比较尚未隔离推理预算与分辨率混杂。明确声明推理对齐对照实验 `R1`（含阶段耗时剖析）与本地 `Qwen3-VL-32B-Instruct` 实验 `R2` 已实现脚本并待云端执行。
- **主加速比与完整 Token 账单（`R8-local`）**：
  - 全文主标题加速比仅采用**配对 Dev-250** 的 `6.40×` 均值加速（中位数 `7.93×`），绝不将跨切分 `9.55×` 作为主结论。
  - 同时报告完整 Token 与定价敏感性：`81.7×` 更少调用（`834` vs `68,143`）、`53.6×` 更少输入 Token（`1.92M` vs `103.02M`）、**`2.22×` 更多输出/思考 Token**（`2.93M` vs `1.32M`）、总 Token 节省 **`21.5×`**（`21.52×`，`4.85M` vs `104.34M`），并给出加权成本模型 `C(r) = T_in + r * T_out` 下 `r = 4`（`7.95×`）与 `r = 6`（`5.70×`）的节省倍数（并同步给出 compute-sum 与 wall-clock 耗时，值取自 JSON）。
- **Holdout-250 统计口径校准（`R4`）**：
  - 用场景聚类 Bootstrap 检验作为主检验报告 `Holdout - Dev`（`38.40%` vs `42.40%`）：CI `[-14.83, +7.65]pp`，**`p = 0.4806`**（`ICC = 0.158`，`DEFF = 2.36`，`N_eff = 106.0` vs Dev `ICC = -0.012`，`DEFF = 1.00`，`N_eff = 250.0`），注明此前 i.i.d. `z = -0.911, p = 0.3621` 忽略了场景内聚集效应。
  - 诚实披露 18 个 Nr3D 重叠场景（`42.86%`, `n = 182`）与 8 个非 Nr3D 完全未见场景（`26.47%`, `n = 68`）之间的差距：query-weighted `+16.39pp`（CI `[-0.85, +33.56]pp`，`scene_perm p = 0.1260`）、scene-weighted `+16.84pp`（CI `[+0.37, +33.68]pp`，`scene_perm p = 0.0959`），强调样本量小、置信区间宽。

### 4.3 相关工作（§2）与 22 篇已核验参考文献（`R6`）
- **修正 `MaskClustering` 事实描述**：`MaskClustering`（Yan et al., 2024）是基于多视角二维掩码共视投票图的**免训练**开放词汇 3D 实例聚类方法，**不是**稀疏卷积 3D 主干网络。明确区分我们面向稀疏 24 帧 RGB-D 流的适配改动（同帧 `mutex` + 深度缓冲 label-map 共识 vs `MaskClustering` 的稠密包含率共识），并注明已准备同掩码组件消融脚本 `R7`（对比 `aabb_union`, `vc_full`, `vc_no_mutex`, `vc_no_depth`, `vc_containment` 及 `k_frames ∈ {12, 24, 48}`），待云端执行。
- **扩展 Related Work 覆盖面**：自然串联 ScanNet 与 Open3D 基础、2D 基础分割器（SAM, SAM 3）与多模态大模型（Qwen3-VL）、开放词汇 3D 实例/场景图（OpenMask3D, ConceptGraphs, HOV-SG, MaskClustering）、有监督 3D-VG 背景（BUTD-DETR, ViL3DRel）、零样本与智能体 3D-VG（ZSVG3D, SeeGround, LLM-Grounder, Agent3D-Zero, Transcrib3D, VLM-Grounder, TAB-Agent）、以及 VLM 空间推理基准与方法（SpatialVLM, VSI-Bench）。
- **扩展 `Table 1`**（添加显式表题 `Table 1: ...`）：在现有列基础上新增 `Pose / axisAlignment`、`2D Segmenter`、`Offline vs. Active` 三列，准确标注各方法前提假设。
- **增加简短的公开文献背景说明/小表**（明确标注“不同切分/协议下之已发表参考背景，不可与本稿配对检验直接相减”），引用有监督与零样本代表工作定位零 GT-mesh 赛道。
- **参考文献严格限定为以下 22 条已联网核验条目**（原样使用，严禁增删条目、严禁补编未列出的合著者姓名或 DOI；正文必须**每一条至少引用一次**，且正文每个引用都能在此 22 条中唯一匹配）：
  1. Achlioptas, P., Abdelreheem, A., Xia, F., Elhoseiny, M., & Guibas, L. (2020). ReferIt3D: Neural Listeners for Fine-Grained 3D Object Identification in Real-World Scenes. *ECCV 2020*.
  2. Bai, S., et al. (2025). Qwen3-VL Technical Report. *arXiv preprint*.
  3. Carion, N., et al. (2025). SAM 3: Segment Anything with Concepts. *arXiv preprint*.
  4. Chen, B., Xu, Z., Kirmani, S., Ichter, B., Sadigh, D., Guibas, L., & Xia, F. (2024). SpatialVLM: Endowing Vision-Language Models with Spatial Reasoning Capabilities. *CVPR 2024*.
  5. Chen, D. Z., Chang, A. X., & Nießner, M. (2020). ScanRefer: 3D Object Localization in RGB-D Scans using Natural Language. *ECCV 2020*.
  6. Chen, S., Guhur, P.-L., Tapaswi, M., Schmid, C., & Laptev, I. (2022). Language Conditioned Spatial Relation Reasoning for 3D Object Grounding. *NeurIPS 2022*.
  7. Dai, A., Chang, A. X., Savva, M., Halber, M., Funkhouser, T., & Nießner, M. (2017). ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes. *CVPR 2017*.
  8. Fang, J., et al. (2024). Transcrib3D: 3D Referring Expression Resolution through Large Language Models. *IROS 2024*.
  9. Gu, Q., et al. (2024). ConceptGraphs: Open-Vocabulary 3D Scene Graphs for Perception and Planning. *ICRA 2024*.
  10. Jain, A., Gkanatsios, N., Mediratta, I., & Fragkiadaki, K. (2022). Bottom Up Top Down Detection Transformers for Language Grounding in Images and Point Clouds. *ECCV 2022*.
  11. Kirillov, A., et al. (2023). Segment Anything. *ICCV 2023*.
  12. Li, R., Li, S., Kong, L., Yang, X., & Liang, J. (2025). SeeGround: See and Ground for Zero-Shot Open-Vocabulary 3D Visual Grounding. *CVPR 2025*.
  13. Takmaz, A., Fedele, E., Sumner, R. W., Pollefeys, M., Tombari, F., & Engelmann, F. (2023). OpenMask3D: Open-Vocabulary 3D Instance Segmentation. *NeurIPS 2023*.
  14. Wang, H., Lin, Z., Xu, Z., & Huang, L. (2026). Think, Act, Build: An Agentic Framework with Vision Language Models for Zero-Shot 3D Visual Grounding. *EMNLP 2026* (`arXiv:2604.00528`).
  15. Werby, A., Huang, C., Büchner, M., Valada, A., & Burgard, W. (2024). HOV-SG: Hierarchical Open-Vocabulary 3D Scene Graphs for Language-Grounded Robot Navigation. *RSS 2024*.
  16. Xu, R., Huang, Z., Wang, T., Chen, Y., Pang, J., & Lin, D. (2024). VLM-Grounder: A VLM Agent for Zero-Shot 3D Visual Grounding. *CoRL 2024*.
  17. Yan, M., Zhang, J., Zhu, Y., & Wang, H. (2024). MaskClustering: View Consensus based Mask Graph Clustering for Open-Vocabulary 3D Instance Segmentation. *CVPR 2024*.
  18. Yang, J., et al. (2024). LLM-Grounder: Open-Vocabulary 3D Visual Grounding with Large Language Model as an Agent. *ICRA 2024*.
  19. Yang, J., Yang, S., Gupta, A. W., Han, R., Fei-Fei, L., & Xie, S. (2025). Thinking in Space: How Multimodal Large Language Models See, Remember, and Recall Spaces. *CVPR 2025*.
  20. Yuan, Z., Ren, J., Feng, C.-M., Zhao, H., Cui, S., & Li, Z. (2024). Visual Programming for Zero-shot Open-Vocabulary 3D Visual Grounding. *CVPR 2024*.
  21. Zhang, S., et al. (2024). Agent3D-Zero: An Agent for Zero-shot 3D Understanding. *ECCV 2024*.
  22. Zhou, Q.-Y., Park, J., & Koltun, V. (2018). Open3D: A Modern Library for 3D Data Processing. *arXiv:1801.09847*.

  注意：正文中引用 Chen et al. 时用年份区分 `Chen et al., 2020`（ScanRefer）、`Chen et al., 2022`（ViL3DRel）、`Chen et al., 2024`（SpatialVLM）；引用 Yang et al. 时用 `Yang et al., 2024`（LLM-Grounder）与 `Yang et al., 2025`（VSI-Bench），确保完全无歧义。

### 4.4 方法（§4，规范表述与清除内部路径，`R9, R10, S2`）
- **清除正文内部文件路径与研发脚本名**：将 `TAB-Agent/agent/tools/view_consensus.py`、`tab_cloud/e2e_harness_eval.py`、`audit_validation_suites.py`、`offline_eval_audit.py`、`audit_r1_revision.py` 等移出正文，仅留在 `paper/reproducibility_appendix.md`。
- **统一表面间距术语**：正文与表格统一写作 `max_surface_gap = 0.45 m`（明确括号注释 legacy CLI/config key `max_center_gap` 以保持代码可复现性）。
- **补充 Algorithm 1 伪代码**：简洁呈现 Depth-Buffered Mutex View-Consensus 聚类流程（深度缓冲可见性、同帧 `mutex` 逻辑、平均连接聚类、单帧离群剪枝与 SOR/DBSCAN 清洗）。结合 `view_consensus.py` 如实写明同帧重复/互斥实现。
- **补充关键实现公式与触发规则**（核对源码后如实写）：
  - `Pass 1` 置信度取值（`high / medium / direct_* / none`）与 `dual_view_verify` 触发条件。
  - Stage-3 `CoreRefine` 有界点云补全更新规则（`z_tol = 0.25 m`, `vol_ratio ∈ [0.90, 2.5]`, `max_xy_ratio = 2.2`, `no_floor_ground = True`）。
  - `ReferIt3D-Mesh-ID` 官方实例匹配映射公式（按源码真实实现写出，勿猜测）。
- **降级 §4.3 Geo-Refine（`S2`）**：由 "Optional High-Accuracy Mode" 改为 "Diagnostic Complementarity Probe: Dual-Paradigm Geometric Overlap"，明确声明其为仅在 Dev-250 上观察到的离线互补探测，尚未在 Holdout-250 验证。

### 4.5 实验（§5，全面对齐 `audit_r1_revision.json`）
- **全部表格补齐独立编号表题**（`Table 1:`、`Table 2:`、`Table 3:`...），并在引用原论文表格时一律写 `TAB paper Table 1` 以避免歧义。
- **修正 §5.1 Nr3D 笔误**：写为 `210 queries` in scenes overlapping ScanRefer Dev-115 and `40 queries` in `18` completely unseen scenes（绝不能写 `210 scenes`）。
- **完整版本轨迹表（`R5`）**：在主结果表之外增列完整时间序开发轨迹（`v2.1`, `v3.1 [partial, n=151]`, `v4.3`, `v5.2`, `v6.0`, `v6.1`, `v6.2`, `v6.3`, `v6.4 [smoke, n=16]`），注明精确 `n`、`Acc@0.5`、`Acc@0.25`、`mIoU`、`v6.2 vs Official` 与 `v6.3 vs v6.2 (+5.20pp, p=0.0044)` 以及 `comparable` 标注。
- **完整 Token 与成本敏感性表（`R8-local`）**：并列 `TAB-Base (Dev)`, `E2E-Frozen (Dev)`, `E2E-Frozen (Holdout)`, `E2E-Frozen (Nr3D)` 的 `Calls`, `T_in`, `T_out`, `T_total`, `C(r=1)`, `C(r=4)`, `C(r=6)`, compute-sum 小时数与 wall-clock 小时数（全部直接从 `audit_r1_revision.json` 读取，缺失项如 `TAB-Base` wall-clock 诚实标 `—` / 未记录）。
- **Suite A 表扩展（`R5`）**：包含全部 5 个 `A1` 对比（`hbev_notbl vs world_notbl`, `world_tbl vs world_notbl`, `hbev_tbl vs world_tbl`, `hbev_tbl vs hbev_notbl`, `hbev_tbl vs world_notbl`）、汇总主效应（Table pooled `+4.80pp`, CI `[+1.49, +8.11]pp`, perm `p = 0.0089`；Heading-Up pooled `+2.80pp`, CI `[+0.20, +5.36]pp`, perm `p = 0.0643`）、`2×2` 交互项（`+0.00pp`, CI `[-5.11, +5.04]pp` — **明确说明宽 CI 不能证明交互严格为零，仅表明未观察到明显交互**），并报告 Holm-Bonferroni 校正 p 值（`primary_3_confirmatory` 全部 `< 0.05`：`A2 0.00027`, `A1 combined 0.0038`, `A0 DV 0.0156`；`displayed_7_family`：`A2 0.00063` 与 `A1 combined 0.0113` `< 0.05`, `A0 DV 0.0781`）。
- **§5.4 细化前后精确分解（`R10`）**：严格区分 pre-refine 与 `+1 CoreRefine rescue`，核对分子分母严丝合缝（全部与 `fig3` 及 JSON 一致）：
  - Dev `unique`：`46/48 (95.8%)` pre-refine + `1` rescue (`idx = 101`) -> `47/92`；
  - Dev `multiple`：`58/84 (69.0%)` pre-refine + `1` rescue (`idx = 1`) -> `59/158`，`26` backend misses（`58 + 26 = 84`）；
  - Holdout `unique`：`45/51 (88.2%, 0 rescues)`；
  - Holdout `multiple`：`50/73 (68.5%)` pre-refine + `1` rescue (`idx = 88`) -> `51/151`，`23` backend misses（`50 + 23 = 73`）；
  - 汇总 `rescue_triggered / succeeded`：Dev `1/0`, Holdout `1/0`, Nr3D `4/3`。
- **§5.5 Suite B 更新（`R4`）**：纳入 `ICC`, `DEFF`, `N_eff`、场景聚类 `p = 0.4806`（CI `[-14.83, +7.65]pp`）以及 18 vs 8 场景置换检验 p 值（query-weighted `0.1260`, scene-weighted `0.0959`）；说明 `no_clusters` 1 例与 `4` 次瞬态超时自动重试。
- **§5.6 Suite C（Nr3D）更新（`S4`）**：纳入 `hard` `raw_gt_14_trunc_rate = 16.7%`（近 `easy` `4.4%` 的 4 倍）以及 `indep` `11.0%` vs `dep` `8.3%` 的截断/锚点分析，透明注明 `duplicate_official_keys = 2`。
- **§5.7 独立小节：Negative VLM Arbitration Lessons（`S1`）**：将 VLM 仲裁失败从定性图注段落提升为独立小节，解释 `4.1:1` 边缘准确率不对称与未校准 VLM 盒判定器退化原因。
- **§5.8 独立小节：Diagnostic Dual-Paradigm Geometric Overlap Probe（`S2`）**：报告 Dev-only 分支交换结果（`standard_e2e 46.80%`, `swap_tab 42.00%`, `swap_avg 44.00%`, `always_avg 35.60%`）、阈值敏感性（取自 JSON）以及 `v2.1` 与 `v6.3` 同得 `unique@0.5 = 64.13% (59/92)` 的精确原因（`57` 共同命中、`2` 条 `v2.1`-only `[24, 52]`、`2` 条 `v6.3`-only `[28, 137]`），并附 `Geo-Refine vs TAB-Base` 配对 McNemar p 值（取自 JSON）。
- **§5.9 简明定性可视化**（Figure 5 图注与文字对齐）。

### 4.6 局限性、待执行补测与更广影响（§6，`S3`）
- 列出全部核心局限：VLM 基座差距、`TAB_THINKING / 640px / 1024 max_tokens` 推理混杂、固定 24 帧覆盖导致的 `@0.25` 与 Nr3D `hard` 紧密性退化、Holdout/Nr3D 缺少配对 `TAB-Base` 基线、26 场景 Holdout 的小样本高聚类方差（`DEFF = 2.36`）。
- 明确列出已实现脚本并待云端执行的补测：`R1`（推理对齐对照 + 阶段耗时剖析）、`R2`（本地 `Qwen3-VL-32B-Instruct` 复测）、`R7`（同掩码前端组件消融与 `k_frames` 缩放），**绝不声称任何补测结果**。
- 新增独立小节 **Broader Impact, Stakeholders, and Deployment Safeguards（`S3`）**：覆盖非英语指令缺失、动态场景假设、平坦桌面与平墙窗户几何退化模式、住宅 RGB 隐私与数据治理、具身部署时的 `no_clusters` 显式拒答契约（abstention contract）以及 `axisAlignment` / 已标定 RGB-D 位姿适用边界。

### 4.7 全稿文字核查
- 确保正文中**零** `tab_cloud/`、`TAB-Agent/`、`e2e_results/`、`audit_r1_revision`、`audit_validation_suites`、`offline_eval_audit`、`d:\`、`C:\`、`codex`、`DSH` 字样。
- 确保图片链接保持与当前磁盘一致：`figures/fig1_method_architecture.png`、`figures/fig2_suite_a_causal_ablations.png`、`figures/fig3_scanrefer_pareto_and_errors.png`、`figures/fig4_nr3d_and_cost_ledger.png`、`figures/fig5_qualitative_heading_bev.png`。
- 检查 `fig1..fig4` 图注文字与当前已重绘图像完全一致（`fig1` 含 `6.40×` 与 `21.5×`、`fig2` 交互 `+0.00pp, CI [-5.11, +5.04]pp`、`fig3b` 为 pre-refine + `+1 ref`、`fig4a` 为 `No Observed Drop (n=40)` 含 Wilson 95% 误差棒、`fig4c` 为 Input vs Output/Thinking 分组对数柱状图）。

## 5. `paper/reproducibility_appendix.md` 精确要求（`R10`）
新建纯 LF、UTF-8 附录文件，包含：
1. **Complete 52-Key Frozen Manifest Configuration Table**（完整导出 `audit_r1_revision.json` 中的全部 52 个配置键，注明 `max_center_gap` 为 `max_surface_gap` 的遗留参数名，并标注 Dev / Holdout / Nr3D 是否完全一致）。
2. **Environment Variable & Local Override Diff (`TAB-Base` vs `E2E-Frozen`)**：完整对照 `run_full250.sh` 与 `run_e2e_v63.sh` 导出变量（`TAB_THINKING`, `TAB_IMG_MAX_SIDE`, `TAB_API_MAX_TOKENS`, `TAB_GEN_TEMPERATURE`, `TAB_FORCE_MULTI_IMAGE`）及代码内局部覆盖（parse `0/256`、single-cluster verify `0/128`），明确说明 `R1` 将这些主推理变量对齐到 `TAB-Base`。
3. **VLM Prompt Structure & API Policy**：概括 Query Parsing、Pass 1 Shortlist、Pass 2 Verification / Dual-View Adjudication 的输入输出结构与约束（忠实 `e2e_harness_eval.py` 与 `gt_b4_harness.py`），记录重试/超时策略与 JSON 缺字段边界（明确列出未归档字段如 API 精确时间戳/单次重试 token 计数）。
4. **Software / Hardware Stack & Prepared Cloud Scripts**：概述软件依赖（PyTorch, Transformers/SAM3, Open3D, NumPy）、本地代码模块职责映射（将原正文内部路径妥善归档至此附录）及已准备待执行的 `R1 / R2 / R7` 脚本清单。
5. **Anonymized Artifact Release Plan & Quarantine Record**：匿名仓库占位链接（`[anonymous-repository-url]`）、确定性复算与审计校验命令说明、Holdout/Nr3D 切分种子（`seed = 2026`、`seed = 42`），以及早期 Nr3D `TAB-Base` 因启动目录错误导致 `SKILL.md` 未加载而严格隔离（不纳入基线）的审计记录。

## 6. 交付要求
- 最终在 `tab_cloud/ops/codex_tasks/CODEX_REPORT_r1d_manuscript.md` 写入简洁报告：Status（DONE/BLOCKED/FAILED）、2 个改动/新建文件摘要、静态核查结果（LF/UTF-8、22/22 双向引用、禁用过强表述与路径泄漏零残留）、以及待 Antigravity Stage 5 复核的要点。
- 完成后保持静默结束，勿执行任何 Git 操作。
