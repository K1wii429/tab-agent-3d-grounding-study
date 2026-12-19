# 基于 `academic-research-skills` 的论文流程体检、五席位预评审与重构蓝图

> 执行日期：2026-12-17 | 依据技能：`academic-pipeline` (v3.24.6)、`academic-paper` (v3.3.1)、`academic-paper-reviewer` (v1.11.1) | 证据基准：旧草稿 `paper/draft_main_conference.md`、外部评审 `codex-review/CODEX-REVIEW.md` 及已审计全量结果（`#014`–`#016`）

---

## 一、`academic-pipeline` 阶段定位与 Stage 2.5 学术诚信门禁体检

按 `academic-pipeline` 10 阶段状态机判定，本项目当前属于 **Mid-entry（已有系统与实验数据、旧草稿失效待重构）**：应先在 **Stage 2.5 INTEGRITY** 对旧草稿与新数据做完整门禁清理，再退回 **Stage 2 WRITE（`academic-paper` `plan` + `revision` 模式）** 完成重排与重写，随后进入 **Stage 3 REVIEW** 与 **Stage 4.5 FINAL INTEGRITY**。

### 1.1 AI Research Failure Mode Checklist（7 类失效模式自检）

依据 `academic-pipeline/references/ai_research_failure_modes.md`（Lu et al., 2026 扩展清单），对当前项目全部研究材料逐项判定：

| 模式 | 名称 | 当前状态 | 核验证据与处理措施 |
|---|---|---|---|
| **Mode 1** | 实现 Bug 通过 AI 自审 | **已排查拦截（CLEAR，持续监控）** | 1) 旧复现中路径分隔符与 `chat_history[-2]` bug 已修（`39.2% -> 41.2%`）；2) Suite C 的 `TAB-Base (Nr3D)` 发现 `run_suite_c_nr3d.sh` 漏切 `$TAB_DIR` 导致 250/250 未加载 `SKILL.md` 及正则误抓路径数字，已在 `#016` 作废归档至 `_archive_tab_base_noskill_invalid/`，绝不混入论文。 |
| **Mode 2** | 幻觉引用 / 错引 | **PENDING（待执行 `citation-check`）** | 旧草稿 `draft_main_conference.md` 仅列 7 条参考文献且均缺 DOI/页码/完整作者核验（如 `TAB-Agent`、EmbodiedBrain 灵感来源等）。Stage 2 重写后必须逐篇核验作者、年份、会议与实测数字对应关系。 |
| **Mode 3** | 幻觉实验结果 / 口径拼接 | **旧草稿 SUSPECTED -> 新数据 CLEAR** | 旧草稿将混合路径 `45.6%`、GT 受控 `57.7%` 与 `v2.1` 耗时 `34.4s` 拼接宣称为同一系统（Codex P0-1）。现已有 `offline_eval_audit.py` 与 `audit_validation_suites.py` 全精度 float64 逐条重算日志（`E2E-Frozen` ScanRefer `42.40%`、`88.0 s/q`；Suite A 全量 250；Suite C 完整 250）。新版草稿必须彻底清理拼接数据。 |
| **Mode 4** | 捷径依赖（Shortcut Reliance） | **已通过反事实消融缓解（CLEAR）** | 旧版仅有同集合 24 点阈值敏感性（不足以排除过拟合）。现已完成：**Suite A 同池 2×2 后端消融**（`world_notbl 30.80%` -> `hbev_tbl 38.40%`, `+7.60pp`, `p=0.0019`）与 **同掩码前端消融**（`AABB-Union 39.20%` -> `View-Consensus 50.40%`, `+11.20pp`, `p=0.0001`），以及 **Suite C 零调参跨库未见 18 场景**（`unseen=60.0%` 高于 `dev_overlap=58.1%`）。仍待补强的是 **Suite B ScanRefer 场景不相交 Holdout 250**（外部卡在官方 JSON 审批）。 |
| **Mode 5** | Bug 重构为新发现 | **旧草稿 SUSPECTED -> 需重写修正** | 旧草稿把未校准双路径仲裁失败（`43.6% / 44.0%`）或单视角 VLM `17/52 = 32.7%`（`p=0.494`）上升为“固有能力上限”，且把 `2×2` 点估计直接称为“超加性协同（super-additive synergy）”。最新 Suite A 真实全量池 2×2 交互项实测为 **`+0.00pp`**（`CI [-5.11, +5.04]pp`），证明 Heading-Up BEV（`+2.80pp`）与 3D Spatial Table（`+4.80pp`）是**正交可加（orthogonal & additive）**，而非超加性。旧叙事必须立刻废止。 |
| **Mode 6** | 方法论描述与代码漂移 | **旧草稿 SUSPECTED -> 需重写对齐** | 旧草稿称前端是 “pure PyTorch”、锚点 “2 个 / 12 帧”、深度容差 “0.12 m”、双阈值规则未实现等（Codex P1-2/P1-3）。新版 Methods 必须与冻结参数表（`TOP_VENUE_VALIDATION_PLAN.md §0`）及源码 `view_consensus.py` / `e2e_harness_eval.py` 逐字对齐（如 NumPy/Open3D + PyTorch、深度容差 `0.18 m`、冻结超参 `k=24` / `expand=12` / `thresh=0.45` / `tau_vc=0.55` / `max_clusters=14`）。 |
| **Mode 7** | 早期框架锁定（Frame-Lock） | **需人工拍板切换定位（BLOCKING）** | 早期论文锁定“超越 TAB-Agent 刷榜方法论”导致主表被迫靠拼接凑数。当前实测支持的新框架是**“无网格零训练三维视觉定位的范式解耦与精度-成本帕累托前沿”**：不再硬拗绝对精度碾压官方（`42.40%` vs `45.20%`），而是正面揭示“局部主动探索 vs 全局三维共识”的能力边界与 `6.4×` 效率–`multiple +5.70pp` 优势，并通过同源 `Qwen3-VL-32B-Instruct` 本地复测验证是否能直接冲高主指标。 |

### 1.2 Pipeline 质量门禁看板

- **已通过门禁**：
  - [x] ScanRefer Dev-250 冻结独立主系统全精度逐条审计（`E2E-Frozen = 42.40%`, `multiple = 37.34%`, `88.0 s/q`, `dup=0`, `miss=0`）
  - [x] ScanRefer Dev-250 官方基线与本地同底座复现基线完整对齐（`TAB-Official 45.20%/46.4%`; `TAB-Base 41.20%`, `563.1 s/q`）
  - [x] Suite A 全量 250 同池/同掩码反事实因果消融（`A0`, `A1 2×2`, `A2`）
  - [x] Suite C Nr3D 完整 250（99 场景，零缺失）零调参双口径审计（`58.40% OfficialMatch`, `easy 72.1%` 打平官方, `unseen 60.0%`）
  - [x] 35 项本地单元与工程守卫测试全过（`test_view_consensus.py`）
- **未通过 / 阻塞门禁**：
  - [ ] **阻塞 1（写作脱节）**：`paper/draft_main_conference.md` 仍为 `v2.1` 旧版，全部核心数字、图表与统计主张未更新。
  - [ ] **阻塞 2（同域盲测）**：Suite B ScanRefer Holdout 250 等待官方 `ScanRefer_filtered_val.json` 授权文件。
  - [ ] **高增益可选补强（消除底座差）**：使用与 `TAB-Official` 完全同源的开源 `Qwen3-VL-32B-Instruct` 跑一次冻结的 `E2E-Frozen` ScanRefer Dev-250（仅需约 900 次本地 vLLM 调用，无需高额 API 费用）。

---

## 二、`academic-paper-reviewer` 五席位多视角模拟预评审

严格遵守 `academic-paper-reviewer` 的角色分离与 Devil's Advocate 强制裁决原则，分别对**旧草稿现状**与**新定位重排后预期状态**做评估（不使用虚假独立声明，如实基于已审计材料定位 Anchor）。

### Seat 1 — Journal-Fit Reviewer (`EIC` 视角：顶会定位、新颖性与可读性)
- **目标档次对比**：CVPR / ICCV / NeurIPS（主会门槛高，要求明确 SOTA 或强科学洞察）；EMNLP / ACL / CoRL（偏重多模态智能体工具调用效率、推理表征解耦与具身系统）。
- **对旧稿判定**：**Reject**。
  - **Evidence Anchor**：`text: paper/draft_main_conference.md §Abstract` 混合 45.6%、57.7% 与 16.4×。审稿人第一眼就会判定为“用不同系统的最优片段拼出一篇伪 SOTA”。
- **对新定位建议**：将标题与摘要核心改写为**“主动探索智能体 vs 全局视角共识的范式解耦、正交空间表征与帕累托前沿”**。若只用 `qwen3.5-35b-a3b` 的 `42.40%`，**EMNLP / ACL / CoRL** 契合度极高（主打 Agent 调用量降约 70 倍、延迟降 6.4 倍、多同类 `+5.70pp`）；若补跑同源 `Qwen3-VL-32B-Instruct` 且达 `45%+`，则可正面冲击 **ICCV / NeurIPS / CVPR**。

### Seat 2 — Methodology Reviewer (Peer Reviewer 1：实验设计、统计有效性与因果归因)
- **Major 强度与修复现状**：
  - **已解决的原有死穴（Strength）**：Suite A 在全量 250 条上冻结同一候选池/同一批 SAM3 掩码做了严格配对检定与场景聚类 Bootstrap 95% CI（`B=10000`）：
    - `View-Consensus vs AABB-Union`: `+11.20pp` (`+39/-11`, McNemar `p=0.0001`, CI `[+5.66, +16.87]pp`)
    - `hbev_tbl vs world_notbl`: `+7.60pp` (`+27/-8`, `p=0.0019`, CI `[+2.98, +12.10]pp`), 2×2 交互精确等于 **`+0.00pp`**
    - `Adaptive Dual-View`: `+2.80pp` (`+7/-0`, `p=0.0156`, CI `[+0.81, +5.31]pp`)
  - **仍存留的关键缺口（Weakness — Major）**：
    1. **VLM 底座混淆未完全剥离**：`E2E-Frozen (42.40%)` vs `TAB-Official (45.20% / 46.4%)` 之间存在底层 VLM 换代差异（`api:qwen3.5-35b-a3b` 复现基线 `41.20%` 本身低官方 `4.00pp`）。虽然 Nr3D 上的 `TAB-Base` 意外作废未重跑，但在 ScanRefer 上用官方同款 `Qwen3-VL-32B-Instruct` 跑一次 `E2E-Frozen` 是最干净的单一变量对照。
    2. **混合帕累托点（`45.60%`）需补齐真实端到端耗时与误差来源**：须将历史混合精修路径明确标记为“两系统联合后处理点”，给出实际总耗时（约 `563s + 88s` 区间）并补足未复跑的 `TAB-Base` 说明，避免再被误读为主系统指标。

### Seat 3 — Domain Reviewer (Peer Reviewer 2：3D Visual Grounding 领域贡献与对比覆盖)
- **核心关注点**：
  1. **为什么 `Acc@0.25` 掉点 13.20pp（`58.00%` vs `71.20%`）及 `unique` 掉点 5.43pp？**
     - **应对策略（必须写透）**：主动展示基于逐条记录的**阶段误差分解表**（召回缺口 vs 框紧致度缺口 vs 后端选择缺口），用数据证实：固定 24 帧均匀采样在密集/局部遮挡下的视角覆盖密度与紧致边缘拟合弱于多轮主动帧追踪（因此 `mIoU`、`@0.25`、`Nr3D hard` 偏低），而全球视点图+自我中心空间表征在多同类相对位置消歧上显著反超主动循环（`multiple +5.70pp`）。
  2. **跨库公平性**：Nr3D（`n=250`）全量结果已补齐原缺的 18 个场景，`unseen=60.0%`（40 条）不仅不掉点还略高于 `dev_overlap=58.1%`，有力回应了“只在 Dev 场景过拟合”的领域质疑。
  3. **Related Work 完整性**：需补齐与 MaskClustering（CVPR 2024）、SeeGround（CVPR 2025）、VLM-Grounder（CoRL 2024）、ZSVG3D（CVPR 2024）及 TAB-Agent（EMNLP 2026）在“是否用 GT 网格 / 是否用 Mask3D 预提取提案 / 帧预算与工具循环开销”维度的结构化对比表。

### Seat 4 — Perspective Reviewer (Peer Reviewer 3：系统效率、可扩展性与部署意义)
- **核心亮点（Strong Accept 倾向维度）**：
  - 针对当前 Agentic 3D Grounding 普遍存在的“慢（近 10 分钟/条）、贵（数百次 VLM 调用、数千万 Token）、难以真机部署”的痛点，本研究用实测证明：消除主动视觉轮询、改用一次深度遮挡感知视角共识构图 + 自我中心混合表征，在 ScanRefer 上将平均延迟从 `563.1 s/q` 压至 `88.0 s/q`（**6.40× 加速**），在 Nr3D 上实现 `84.6 s/q`（总耗时 5.87h、899 次 API 调用、2.11M 输入 Token），比即便漏载技能的受损轮询脚本（33.91h、62,795 次调用、93.88M 输入 Token）仍少一个数量级以上开销。

### Seat 5 — Devil's Advocate (固定第 5 席位：最尖锐反驳与 `CRITICAL` 阻断项)
按 `academic-paper-reviewer` 规则，DA 提出的 CRITICAL 问题绝不可静默忽略，必须在正文与实验设计中正面裁决：

1. **DA-CRITICAL-1（跨工程拼接 vs 新算法边界）**：
   - *攻击点*：“你们的主方法 `E2E-Frozen` 在 ScanRefer Dev-250 上仅比同底座 `TAB-Base` 高 `1.20pp`（`42.40%` vs `41.20%`，非显著），且仍低于论文官方 `45.20% / 46.4%` 与 `Acc@0.25 71.20%`；在 Nr3D 上甚至比官方 `68.00%` 低了 `9.60pp`（`p=0.0088`）。仅仅把多轮工具改写为固定 24 帧流水线加现有 BEV/空间表组合，算法新颖性何在？为什么不是一份偏重工程加速的 Workshop 报告？”
   - *正面对策*：
     1. 彻底放弃“以单一主指标碾压官方”的虚假叙事，正面承接 **“精度–成本帕累托解耦”** 主张：在同等 `multiple` 多同类消歧中 `E2E-Frozen` 净胜同底座 `TAB-Base +5.70pp`（`37.34%` vs `31.65%`），同时砍掉 84% 延迟与 ~95% 以上 VLM 调用；
     2. 把 **Suite A 全量因果消融**（`+11.20pp` 视角共识聚类、`+7.60pp` 自我中心空间表征、`+2.80pp` 自适应双视角核验）与 **52 题受控诊断发现** 一起作为核心方法与科学洞察支柱；
     3. 高性价比补强：租单张 48GB 卡跑一次官方同源 `Qwen3-VL-32B-Instruct` 的 `E2E-Frozen` Dev-250，验证消去底座差后独立管线到底处于什么绝对水位。
2. **DA-CRITICAL-2（未见场景泛化缺口）**：
   - *攻击点*：“Dev-250 经过 `v2.1 -> v4.3 -> v5.2 -> v6.0 -> v6.1 -> v6.2 -> v6.3` 七轮迭代，虽然 Nr3D 验证了 `unseen 60.0%`，但 Nr3D 与 ScanRefer 存在 210/250 场景重叠，且缺少 ScanRefer 自身严格不相交的留出测试集（Holdout）。”
   - *正面对策*：必须获取官方 `ScanRefer_filtered_val.json` 完成 **Suite B 严格零重叠 Holdout 250**（`len(holdout & dev) == 0` 由 `audit_validation_suites.py` 硬断言），把这 250 条未见场景盲测作为消除“Dev-250 七轮迭代自适应过拟合”质疑的终极封口证据。

### Editorial Synthesizer 综合预判
- **旧版草稿当前状态**：**Reject**（存在 P0 口径混用、过度宣称、源码不符与缺失 Holdout）。
- **按本蓝图重写 + 补齐 Suite B（即使不重跑 32B-Instruct）**：预计定位升级为 **Major Revision / Borderline Accept（EMNLP / ACL / CoRL 主会竞争力强）**。
- **按本蓝图重写 + 补齐 Suite B + 补跑同源 `Qwen3-VL-32B-Instruct` Dev-250（若达 `45%+`）**：具备冲击 **ICCV / NeurIPS / CVPR 主会 Accept** 的完整证据链。

---

## 三、`academic-paper` 新版主会论文重构蓝图（Phase 2 Architecture & Phase 3 CER）

### 3.1 新版标题与核心主张锚点（供确认）

- **推荐主标题**：
  *Decoupling Active Exploration and Global 3D Spatial Consensus: A Pareto-Optimal Diagnosis and Training-Free Solution for Multi-Instance 3D Visual Grounding*
  （中文参考定位：解耦主动探索与全局三维空间共识——无网格零训练多实例三维视觉定位的诊断与帕累托前沿方案）
- **Abstract 核心主张四段式（全部绑定已核验实数，严禁拼接）**：
  1. **问题诊断**：揭示无网格主动多模态智能体（`TAB-Agent`）在多同类场景（`multiple`）的双重瓶颈（前端好帧稀疏且簇内杂乱度 `5.42 vs 3.14`，后端受控首视角选框在特定难例中逼近随机水位 `32.7% vs 31.7%`）。
  2. **范式解耦假说与双模块**：在严格 `100% training-free / zero-GT-mesh / zero-GT-proposal` 约束下，将高耗时多轮探索解耦为两段：深度遮挡感知的 **View-Consensus 3D 实例前端**，以及 **Camera-Heading-Up BEV + 双向度量空间表 + 自适应跨视角核验** 后端，不借用任何先验 `.ply` 网格或 3D 检测器。
  3. **全量主结果与帕累托对比（严格分列对比对象）**：
     - 在 **ScanRefer Dev-250** 上：冻结独立管线 `E2E-Frozen` 达到 `42.40% Acc@0.5`（超越同底座 `TAB-Base 41.20%` `+1.20pp`，核心难点 `multiple` 领先 **`+5.70pp`**（`37.34%` vs `31.65%`），推理延迟从 `563.1 s/q` 降至 `88.0 s/q`（**6.40× 提速**），同时如实报告其相对官方 `TAB-Official` (`45.20%` released / `46.4%` paper) 的 `-2.80pp` 与 `Acc@0.25` 差距（`58.00%` vs `71.20%`）；将 `TAB-Base + View-Consensus Geo-Refine` 作为双范式帕累托高精档位单独列出（`45.60% Acc@0.5`, `+4.40pp` vs `TAB-Base`, `p=0.0074`）。
  4. **严格因果消融与跨库泛化**：
     - **Suite A 同池全量消融（n=250）**：视角共识比 AABB 并集提升 Oracle@0.5 **`+11.20pp`** (`p=0.0001`)；Heading-Up BEV 与 3D 空间表产生正交可加增益 **`+7.60pp`** (`p=0.0019`, 2×2 交互 `+0.00pp`)；自适应双视角核验带来 **`+2.80pp`** (`+7/-0`, `p=0.0156`)。
     - **Suite C 完整 Nr3D 250 零调参双口径**：`E2E-Frozen` 达到 `58.40% OfficialMatch`（`84.6 s/q`, 全程 `899` 次 API 调用 / `2.11M` 输入 Token），在 `easy` 子集 `72.1%` 完全追平官方 `TAB-Official (68.00% overall, easy 72.1%)`，且 18 个全新未见场景 `60.0%` 高于重叠场景 `58.1%`。

### 3.2 章节大纲与 CER（Claim–Evidence–Reasoning）论证链

1. **Section 1 — Introduction**：
   - Claim：多轮主动工具探索智能体并非解决所有三维定位难点的必要条件；盲目逐帧搜索在空间歧义上代价高昂却收益有限。
   - Evidence：对比 `TAB-Base` (`563.1 s/q`, `multiple 31.65%`) 与 `E2E-Frozen` (`88.0 s/q`, `multiple 37.34%`)，以及双系统在 `unique` / `@0.25` vs `multiple` 上的交叉优势。
   - Reasoning：引出“主动局部追踪擅长紧致几何贴合，全局视角共识与自我中心表征擅长多物体关系推理”的范式分工图（新版 Figure 1）。
2. **Section 2 — Related Work**：
   - 按“有监督 / 预提 3D 提案方法（ScanRefer, ReferIt3D, ZSVG3D, SeeGround）”与“纯 RGB-D 流无网格智能体（VLM-Grounder, TAB-Agent）”及“开放词汇 3D 实例聚类（MaskClustering）”分类梳理，附 **方法约束与输入假设对比表**。
3. **Section 3 — Empirical Diagnosis: The Dual Bottleneck & Capability Boundary**：
   - 严格校准旧草稿中 Codex 指出的每一条统计口径（删除“等同随机上限”“全部错误集中在 54 条”等过头断言，明确说明 54 条零分 `multiple` 队列、479 候选回投、1620 帧杂乱度与 52 条受控试验的具体边界及 Wilson/Poisson-binomial 统计）。
4. **Section 4 — Method (Code-Aligned Specification)**：
   - 严格按 `e2e_harness_eval.py` 与 `view_consensus.py` 冻结配置描述：
     - **4.1 View-Consensus 3D Frontend**：24 帧均匀采样 + 12 帧稀疏锚点、SAM3 `fp16` (`thresh=0.45`)、单侧深度遮挡感知可见性矩阵（说明默认容差及核心补全参数差异，绝不误写）、同帧 `mutex` 互斥凝聚聚类（`tau_vc=0.55`, `base_keep=10`, `max_clusters=14`）、NumPy + Open3D SOR/DBSCAN 清洗及纯 RGB-D 点云融合。
     - **4.2 Egocentric Heading-Up Visual + Spatial Harness & Two-Stage Arbitration**：相机朝上旋转对齐几何、双向度量 3D 空间表、无遮罩真彩局部拼图、自然 shortlist (`direct_finalist_max_n=4`, `shortlist_max_k=3`) 与自适应双视角快退/第 4 视角原图核验（`alt_fp_path`）及 CoreRefine 几何守卫（`no_floor_ground=True`）。
     - **4.3 Dual-Paradigm Geometric Refinement（Pareto High-Accuracy Mode）**：清晰定义为可选的混合集成后端，绝不与独立系统混为一谈。
5. **Section 5 — Experiments & Causal Verification**：
   - **Table 1（主表：ScanRefer Dev-250 精度–成本帕累托全对比）**：严格分行展示 `TAB-Official`、`TAB-Base (同底座)`、`E2E-v2.1 -> v6.3 (E2E-Frozen)`、`TAB + View-Consensus Geo-Refine`，全部列出 `Acc@0.5`、`Acc@0.25`、`mIoU`、`unique`、`multiple`、McNemar `p`、场景聚类 95% CI、mean/p50/p95 延迟与 API 开销。*[预留行：同源 `Qwen3-VL-32B-Instruct` E2E-Frozen 实测]*
   - **Table 2（Suite A 全量 250 同池/同掩码因果消融）**：完整汇报 `A2` 前端聚类（`+11.20pp`）、`A1` 2×2 后端表征（`+7.60pp`, 交互 `+0.00pp`）与 `A0` 自适应双视角核验（`+2.80pp`）。
   - **Table 3（Suite C 完整 Nr3D 250 零调参跨库双口径对比）**：展示 `TAB-Official (Nr3D)` vs `E2E-Frozen (Nr3D)` 在 `OfficialMatch / IoU@0.5 / IoU@0.25 / mIoU` 及 `easy / hard / dep / indep / dev_overlap / unseen` 全切片指标与延迟对比。如实披露历史因脚本工作目录缺陷作废的无效跑法不予纳入，避免伪基线。
   - **Table 4（待补强：Suite B ScanRefer 场景零重叠 Holdout 250）**。
   - **Section 5.5 阶段误差分解与负消融启示**：直接统计 `E2E-Frozen` 在 `unique`/`multiple` 失分样本中“前端无候选 vs 后端选错 vs 框紧致度不足（IoU 在 0.25–0.5）”分布，诚实解释为何 `Acc@0.25` 偏低及为何未校准仲裁（`43.6% / 44.0%`）失效。
6. **Section 6 — Limitations & Broader Impact**：坦诚列出 API 底座差异、24 帧均匀采样的几何紧致度边界与对高精度 3D GT 网格完全解耦带来的深度噪声敏感性。
7. **Section 7 — Conclusion**。

### 3.3 引用与证据完整性待核验清单（阶段 5a 强制前置）

在正式修改 `draft_main_conference.md` 前，以下全部引用须通过 `citation-check` 验证真实书目（本清单仅记录草稿现有引用，绝不编造新条目）：
- `Chen et al. (ECCV 2020)` — *ScanRefer*（待核对页码与 DOI）
- `Achlioptas et al. (ECCV 2020)` — *ReferIt3D / Nr3D*（待核对页码与 DOI）
- `Yuan et al. (CVPR 2024)` — *ZSVG3D*（待核对完整作者列表与官方 ScanRefer 口径）
- `Xu et al. (CoRL 2024)` — *VLM-Grounder*（待核对期刊/会议年份与官方基线对比设置）
- `Yan et al. (CVPR 2024)` — *MaskClustering*（待核对完整引用信息及与本文聚类公式差异核实）
- `Li et al. (CVPR 2025)` — *SeeGround*（待核对完整发表年份与论文数据）
- `Wang et al. (EMNLP 2026)` — *TAB-Agent*（需按真实公开版本/arXiv/录用状态核实准确出版信息）
- *EmbodiedBrain*（Codex 评审指出 `技术报告` 中曾提及启发来源，须确认公开论文是否存在并决定是否引用）

---

## 四、人机检查点：等待用户拍板的关键决策

依据 `academic-pipeline` 与 `academic-paper` 人机协同规范，请确认以下三项决策后进入下一步修改：

1. **主攻目标会议梯队选择**：
   - 选项 A：优先投 **ACL / EMNLP 主会或 CoRL**（主讲具身智能体工具效率、`6.4×` 加速、`multiple +5.70pp`、范式解耦与严谨因果消融，当前数据补齐 Suite B 即可冲刺）。
   - 选项 B：目标锁定 **ICCV / NeurIPS / CVPR**（建议额外花十几元单卡成本用开源 `Qwen3-VL-32B-Instruct` 跑通一次 `E2E-Frozen` Dev-250 消除底座差异，再叠加 Suite B 定稿）。
2. **现在是否立刻按本蓝图重写 `draft_main_conference.md` 与 `generate_figures.py`？**
   - 如果确认，我将保留原草稿备份，用 `academic-paper` 的 `revision` 模式逐节按最新 `#014`–`#016` 审计数据重写全稿与 5 张顶会图表（先不触发任何云端 GPU 实验），并在改完后调用 `academic-paper` 的 `citation-check` 核验所有参考文献。
3. **Suite B 官方 `ScanRefer_filtered_val.json` 获取进度确认**：
   - 是否已提交 TUM ScanRefer 官方表单？若近期能拿到该 JSON，可在重写稿件期间预留好表 4 槽位，拿到后立刻完成最后一块零重叠盲测验证。
