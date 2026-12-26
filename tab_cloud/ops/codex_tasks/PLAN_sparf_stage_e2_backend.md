# PLAN_sparf_stage_e2_backend

- 任务目标：基于 2026-12-26 Dev-250 真机全量实测的法医级归因，设计并落地 **Stage E-2 后端转化升级方案**，严格遵循“零 GPU 成本在 `sparf_pool_v2` 离线池上逐项消融验证、不修改任何 Stage D 试点文件 MD5、不触碰 Split-V / Split-T1 / Split-T2”的边界。
- 评审准备：本方案在 Codex 额度恢复后（18:05+）可直接通过 `invoke_codex.py --mode review` 进行独立对抗评审。

---

## 1. Dev-250 真机法医归因（一切设计的唯一实证依据）

对 `tab_cloud/results/results_sparf3d_v2_full250_dev.jsonl`（M4：`Acc@0.5 = 38.00%`、`Ora@0.5 = 54.80%`、`mExt@0.5 = 58.40%`、`unique = 55.43%`、`multiple = 27.85%`）与 `results_sparf3d_full250_dev.jsonl`（M3）及 `results_e2e_full250_v63.jsonl`（v6.3：`multiple = 37.34%`）逐题对齐，发现四项可量化、可逐项消除的硬缺陷：

1. **M4 无条件 Pass-2 存在净负翻转（`+5` 增益 vs `-6` 破坏）**：
   - 全部 48 次 `p1 != p2` 翻转中，仅 7 题终局 `>= 0.50`、41 题终局 `< 0.50`。
   - 对照同前端无 Pass-2 的 M3，**6 道已达标题目（`idx=42, 102, 134, 228, 241, 248`，IoU `0.51–0.79`）被 Pass-2 反向翻错至 `0.00–0.19`**，反而多于翻对的 5 题（`143, 173, 199, 236, 239`）。
   - 根因：M4 在 `len(finalists) >= 2` 时无条件跑 Pass-2，且 Pass-2 **同时丢弃了全局序数排名、其余同类邻居位置与广角真实房间图**，仅靠两张局部裁切与双点 BEV 极易幻觉反转。
2. **14/14（100%）的 `FG_top5_drop` 全部发生在高密度房间（`N >= 10`）**：
   - `n_clusters` 分布：`[10, 17, 21, 27, 30, 37, 37, 39, 39, 47, 47, 55, 55, 55]`，其中 13/14 达到 `N >= 17`，9/14 为 `PROXIMITY_ONLY`，另有 3/14（`idx=93, 107, 142`）已由 B3 空 `explicit_anchors=[]` 修复覆盖。
   - 根因：在 30–55 把椅子的密集会议室/教室中，Top-5 截断过窄且无空间分散度机制，得分接近的候选全部扎堆在桌子同一侧。
3. **23/28（82.1%）的 `VLM_wrong_pick` 含方向/关系关键词，且 18/28（64.3%）位于 `ANCHOR_FACING`**：
   - 典型失败集中于 `"to the left/right of <anchor>"`（`idx=60, 132, 134, 136, 153, 157, 168, 200, 228`）。
   - 根因：当锚点位于房间中部或非贴墙位置时，以房间中心指向锚点建立的 `ANCHOR_FACING` 朝向与真实最佳广角相机视角可能存在 `> 75°` 甚至 `180°` 夹角，但现行度量表仅给规范系 `(dx, dy)`，未给出真实广角相机坐标 `(cam_dx, cam_dy)` 及两系夹角告警。
4. **9 条 `multiExt@0.5` 达标机会中有 4 条未进入 Pass-2**：
   - `idx=5, 161, 163, 214` 的 `two_pass_used == False`（`p2=0`），另有 `70, 176, 178, 223, 245` 为 `p2=1`；其中 7/9 的 `n_selected_complete == 0`（纯 2D 重投影紧致度未能挑出完整门/桌/垃圾桶）。
   - 根因：双尺度选择不能绑定在 Pass-2 上，必须作为**独立于 Pass-2 的胜出后轻量化视觉裁决**。

---

## 2. 四项正交、独立可开关的 Stage E-2 后端模块

全部实现于**独立新模块** `TAB-Agent/agent/tools/sparf_backend_v3.py` 与离线消融评估器 `tab_cloud/eval_sparf_stage_e.py`，**零改动** Stage D 工单涉及的 16 个文件（保证 16/16 MD5 100% 不变）：

### E2-A：密集群自适应 Top-7 + 空间分散度 MMR（`--e2a`）
- 触发条件：仅当 `n_clusters >= 10` 时将 `top_m` 从 5 升至 `top_m_dense = 7`（`N < 10` 维持 5，零额外视觉拥挤）。
- 8 色高对比色盲安全色板 `PALETTE_8` 与 2×4 清晰 RGB 网格。
- 空间分散度 MMR（Maximal Marginal Relevance）：前 4 名严格按因子图原分数锁定（绝不打乱高置信排序）；从第 5 名起（若 `N >= 12` 且与第 1 名分差小于 `0.25`），在 NMS 去重后的剩余候选中按 `fg_score + mmr_lambda * min_dist_norm`（`mmr_lambda = 0.20`）挑选空间覆盖互补的候选，防止 55 椅房间所有入围者扎堆在同一桌角。

### E2-B：双参考系一致性诊断与实景相机坐标列（`--e2b`）
- 计算最佳广角实景相机 `T_wide` 的水平朝向与当前规范参考系 `ref_frame['fwd']` 之间的有向夹角 `frame_disagreement_deg`。
- 为每个入围候选追加实景相机坐标 `(cam_dx, cam_dy)` 与 `cam_LR_rank`。
- 当 `frame_disagreement_deg >= 75°` 或锚点距房间中心 `< 0.85 m` 时，在度量表顶部与提示词中显式打印双系对齐告警，提醒 VLM 结合实景广角图核对左右/前后，而非机械套用可能 180° 翻转的规范系 `dx`。

### E2-C：上下文保留 Pass-2 + 反破坏翻转门控 + 密集群 Top-3（`--e2c`）
- **选择性门控（`should_trigger_pass2_gated`）**：不再对所有 `N >= 2` 无脑跑 Pass-2；当 Pass-1 同时满足 `attr_verdict == 'match'`、`rel_verdict == 'match'`、未给出强竞争次选（`runner_up` 为空）且因子图 Top-1/Top-2 裕度 `>= 0.15` 且无方向歧义告警时直接接受 Pass-1（省时且防无端翻错）。
- **密集群 Top-3**：当 `N >= 8` 且候选包含明确 3 名竞争者（Pass-1 选、Pass-1 次选、因子图 Top-1/2）时，Pass-2 允许 3-way 对比，避免真值在 Pass-1 排第 3 被提前丢弃。
- **上下文保留渲染**：Pass-2 绝不再丢弃全局上下文，必须同时提供：
  1. **全候选灰底上下文 BEV**：所有非 Pass-2 候选以低饱和灰点+小号保留在 BEV 上，Pass-2 竞争者高亮粗框标注，完整保留整排椅子/相邻物体几何；
  2. **广角实景图**：复用 Pass-1 实景广角视图；
  3. **2/3 格高分辨率并排特写条带**（保留 `require_all=True` 空白面板拒收）；
  4. **全局序数表**：保留全池 `global_lr_rank` 与距锚点距离；
  5. **反翻转惯性约束**：明确告知 Pass-2 哪一个是全房视角下的 Pass-1 胜出者，仅当发现确凿相反的视觉或 3D 度量证据时才允许翻转。

### E2-D：独立于 Pass-2 的胜出后双尺度视觉裁决（`--e2d`）
- 触发条件：在最终候选 `k*` 确定之后执行，**与 `two_pass_used` 完全解耦**；仅当 `k*` 同时拥有 `atomic_bbox` 与 `complete_bbox`、`IoU_3D(atomic, complete) < 0.85` 且体积比 `1.05 <= V_comp / V_atom <= 3.50` 时触发。
- 渲染单张并排双框对比图（左：紧致 `atomic` 青色实框；右：完整 `complete` 品红实框，投影到 `k*` 最佳真实 RGB 视角），附带两者 3D 尺寸 `W×D×H` 与高度范围 `[z_min, z_max]`。
- 用极轻调用（`thinking=0`、`max_tokens=160`）输出 `{"extent": "atomic"|"complete", "reason": "..."}`；非法输出安全回退到 `atomic`。

---

## 3. 验收标准与隔离边界

1. **零 Stage D 漂移**：`RUN_TICKET_sparf_pool_v2_pilot16.md` 列出的全部 16 个文件 MD5 保持 **100% 字节不变**。
2. **本地回归与单测**：新增 `tab_cloud/tests/test_sparf_stage_e2.py`（>= 12 项单测）与既有 54 项单测全部通过（>= 66/66 PASS），纯 LF（`cr=0`）。
3. **无 GPU 实数据验证（已实测）**：在本地已有的 `tab_cloud/e2e_results/frozen_pool_dev250/`（250 题真实点云池，CPU 10.74 秒、0 GPU、0 API）上验证 E2-A（`Top-5 -> Top-7 + MMR`）：
   - 全集 `@0.50` 召回：`Top-5 = 121/132 (91.67%)` -> `Top-7 no-MMR = 124/132 (93.94%)` -> `E2-A (Top-7 + MMR) = 125/132 (94.70%)`（`+4 / -0` 零回退，均入围数仅 `4.79`）；
   - 高密度房间（`N >= 10`）召回：`20/29 (68.97%)` -> `24/29 (82.76%)`（`+13.79pp`），直接找回 `idx=25, 120, 225, 240` 四道密集 `multiple` 难例。
4. **严格防泄漏**：`Split-V (Locked-Val-300)`、`Split-T1 (Holdout-250)` 与 `Split-T2 (Nr3D-250)` 本阶段 100% 不可触碰。
