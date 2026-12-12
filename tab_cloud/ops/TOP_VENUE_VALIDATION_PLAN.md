# 顶会级三套件验证总方案（Top-Venue Validation Protocol）

> 冻结日期：2026-12-12 | 目标配置：`E2E-Frozen`（`E2E-v6.3` + 零额外调用开销 `alt_fp_path`，**关闭** `--dual_view_always`）

## 0. 冻结配置规格（Zero Tuning Invariant）

所有未见过样本测试（Suite B / C）与对比基线均**严格禁止**调整任何阈值、提示词、超参数或候补规则：

- 前端采样与聚类：`k_frames=24`，`expand_extra_frames=12`（`m2_trigger_max_base=5`, `m2_max_add=3`, `m2_min_score=0.50`），`thresh=0.45`，`tau_vc=0.55`，`base_keep=10`，`max_clusters=14`，`landmark_weight=0.75`，`anchor_frames=16`，`fallback_coarse_frames=64`。
- 后端两段式推理：`direct_finalist_max_n=4`，`shortlist_max_k=3`，`shortlist_pad_min=2`，`no_tiebreak=True`，`dual_view_verify=True`，`dual_view_min_clusters=5`，`dual_view_always=False`（`v6.3` 自适应快退 + `alt_fp_path` 第 4 视角原图注入）。
- 阶段 3 几何补全：`core_max_orig_frames=2`，`core_min_vol_ratio=0.90`，`core_max_vol_ratio=2.5`，`core_max_xy_ratio=2.2`，`no_floor_ground=True`。
- 模型与解码：`api:qwen3.5-35b-a3b`，`TAB_THINKING=1`，`TAB_IMG_MAX_SIDE=1024`，`TAB_API_MAX_TOKENS=4096`，`TAB_GEN_TEMPERATURE=0`；对照 `TAB-Base` 同源使用 `api:qwen3.5-35b-a3b`（`TAB_THINKING=0`，`TAB_IMG_MAX_SIDE=800`，`TAB_API_MAX_TOKENS=2048`）。

---

## 1. Suite A：同候选池与同掩码因果消融（ScanRefer Dev 250）

### 科学假设与反事实控制
回答审稿人“各模块是否只是堆砌工程”的核心质疑，在不重新调参的前提下隔离四大机制的独立净贡献：

1. **A0（已实测同池配对）自适应跨视角交叉核验**：在 `E2E-v6.3` 单次全量跑法内部记录的同一候选池上，对比 `SingleView (pre-refine)` vs `DualView (pre-refine)` vs `DualView + CoreRefine`。
   - 观测目标：配对翻转（实测已得 `+7/-0`, `p=0.0156`, `39.60% -> 42.40%`）。
2. **A1（零 SAM 消耗）2×2 后端空间表征析因消融**：
   - 先用 `e2e_harness_eval.py --dump_pool_dir ... --dump_pool_only` 一次性冻结导出 250 条 GT-free 前端 3D 候选池（含第一人称图、真彩特写拼图、候选点云与锚点）。
   - 随后在零 GPU 消耗下运行 `ablate_matched_pool.py --arm all`，严格固定 Image 1 / Image 3 / 解码配置与候选顺序，仅切换 2×2 双因素：
     - `world_notbl`：未旋转 World-Frame BEV（仅绘相机朝向箭头）+ 无 3D 空间表
     - `hbev_notbl`：相机朝上 Heading-Up BEV + 无 3D 空间表
     - `world_tbl`：未旋转 World-Frame BEV + 显式 3D 空间关系表
     - `hbev_tbl`：相机朝上 Heading-Up BEV + 显式 3D 空间关系表
   - 主观测量：全集及方向关系子集（`left/right/front/behind/closest/farthest/...`）的 `@0.5`、`mIoU`、成对 McNemar `p`、场景聚类 Bootstrap 95% CI，以及 `2×2` 交互风险差 `(hbev_tbl - world_tbl - hbev_notbl + world_notbl)` 95% CI。
3. **A2（同 SAM3 掩码配对）前端聚类消融**：
   - 使用 `ablate_clustering_frontend.py` 对同一组 24 帧 SAM3 `thresh=0.45` 掩码分别运行：
     - `AABB-Union` 基线：仅用 3D AABB `IoU >= 0.25` 并查集连通分量 + 相同清洗与 top-14 截断
     - `View-Consensus`（本文方法）：深度遮挡感知可见性投影 + 共视投票矩阵 + 同帧互斥 + 凝聚聚类
   - 主观测量：`Oracle@0.5`、`Oracle@0.25`、`Oracle mIoU`、`mean_clusters` 及配对 McNemar `p`。

---

## 2. Suite B：场景严格不相交 ScanRefer Holdout 盲测（Zero-Overlap Validation）

### 科学假设与硬约束
1. **零重叠不变式**：使用 `build_scanrefer_holdout.py` 从 `ScanRefer_filtered_val.json` 剔除当前 115 个开发场景，按 `unique / multiple` 比例分层轮询抽取 `n=250` 条全新查询（`seed=2026`），强制校验 `len(holdout_scenes & dev_scenes) == 0`。
2. **同场公平对比**：在相同 Holdout Split、相同 ScanNet RGB-D/几何、相同 SAM3 权重与相同 API 模型下运行 `E2E-Frozen` 与 `TAB-Base`。
3. **验收标准**：
   - 审计脚本 `audit_validation_suites.py --suite holdout` 在发现任何场景交集时直接报错中止。
   - 同时汇报相对 Holdout `TAB-Base` 的配对 Acc@0.5、Acc@0.25、mIoU、`unique`/`multiple` 差值、场景聚类 95% CI 与冷/热延迟（mean / p50 / p95 s/q），以及与 Dev-250 `TAB-Official` 参考线的对照。
   - 验证核心科学结论可外推：`E2E-Frozen` 在未见场景中保持对 `TAB-Base` 至少 **5–6 倍加速**且在 `multiple` 空间消歧上稳定占优、总体不输或胜出。

---

## 3. Suite C：跨数据集 Nr3D 零调参双口径验证（Complete 250）

### 科学假设与硬约束
1. **补齐完整 250 分母**：通过 `download_scenes_bulk.py` 下载原缺失的 18 个 ScanNet 场景（40 条查询，补齐全部 99 个场景 250 条），消除旧版 210 条的缺失偏差。若仍有缺失，由审计器按场景与 `easy/hard` 分布显式披露。
2. **严禁跨库调参**：完全沿用 ScanRefer 冻结参数运行 `E2E-Frozen` 与同集同配 `TAB-Base`。
3. **双口径全量化验收**：通过 `audit_validation_suites.py --suite nr3d` 同时输出：
   - **ReferIt3D Official Instance Match**（完全对齐 `TAB-Agent/result_nr3d.py`）：`overall / easy / hard / dep / indep`，以及与 `TAB-Agent/results/nr3d_results.json`（匹配键 `(scene_id, object_id, description)`）对照；
   - **3D IoU 口径**（`mIoU / @0.25 / @0.5`）及与 ScanRefer Dev-250 重叠 81 场景 vs 未见 18 场景的分层切片；
   - 验证自我中心 Heading-Up 表征与跨视角核验在视角依赖子集 `dep` 上的泛化增益（配对 McNemar + 场景聚类 95% CI）。

---

## 4. 预算与执行优先级建议

| 执行顺序 | 任务 | 预计 RTX 3090 耗时 | 预计 API 开销特点 | 关键交付产物 |
|---|---|---|---|---|
| **1（最低门槛立即可做）** | Suite A Step 1（`pool`）+ Step 2（`cluster`） | 约 35–45 分钟 | **0 下游 VLM 调用**（仅 query text parse 或复用缓存） | `frozen_pool_dev250/`、`clustering_aabb_vs_vc.jsonl` |
| **2（零 GPU，可本地/CPU 并行）** | Suite A Step 3（`backend` 4 臂）+ Step 4（`audit`） | **0 分钟 GPU** | 4 × ~220 次 API 调用（CPU 并行跑完即关机） | `summary_suite_a_ablation.txt` |
| **3（最高顶会含金量）** | Suite B（Holdout 250：`prep` + `e2e` + `base`） | `e2e` ~6h；`base` 按需分段跑 | `E2E-Frozen` + `TAB-Base` 同集对照 | `summary_suite_b_holdout.txt` |
| **4（跨库收官）** | Suite C（Nr3D 补齐 18 场景 250：`prep` + `e2e` + `base`） | 下载 15m + `e2e` ~6h | 重点验证 `dep` / `hard` 与 `TAB-Base` 配对 | `summary_suite_c_nr3d.txt` |
