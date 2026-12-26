# PLAN_sparf_m2：SPARF-3D 第二里程碑（支柱 I 次模视锥与双层词法 + 支柱 II 观测表面三维超点与位置-包络森林 + 端到端路由接入）

## 1. 目标与边界

本里程碑严格承接 `paper/NEXT_GEN_FIRST_PRINCIPLES_BLUEPRINT.md` 的 **Milestone 2** 与已验收的 **Milestone 1（Pillar III 零 VLM 因子图 + 规范视角渲染）**，离线构建全部前端核心创新模块并无侵入式接入 `e2e_harness_eval.py --arch sparf3d`，使整套系统在单张 24 GB 显卡上开箱即用：

1. **Pillar I（`TAB-Agent/agent/tools/sparf_frustum.py`）**：
   - **I-A SE(3) 次模视锥覆盖选帧**：在 CPU 上（`<25 ms/场景`）基于稀疏深度体素与水平四象限视角角，用惰性贪心次模最大化选出 $K_0=24$ 高覆盖主帧，彻底替代均匀 `linspace` 消除手持停顿废帧；同时提供**锚点引导三维搜索球视锥变焦选帧器**（`select_anchor_frustum_zoom_frames`，为 M3 Pillar IV 预留）。
   - **I-B 非破坏性词法层级与共享视觉骨干解码**：构建 `(c_spec, c_head, synonyms)` 校准双层提示（绝不执行旧代码 `raw_clusters = alt_clusters` 破坏性覆盖），单次 SAM 3 前向同时保留高置信核（`>=0.45`）与软概率边缘支持（`0.20..0.45`），并在 `Sam3Model` 支持 `get_vision_features` 时跨词复用图像特征（自动安全回退）。
2. **Pillar II（`TAB-Agent/agent/tools/sparf_superpoints.py`）**：
   - **按场景缓存的观测表面三维几何超点图（Observed-Surface 3D Superpoints）**：仅覆盖已观测深度点云（严格遵守 ScanNet 观测表面连续性定律，桌底未观测阴影区无超点故零向下幻觉），估计 PCA 法向量、RANSAC 主地板与墙面硬边界，按凹法向折痕、平面边界与颜色/距离跳变切分 `~200–700` 个几何超点。
   - **可见性归一化软掩码亲和度 + 自由空间射线雕刻**：用深度遮挡可见性 $v_{jt}$ 归一化软概率 $\bar{A}(s_j)$（斜向仅见几帧的椅腿不被遮挡帧分母惩罚；全帧可见但掩码恒为 0 的前景书桌被彻底排斥），用深度穿透率 $\phi_j$ 剔除飞点并在相邻超点间检测自由空间空隙拆分粘连实例。
   - **两层位置-包络森林（Locus-Extent Forest）与二维重投影紧致度裁决**：细粒度互斥聚类 + 双峰密度谷切分确立互不重叠物理位置 $\mathcal{L}$，局部支撑吸纳 + 近距无互斥同源合片生成完整态包络 $B_k^{\text{complete}}$，以二维软掩码内外紧致度得分在 `atomic` 与 `complete` 之间自动裁决最终三维框（或交由后端裁决）。
3. **端到端统一编排与无侵入接入（`TAB-Agent/agent/tools/sparf_pipeline.py` + `tab_cloud/e2e_harness_eval.py` `--arch sparf3d`）**：
   - 保持 `e2e_harness_eval.py` 默认 `--arch legacy`（即 `v6.3`）**100% 比特级不变**；
   - 新增 `--arch sparf3d` 路由串联 `Pillar I -> Pillar II -> Pillar III`（含在线实拍最优帧 `t*(k)` 决胜联排渲染），严格沿用 `run_id` SHA-256 manifest、GT 物理隔离与 `_StageProfiler` 显存耗时剖析契约；
   - 同时支持 `--dump_pool_dir` 导出 `SPARF` 超点森林池以便离线复核。

### 绝对边界
- **禁止**修改任何冻结结果文件、M1 已通过测试逻辑或 `v6.3` 默认执行路径。
- **禁止**在推理阶段读取 `gt_bbox` / `object_id` / `type` / `paper_iou` 或真值 `.ply` 网格。
- **禁止**运行 `git commit` / `git push` 或连接 AutoDL。

---

## 2. 模块详细设计

### 2.1 `TAB-Agent/agent/tools/sparf_frustum.py`
1. `select_submodular_frustum_frames(all_triples, info, axis, k_frames=24, voxel_size=0.25, scan_cap=160, dep_cache=None) -> tuple[list[int], dict]`
   - 当 `len(all_triples) <= k_frames` 直接返回全部索引；否则先在全序列均匀预筛至多 `scan_cap` 帧（避免打开 2,000 张 PNG 引发磁盘 I/O 瓶颈）。
   - 对每帧读取深度图（命中 `dep_cache` 复用），取 `16 x 12` 稀疏网格有效像素（`0.4m <= d <= 4.5m`），反投影并经 `axis` 对齐至世界坐标，量化为整数体素键 `(vx, vy, vz, q)`，其中 `q ∈ {0, 1, 2, 3}` 为相机到体素水平方向四象限；权重 $w = \exp(-((d - 1.8)/1.4)^2)$。
   - 若深度图缺失或损坏，自动回退为纯 SE(3) 位姿最远点覆盖（`d_pos + 0.85 * d_angle`）确保永不崩溃。
   - 使用 `heapq` 惰性贪心最大化 $F(S) = \sum_{(x,q)} \max_{t \in S} w(x,q,t)$，返回按原始帧序排列的 `k_frames` 索引及覆盖率统计（`n_voxels_covered`, `coverage_ratio_vs_all`, `elapsed_ms`）。
2. `select_anchor_frustum_zoom_frames(all_triples, search_center, search_radius, info, axis, exclude_indices=(), k_zoom=8) -> list[int]`
   - 纯位姿几何计算（`<5 ms` CPU，无需读深度图）：将三维搜索球中心 `search_center` 投影至所有候选相机，过滤在相机背后或超出视场外的帧，按理想观测距离（`1.2–3.0 m`）、画面居中度与**贪心方位角多样性**（优先覆盖不同水平方位扇区）选出最多 `k_zoom` 个未采样帧。
3. `build_lexical_hierarchy(target_cls: str, description: str, alt_cls: str = '') -> dict`
   - 规范化具体词 `c_spec`，按词法表 + 末尾中心名词规则推导几何上位中心词 `c_head`（若与 `c_spec` 不同）及备选同义词列表 `synonyms`（如 `'fridge freezer' -> c_spec='fridge freezer', c_head='refrigerator', synonyms=['fridge']`；`'bookshelf' -> c_spec='bookshelf', c_head='shelf', synonyms=['bookcase']`；`'end table' -> c_spec='end table', c_head='table', synonyms=['nightstand', 'side table']`；`'counter/desk'` 拆为双对等词）。
4. `segment_multi_prompt_shared_vision(proc, model, raw_image, prompts, soft_thresh=0.22, head_weight=0.72) -> dict[str, list[dict]]`
   - 对单个图像，优先检测 `hasattr(model, 'get_vision_features')` 尝试共享图像特征编码（异常时无缝回退标准 `segment_mask` 路径）；
   - 单次解码使用 `threshold=soft_thresh`（默认 `0.22`），保留每个检出实例的 `mask`（bool）、`score`（float）与 `prompt_weight`（`c_spec=1.0`, `c_head=head_weight`），提供 `merge_frame_prompt_instances` 按 2D IoU `>= 0.70` 非破坏性去重并保留更高加权分数。

### 2.2 `TAB-Agent/agent/tools/sparf_superpoints.py`
1. `build_observed_superpoints(pts_scene, cols_scene, voxel_size=0.04, k_nn=12, concave_cos_thresh=0.82, max_voxels=35000) -> dict`
   - 仅从已观测 `pts_scene` 体素哈希下采样（`0.04 m` 网格），绝对不生成未观测区域点。
   - 用 `cKDTree` 计算 `k_nn=12` 邻域局部协方差最小特征向量得法向量 $\mathbf{n}_p$（批量矩阵向量化特征分解 `np.linalg.eigh`，30k 点 `<120 ms` CPU！），按点到房间中心方向一致定向。
   - 检测主地板平面（`z <= z_p03 + 0.06 m` 且 `|n_z| >= 0.85`）与外围垂直墙面（距房间 2%–98% 边界 `<= 0.12 m` 且 `|n_z| <= 0.28`），标记 `is_floor` / `is_wall`。
   - 基于 3D 邻接边权做快速并查集区域生长切分几何超点：
     - 跨地板/墙面标签禁止合并；
     - **凹法向折痕断开**：若 `(p_j - p_i)·n_i > 0.015` 且 `|n_i·n_j| < concave_cos_thresh`（~35°），断开（分离椅座与前景遮挡书桌或墙角）；
     - 超过最大跨度（`0.55 m`）或法向夹角 `> 38°` 断开；
     - 剔除 `< 4` 体素的孤立噪点，输出 `superpoints` 列表（`sp_id, pts, cols, center, bbox, normal, is_floor, is_wall, n_voxels`）与超点邻接表 `sp_adj`（区分平滑邻接边与折痕边）。
   - 该结果直接缓存在 `scene_cache[scene]['sp_graph']` 中，同场景多道查询 100% 复用！
2. `lift_masks_to_superpoints(sp_graph, frame_obs, info, axis, depth_tol=0.08, free_space_margin=0.10, free_space_max_ratio=0.40) -> dict`
   - `frame_obs` 为列表，每项含 `{'frame_idx', 'T_d2w', 'depth_m', 'instances': [{'mask', 'score', 'weight', 'inst_uid'}]}`（可由真实 SAM 3 产出，也可由纯 CPU 合成深度+掩码在单测中直接驱动！）。
   - 对每个超点取最多 8 个代表点投影至所有帧：
     - 统计在视场内帧数 `n_in_fov`、深度一致可见帧数 `n_vis`（`|z_proj - d_obs| <= depth_tol`）、自由空间穿透帧数 `n_free_viol`（`d_obs > z_proj + free_space_margin`）；
     - 计算自由空间违规率 `phi_j = n_free_viol / max(1, n_in_fov)`，剔除 `phi_j > free_space_max_ratio` 的飞点超点；
     - 计算**可见性归一化软亲和度**：$\bar{A}(s_j) = \frac{\sum_t v_{jt} \tilde{m}_{jt}}{\sum_t v_{jt} + \epsilon}$（其中 $\tilde{m}_{jt} = \text{score} \cdot \text{weight}$ 为帧 $t$ 命中超点 $s_j$ 的最高实例软分，未命中为 `0`！）；
     - 记录每帧命中超点 $s_j$ 的主实例 ID `frame_inst_map[j][t]`（仅记录 `score >= 0.35` 的明确实例）用于同帧互斥与跨帧共现计算。
3. `build_locus_extent_forest(sp_graph, sp_stats, frame_obs, info, axis, seed_thresh=0.45, support_thresh=0.22, tau_fine=0.62, max_merge_gap=0.12) -> list[dict]`
   - 仅考虑非地板、非墙面、非自由空间飞点的超点，筛选种子超点（$\bar{A}(s_j) \ge \text{seed\_thresh}$）。
   - 在种子超点间计算成对共视相似度（跨帧共属同一实例比例）与**同帧互斥矩阵**（同一帧内分属两个不同 `inst_uid` 永不合并！）及**中点自由空间空隙检查**（两相邻超点中点若在可见帧中被深度射线穿透过，则施加互斥断开相邻椅子 `4A`！）。
   - 用平均链互斥聚类（`tau_fine=0.62`）构建细粒度**物理位置簇 $\mathcal{L}$**；若某位置水平跨度 `> 1.05 m` 且沿主水平轴 9 桶直方图存在深谷（谷值 `<= 0.35 * min(左峰, 右峰)`），拆分为两个独立子位置簇。
   - 对每个位置簇 $k$ 构造最多 2 个包络态：
     - `atomic_bbox`：核心种子超点（经温和离群过滤，不再做粗暴单连通 `DBSCAN argmax` 截肢！）拟合的稳健 AABB；
     - `complete_bbox`：在 `sp_adj` 平滑邻接图上做 2 跳 Voronoi 保护广度优先扩展（只吸纳非地板、非墙面、无互斥冲突、最近核心为 $k$ 且 $\bar{A}(s_j) \ge \text{support\_thresh}$ 的连续支撑超点，并合入 `gap <= max_merge_gap` 且无互斥的同源近距残片）拟合的完整态 AABB。
   - **二维重投影紧致度裁决（`select_extent_by_2d_tightness`）**：当 `IoU(atomic, complete) < 0.92` 时，将两框投影至该位置可见度最高的 3 帧，计算 `J(B) = mean_t (mask_fill_inside_box - 0.5 * non_mask_bleed_ratio)`（兼顾覆盖核心+支撑掩码且惩罚溢出到背景/遮挡物），选出胜出 `bbox` 并同时在字典中保留 `extents: {'atomic': ..., 'complete': ..., 'selected': ...}` 供审计与诊断！

### 2.3 `TAB-Agent/agent/tools/sparf_pipeline.py` & `tab_cloud/e2e_harness_eval.py`
- `sparf_pipeline.py` 封装完整的单题 `run_single_query_sparf3d(...)`，依次调用：
  1. 结构化查询解析 + `build_lexical_hierarchy`；
  2. `select_submodular_frustum_frames` 选出 $K_0=24$ 高覆盖主帧（并在场景首次加载时缓存 `sp_graph = build_observed_superpoints(pts_scene, cols_scene)`）；
  3. 共享特征双层提示 `SAM 3` 扫描目标与显式锚点；
  4. `lift_masks_to_superpoints` + `build_locus_extent_forest` 生成物理位置-包络森林（直接兼容 M1 `clusters_meta` + `clusters_pts` 格式，且不再做盲目 `Top-14` 截断！）；
  5. 调用 M1 `sparf_factor_graph`（零 VLM 全池三维因子图 -> Top-5）+ `sparf_canonical_view`（在线模式为每个决胜候选渲染**专属最优实拍 RGB 帧裁剪联排** + 规范参考系 BEV + 精确三维简表）-> 单次短输出 VLM 裁决！
- `tab_cloud/e2e_harness_eval.py` 仅增加 `--arch {legacy,sparf3d}`（默认 `legacy`，`cfg_sig` 仅在 `arch != 'legacy'` 时写入 `'arch': args.arch`，确保旧版 `run_id` **100% 比特级不变**！）。

---

## 3. 请只读评审子智能体重点核查的问题

1. **`Sam3Model` 共享视觉特征接口风险**：在当前 `transformers 5.4.0` 与 `sub_tools.py` 中，`segment_mask` 使用 `seg_processor(images=raw_image, text=prompt, return_tensors="pt")` 和 `seg_model(**inputs)`。直接猜测 `get_vision_features` 或 `vision_embeds` 关键字参数是否存在静默失败或额外显存占用风险？如何设计 100% 安全且易测的封装？
2. **超点法向与凹折痕计算效率**：在 30k 体素上跑 `cKDTree` + 批量 `np.linalg.eigh` + Union-Find 区域生长，在纯 CPU 上实际耗时是多少？是否存在退化（例如薄椅腿仅 3–4 个体素被 `< 4` 噪点阈值误删、或水平桌面与垂直桌腿在 90° 凸角被误当成凹折痕断开）？
3. **自由空间射线雕刻的深度分辨率对齐坑点**：ScanNet 彩色图分辨率 `1296x968`（`fx_color, fy_color`），而深度图分辨率 `640x480`（`fx_depth, fy_depth`）！投影校验 `depth_m[v_d, u_d]` 与投影校验 `mask[v_c, u_c]` 必须使用各自的内参/尺寸缩放，防止坐标错位导致所有自由空间检查误判！
4. **`e2e_harness_eval.py` 向后兼容与 `cfg_sig` 哈希保护**：确认新增 `--arch sparf3d` 及相关可选参数绝不改变 `--arch legacy` 既有 `run_id` 哈希与任何既有单元测试结果。
