# PLAN_sparf_m1：SPARF-3D 第一里程碑（零 GPU 本地防过拟合划分 + Pillar III 参考系因子图与规范视角后端）

## 1. 目标与边界

本里程碑严格落实 `paper/NEXT_GEN_FIRST_PRINCIPLES_BLUEPRINT.md` 的 **Milestone 1（纯本地零云端 GPU）**，交付两项核心能力并在 `frozen_pool_dev250` 上提供严格受控、GT 物理隔离的等候选池验证闭环：

1. **零额外下载防过拟合锁定验证集（`Split-V: Locked-Val-300`）**：
   基于本地已有的 `tab_cloud/holdout_data/ScanRefer_filtered_val.json`（全部 141 个 ScanRefer val 场景、9,508 条查询），确定性构造 `scanrefer_locked_val_300.json` 与 SHA-256 锁定清单，与 `Dev-250`（`anno_250_with_gt.json`）及 `Holdout-250`（`scanrefer_holdout_250.json`）保持**100% 零目标物体重叠**，支持后续云端 `--attach_gt_only` 挂载精确 `gt_bbox`（沿用 `build_scanrefer_holdout.py` 规范）。
2. **SPARF-3D Pillar III 后端核心引擎（零 VLM 全池因子图 + 解耦三参考系规范渲染 + 等池评测脚本）**：
   在完全冻结的 `frozen_pool_dev250` 三维候选池（`pool_q000..249.{json,npz}` + `imgs/qXXX_{fp,gal}.jpg`）上，彻底替代 `v6.3` 的自我中心 `Heading-Up BEV`、`Pass-1` VLM 初筛与 8 色循环撞色，实现：
   - **Pillar III-A（`sparf_factor_graph.py`）**：显式解耦三套认知参考系正交基（`ANCHOR_FACING` / `ANCHOR_INTRINSIC` / `ROOM_ENTRY`），在 CPU 上 `<5 ms/题` 零 VLM 调用完成全池三维空间关系与序数因子评分，直接选出 Top-$M$（默认 $M=5$）决胜候选并输出精确三维关系简表。
   - **Pillar III-B（`sparf_canonical_view.py`）**：以 5 色盲安全高对比色渲染**参考系对齐规范 BEV**（`fwd_2d` 严格朝正上方，绝不用随机主相机 `T_best`），并为每个决胜候选渲染**100% 可见的专属视角联排**（离线冻结池模式基于 `pts_scene` + `cols_scene` + `c_k_pts` 从可通行内部正对候选渲染彩色三维斜视图并结合 `gal_img` 原色特写；在线模式接口预留 `raw_frames` 实拍最优帧选择）。
   - **等池受控评测器（`eval_sparf_m1_pool.py`）**：严格遵循 `ablate_matched_pool.py` 的 GT 物理隔离、`run_id` SHA-256 manifest、断点续跑与 Token/耗时统计契约，支持 `--dry_run_offline`（0 API 调用纯 CPU 诊断）与 `--run_vlm`（单次短输出规范 VLM 裁决，无 Pass-1 调用，兼容 `offline_eval_audit.py` 离线全精度审计）。

### 绝对边界（严禁越界）
- **禁止**修改任何冻结历史结果文件（`results_*.jsonl`、`audit_r1_revision.json`、`frozen_pool_dev250/*`、`anno_250_with_gt.json`、`scanrefer_holdout_250.json`）。
- **禁止**在推理阶段读取 `gt_bbox`、`object_id`、`type` 或 `paper_iou`（物理隔离 GT）。
- **禁止**修改 `v6.3` 既有代码路径的默认行为（`e2e_harness_eval.py`、`gt_b4_harness.py`、`view_consensus.py` 在 M1 保持只读不动）。
- **禁止**运行 `git commit` / `git push` 或连接 AutoDL。

---

## 2. 计划新增文件清单与详细设计

### 2.1 `tab_cloud/build_locked_val_split.py`
- 输入：`--raw_val`（默认 `tab_cloud/holdout_data/ScanRefer_filtered_val.json`）、`--dev_anno`（默认 `tab_cloud/anno_250_with_gt.json`）、`--holdout_anno`（默认 `tab_cloud/holdout_data/scanrefer_holdout_250.json`）、`--out`（默认 `tab_cloud/holdout_data/scanrefer_locked_val_300.json`）、`--n`（默认 `300`）、`--seed`（默认 `20261225`）、`--attach_gt_only`、`--scene_dir`。
- **零泄漏硬不变量**：
  - 定义 `forbidden_objs = {(scene_id, int(object_id))} for r in dev_anno + holdout_anno`。
  - 任何候选行若 `(scene_id, int(object_id)) in forbidden_objs` 或 `(scene_id, int(object_id), str(ann_id))` 在既有集中，一律剔除。
  - **两层均衡抽样**：
    - `stratum_scene_disjoint`（目标 150 题，若非 Dev 场景中与 Holdout 零目标重叠的可用池不足 150 则取全部并在 manifest 如实记录）：仅从 `scene_id not in dev_scenes` 的 26 个非 Dev 场景中按场景轮询均匀抽样（优先 unique/multiple 均衡）；
    - `stratum_hard_object_disjoint`（补足至总计 `n=300` 题）：从剩余合法零目标重叠池中按 `multiple` / 含方位与序数词的困难查询优先按场景轮询均匀抽样，限制单场景与单物体最大抽样数防止场景内相关（ICC）过高。
  - 输出与 `scanrefer_holdout_250.json` 完全兼容的 JSON 列表（含 `idx`, `scene_id`, `object_id`, `object_name`, `description`, `type`, `ann_id`, `stratum`）+ `.manifest.json`（含 `sha256`, `dev_obj_overlap == 0`, `holdout_obj_overlap == 0`, 场景数、unique/multiple 分布与各层配额）。

### 2.2 `TAB-Agent/agent/tools/sparf_factor_graph.py`
纯 CPU 模块（仅依赖 `numpy`、`scipy.spatial.cKDTree`、Python 标准库），暴露四个清晰接口：

1. `extract_spatial_cues(description: str, target_cls: str = "", explicit_anchors: list[str] | None = None) -> dict`
   - 确定性正则 + 词典解析器（并支持可选 `llm_override: dict` 透传），输出：
     - `frame_mode`: `"ROOM_ENTRY" | "ANCHOR_INTRINSIC" | "ANCHOR_FACING" | "PROXIMITY_ONLY"`
       - 含 `enter / entering / doorway / entrance / walk in / corner of the room / center of the room / far end / north / south / east / west` 且无强内禀指向时优先 `ROOM_ENTRY`；
       - 含 `facing / in front of / back of / foot of` 且锚点为具固有正面家具（`tv / monitor / desk / chair / couch / sofa / bed / fridge / refrigerator / toilet / stove / microwave / sink / whiteboard / blackboard`）时标记 `ANCHOR_INTRINSIC`；
       - 含 `left / right / behind / in front of` 且存在锚点时标记 `ANCHOR_FACING`；
       - 其余为 `PROXIMITY_ONLY`。
     - `dir_predicates`: 子集 `{"left", "right", "front", "behind"}`（区分“目标在锚点左侧”与“锚点在目标左侧”的反转表述！例如 `"with a table on its right"` 等价于目标在桌子的左侧！）。
     - `dist_mode`: `"closest" | "farthest" | "between" | "near" | "neutral"`。
     - `ordinal`: `{"rank": 1|2|3|4|"middle"|None, "axis": "dist_to_anchor" | "left_to_right" | "right_to_left" | "front_to_back" | None}`。
     - `arch_cues`: `{"corner": bool, "center": bool, "wall": bool, "door": bool}`。
2. `build_reference_frame(pts_scene: np.ndarray, anchors_meta: list[dict], anchors_pts: list[np.ndarray], cues: dict, T_best: np.ndarray | None = None, axis: np.ndarray | None = None) -> dict`
   - 返回单位正交水平基 `{"mode": str, "origin_xy": [x, y], "fwd_2d": [fx, fy], "right_2d": [rx, ry], "primary_anchor_idx": int | None, "primary_anchor_label": str, "legend": str}`，严格满足右手系水平正交 `right_2d = [fwd_2d[1], -fwd_2d[0]]`（Z 轴朝上时面对 `fwd_2d` 的右手方向）、`||fwd_2d|| == 1`、`dot(fwd_2d, right_2d) == 0`。
   - **三套基解析构造**：
     - `ANCHOR_FACING`：取房间可通行中心 `c_free = median(pts_scene[:, :2])`（或离墙面内部中位区），以 `c_A1 - c_free` 归一化为 `fwd_2d`；当 `||c_A1 - c_free|| < 0.25 m`（锚点恰在房间正中）时回退至从 `T_best` 相机位置指向 `c_A1`（若无则 `[0, 1]`）。
     - `ANCHOR_INTRINSIC`：以锚点中心 `c_A1` 相对房间 XY 盒最近墙面（`x_lo, x_hi, y_lo, y_hi`）的内法线作为锚点功能朝向 `anchor_front`；若 `cues` 要求面向锚点看左右则用 `-anchor_front`，若描述 `"in front of the TV/couch"` 则定义正前方沿 `+anchor_front`。若锚点距四壁均 `> 0.65 m`（孤立居中）则平稳退化为 `ANCHOR_FACING`。
     - `ROOM_ENTRY`：若锚点池存在 `door / doorway`，以该门框质心指向房间中心 `c_free - c_door` 作为进门正前轴 `fwd_2d`；否则取曼哈顿主轴或 `T_best` 对齐后的房间主前轴。
3. `score_candidates_factor_graph(clusters_meta: list[dict], clusters_pts: list[np.ndarray], anchors_meta: list[dict], anchors_pts: list[np.ndarray], pts_scene: np.ndarray, cues: dict, ref_frame: dict, top_m: int = 5) -> dict`
   - 对全部原始候选 `k = 0..N-1` 计算连续三维因子分：
     - 检测置信度（对数饱和防止巨型物体垄断）：`0.42 * log1p(min(n_frames, 5)) + 0.65 * mean_score`；
     - 锚点表面最近邻距离势（通过 `cKDTree` 计算候选采样点云到每个锚点点云的精确最小表面距离 `d_surf`）：近邻模式 `+1.45 * mean(exp(-d / 1.25))`，远离模式 `+0.95 * (1 - exp(-d_0 / 2.0))`；
     - 共线介于势 `between`（当至少 2 个锚点存在时）：计算候选中心到两锚点连线段的垂距与投影比例 `t ∈ [0.15, 0.85]`，平滑加分；
     - 参考系对齐方向半空间势：仅当 `left ^ right` 或 `front ^ behind` 明确存在且有主锚点时，按 `ref_frame` 计算相对位移 `(c_k - c_A1)` 在 `right_2d` 与 `fwd_2d` 上的投影，施加温和 `0.35 * tanh(proj / 0.60)`（避免单锚点选错时硬杀真值）；
     - 精确三维序数排名势：当 `ordinal["rank"]` 非空且同类候选数 `>= 2` 时，按对应排序轴（到锚点距离 / 沿 `right_2d` 从左到右 / 从右到左）赋予精确名次 `1..N`，施加 `0.50 * exp(-|rank - target_rank| / 0.9)`；
     - 建筑先验势（`corner` / `center`）：按房间 2%–98% 四角与中心距离平滑加分。
   - **容错保护**：若 `clusters_meta` 为空直接返回空结构；单候选直接返回 `[1]`；多锚点同名时（如 `pool_q000.json` 有 4 个 `table` 锚点），明确区分“到最近一个同类锚点的距离（min over instances of same anchor class）”与“跨不同锚点类别的联合距离（mean over distinct anchor classes）”，防止房间里有 4 张桌子时把离 1 号桌 0.1m 但离 4 号桌 4m 的椅子平均拉低！
   - 输出：完整排序列表、`finalist_ids`（1-based 原始簇 ID，长度 `min(N, top_m)`）、`margin_top1_top2`、`per_candidate_metrics`（含各锚点精确距离、名次、相对参考系坐标、三维尺寸与离地高）。
4. `format_canonical_metric_table(fg_result: dict, cues: dict, ref_frame: dict) -> str`
   - 仅针对 Top-$M$ 决胜候选生成极简、无歧义的参考系对齐三维数值表，供 VLM 直接核验，彻底替代旧版基于任意相机 `T_best` 的左右表。

### 2.3 `TAB-Agent/agent/tools/sparf_canonical_view.py`
纯 CPU 渲染与提示组装模块（依赖 `numpy`, `matplotlib` Agg 后端, `PIL`），核心接口：

1. `PALETTE_5`：5 种色盲安全高对比色（`#D62728` 红、`#1F77B4` 蓝、`#2CA02C` 绿、`#E69F00` 琥珀金、`#9467BD` 紫），严格 1-to-1 映射至决胜候选展示槽位 `#1..#M`（$M \le 5$），彻底消灭 modulo-8 撞色。
2. `render_canonical_bev(pts_scene, cols_scene, finalists, anchors, ref_frame, out_path) -> str`
   - 将彩色 `pts_scene` 投影至 `(right_2d, fwd_2d)` 规范水平坐标（`fwd_2d` 严格朝正上方 12 点钟方向）；
   - 顶部显式印制高对比参考系图例条（如 `UP = FACING TABLE FROM ROOM INTERIOR | LEFT / RIGHT MATCH HUMAN VIEW`）；
   - 仅绘制 Top-$M$ 决胜候选的 2D 框与高对比圆形编号徽章（展示序号 `1..M`，并在图例中注明物理尺寸），主锚点以虚线青灰框标出，保证画面极度清爽。
3. `render_finalist_strip(pts_scene, cols_scene, finalists, anchors, ref_frame, out_path, raw_frames=None, gal_img_path=None) -> str`
   - **离线冻结池模式（M1 主路径）**：为每个决胜候选 $k \in \{1..M\}$ 独立构造一个位于房间可通行开阔区、水平距离 $1.6\text{–}2.4\text{ m}$、高度抬升 $+0.75\text{ m}$ 俯视约 $22^\circ$ 且**视线正对候选中心**的虚拟针孔相机，将彩色 `pts_scene`（深度 Z-buffer 排序，半径自适应点绘制）+ 候选彩色 3D 线框 + 邻近锚点虚线框渲染为高清斜视卡片，横向拼为 1 张 `M` 联排图！确保 **100% 决胜候选正中清晰可见**、零相机背后盲区！
   - **在线实拍模式（预留 M2 接口）**：当传入 `raw_frames` 时，为每个决胜候选独立选出 `VisiblePixels(k,t)^0.6 * (1 + 0.5*Vis(A1,t))` 最高的实拍 RGB 帧裁剪拼接。
4. `build_canonical_prompt(...)` 与 `parse_canonical_response(text: str, valid_slots: list[int]) -> dict`
   - 提示词要求 VLM 结合三张精简图（图 1 规范参考系 BEV、图 2 决胜候选专属 3D 彩色视角联排、图 3 原色特写拼图 `gal_img` 如存在）与三维精确度量简表，直接输出紧凑 JSON：
     `{"pick": <1..M>, "attr_verdict": "match|uncertain|mismatch", "rel_verdict": "match|uncertain|mismatch", "reason": "<=25 words"}`。
   - 解析器支持严格 JSON 提取 + 正则兜底 + 映射回原始 1-based 簇 ID，永不越界。

### 2.4 `tab_cloud/eval_sparf_m1_pool.py`
- 复用 `ablate_matched_pool.py` 的 GT 物理隔离设计（仅加载 `idx, scene_id, description` 到推理循环，绝不传入 `gt_bbox`）、`run_id` SHA-256 manifest 校验与安全断点续跑。
- 支持两种执行模式：
  - `--dry_run_offline`：纯 CPU 0 API 调用，对全部计划样本跑 Pillar III-A 因子图 + 可选抽样渲染前 `--render_samples 12` 题的规范 BEV 与专属联排图供肉眼视觉检查，并输出延迟与因子图统计摘要。
  - `--run_vlm`：对每个有 `>= 1` 候选的样本调用 `Client(args.model)` 执行 **1 次**规范终选（含 `N=1` 必检，彻底修复 `v6.3` 单候选盲通，且比 `v6.3` 省去全部 `Pass 1` 与 `DualView Pass 1` 调用），默认支持 `--thinking 0 --max_tokens 512 --img_max_side 1024 --temperature 0`（亦支持 `--thinking 1` 对照），将结果写入标准 JSONL（含 `idx`, `scene_id`, `pred_bbox`, `pick_orig_id`, `pick_slot`, `finalist_ids`, `frame_mode`, `attr_verdict`, `rel_verdict`, `margin_top1_top2`, `fg_elapsed_ms`, `elapsed_s`, `run_id`）。
- 评测完成后由外部 `offline_eval_audit.py` 独立对齐 `anno_250_with_gt.json` 重算全部指标并对照 `TAB-Official` 与 `TAB-Base`。

### 2.5 `tab_cloud/tests/test_sparf_m1.py`
离线可独立运行的 `unittest` / `pytest` 套件，覆盖：
1. `build_locked_val_split` 零目标重叠（Dev + Holdout）、确定性复现与 SHA-256 manifest 校验；
2. 三大参考系正交性、右手性（面向 `fwd_2d` 右侧为 `+right_2d`）、退化居中锚点回退；
3. 空间关系解析（含反转表述 `"with a table on its right"`、序数 `"second closest"`、`"between"`）；
4. 同类多锚点聚合（房间 4 张桌子时按最近同类实例计距离而非跨全房间均值）；
5. 因子图对合成 3D 场景的排序正确性（最近/最远/第 2 近/左右/介于）；
6. 规范 BEV 与专属 3D 联排渲染无崩溃、图像非空、5 色无碰撞、GT 隔离校验；
7. 响应解析器鲁棒性（合法 JSON、带代码块包裹 JSON、缺字段回退、非法越界拒绝）；
8. 若本地存在 `frozen_pool_dev250`，验证零 VLM 因子图 Top-5 `@0.50` 召回 `>= 88%`（且单题 CPU 耗时 `< 20 ms`）。

---

## 3. 请 Codex 重点评审的问题

1. **多实例同类锚点与参考系选择**：当房间里有多个同类锚点（例如 `pool_q000.json` 有 4 个 `table`）时，如何确定 `ANCHOR_FACING` 的主锚点 `c_A1`，避免把参考系绑定到错误的那张桌子？
2. **离线冻结池上 `gal_img` 编号对齐风险**：`frozen_pool_dev250/imgs/qXXX_gal.jpg` 上印的是原始 `1..N` 簇编号，而规范 BEV / 专属 3D 联排如果重编号为 `1..M`（$M \le 5$），是否会引起 VLM 在两张图之间发生 ID 混淆？应该**全程保留原始簇 ID**（仅挑 5 种独立高对比色赋给这 $M$ 个决胜候选），还是从 `gal_img` 裁剪重绘？
3. **空间因子图权重与 `Split-V` 隔离细节**：`ScanRefer_filtered_val.json` 中 26 个非 Dev 场景剔除 `Holdout-250` 目标物体后还剩多少条可用查询？现有正则解析器是否存在明显漏判或误反转（如 `"to the left of"` vs `"on the left side of"`）？
4. **代码与现有仓库接口兼容性**：`Client` 的环境变量（`TAB_THINKING`, `TAB_API_MAX_TOKENS`, `TAB_IMG_MAX_SIDE`, `TAB_GEN_TEMPERATURE`, `TAB_USAGE_LOG`）与 `offline_eval_audit.py` 的字段要求是否有任何隐蔽坑点？
