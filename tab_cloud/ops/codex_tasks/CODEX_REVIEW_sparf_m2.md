# CODEX_REVIEW_sparf_m2（只读对抗评审回执）

> **说明**：由独立只读 `research` 子智能体（`24191231-23d5-4015-9ce7-105c61d92649`）对照 `sub_tools.py`、`view_consensus.py`、`client.py`、`e2e_harness_eval.py`、`test_r1_gpu_scripts.py`、`transformers 5.4.0` `Sam3Model` 源码及实测 CPU 基准完成评审，共发现并吸收 **8 项阻断级修正**：

1. **B1 `is_wall` 不对称漏防**：保留颜色不连续边界切分（使门/画/白板与墙面成独立超点）；严禁禁止 `is_wall` 超点作为种子（否则抹杀 Dev-250 中 42/250 = 16.8% 墙面目标及全部 `ROOM_ENTRY` 门锚点）；改用不对称扩展屏障（非墙种子不渗入墙面，非地种子不渗入地面）。
2. **B2 相机视角法向定向 + 三态超点边**：用融合阶段每体素平均相机视线方向定向法向量（避免房间中心定向在远侧物体翻转凸角）；`sp_adj` 显式标注 `smooth` / `convex_corner`（90° 桌椅腿凸角允许在 `complete_bbox` BFS 中穿透）/ `concave_crease`（低亲和度扩展阻断，高跨帧共现允许）。
3. **B3 同提示非嵌套互斥**：同帧互斥仅施加于同 `prompt_id` 且 2D 非嵌套（`|m_a ∩ m_b| / min(|m_a|, |m_b|) < 0.30`）的掩码对，防止 `"bookshelf"` 与 `"shelf"` 互相撕裂。
4. **B4 中点自由空间与双峰谷切分护栏**：中点自由空间互斥仅限近距（`<=0.25m`）、低共现（`<0.50`）且穿透帧中点落于所有正掩码外部；1D 双峰切分仅当谷底两侧无连续 `sp_adj` 几何桥接时触发（保护带腿空隙的书桌/床/沙发）。
5. **B5 匹配实例 2D 软掩码 IoU 紧致度**：在优先观测扩展区 `complete \ atomic` 的至多 3 帧上，以匹配实例软掩码 2D IoU 减去互斥干扰/墙地渗漏惩罚裁决包络（绝不惩罚椅腿间空隙）。
6. **B6 `V*` 独立融合场景点云**：`sparf3d` 模式直接由次模选出的 `V*` 帧融合点云、颜色与平均观测视线向量再建 `sp_graph`，避免新覆盖区域无超点。
7. **B7 接口与契约对齐**：映射 `_StageProfiler` 既有 6 键；统一调用 `client.response(...)`（同步修复 `eval_sparf_m1_pool.py` 潜在的 `client.inference` 调用笔误）；新增非破坏性 `render_online_rgb_finalist_strip`；`sparf_pipeline.py` 通过依赖注入与 `tab_cloud` 解耦。
8. **B8 物理 GT 隔离与 52 键向后兼容**：`run_single_query_sparf3d` 严禁接收 `gt_bbox`，由外层 `e2e_harness_eval.py` 事后计算 `pred_iou`（杜绝 `offline_eval_audit.py` 假 `flip50`）；`--arch legacy` 保持严格 52 键 `cfg_sig` 零改动。
9. **Q1–Q3 实现级加固**：`Sam3Model.get_vision_features` 强制 `_cast_inputs` fp16 转换、单图循环传 `attention_mask` + `target_sizes`、帧末 `del vision_embeds` 且不吞 OOM；`scipy.sparse.csgraph.connected_components` 替代纯 Python 并查集提速 9×；薄椅腿 2–3 体素邻域归并保护；双内参投影（深度 vs 彩色 + `colorToDepthExtrinsics` + `mask.shape` 缩放 + `d_obs <= 0.05` 守卫）；非独立中心词黑名单（禁止 `"trash can" -> "can"`）。
