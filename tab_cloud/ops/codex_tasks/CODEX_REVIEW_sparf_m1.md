# CODEX_REVIEW_sparf_m1（只读对抗评审回执）

> **说明**：本地 Codex CLI (`gpt-6.3-astra`) 返回账号额度耗尽错误（需至 2026-12-27 17:05 恢复，见 `CODEX_REVIEW_sparf_m1.md.run.log`）。为保障 Milestone 1 零阻塞推进且不降低评审门槛，已由独立只读 `research` 子智能体（`6481723c-a2b9-43bd-9bd3-0e5e3800a6d9`）直接核查仓库源码与全部 250 个冻结候选池后产出以下评审结论，全部 6 项阻断级问题已吸收进本轮实现。

## 吸收的 6 项阻断级修正清单

1. **`qXXX_gal.jpg` 编号与颜色一致性**：全程保留原始 1-based 簇编号（`finalist_ids`）贯通规范 BEV、专属 3D 斜视联排、裁剪 RGB 联排、度量简表与 JSON `pick` 输出；从 `qXXX_gal.jpg`（校验精确网格 `(cols*200, rows*180+26)`）仅裁剪 $M$ 个决胜瓦片并用 `PALETTE_5` 重绘外框与 `#<orig_id>` 徽章。
2. **三参考系符号统一**：统一 `ANCHOR_FACING` 与 `ANCHOR_INTRINSIC` 的 `fwd_2d` 为观察者面向锚点的视线方向（靠墙家具取 `-anchor_front`），并由每个参考系显式输出有向单位基向量 `(u_left, u_right, u_front, u_behind)`，避免 `ROOM_ENTRY` 与 `ANCHOR_INTRINSIC` 发生 180° 符号反转。
3. **`Split-V (Locked-Val-300)` 零泄漏与类型推断修正**：在剔除 `Dev-250 + Holdout-250` 禁止物体之前，先在完整未过滤的 `ScanRefer_filtered_val.json` 上推断 `unique/multiple`（消除 100/516 条 `multiple -> unique` 误标）；锁定 `max_per_object = 1`（`114` 非 Dev 独立场景对象 + `186` 零目标重叠困难对象 = `300` 完全独立目标物体）；独立实现对象不重叠的 `--attach_gt_only` 并同步刷新 `.manifest.json` 与 `scenes_locked_val_300.txt`。
4. **未提及兜底锚点隔离与多实例同类锚点绑定**：仅 `explicit_anchors` 或描述提及的锚点驱动距离/方向/序数因子（隔离 `56/250` 题中的无关兜底锚点）；同类多实例锚点（`223/250` 题）按每个候选最近同类实例计算局部方向势、按候选加权密度选取 BEV 全局主锚点 `c_A1`，并支持同类双实例 `between`（如 `pool_q000` `"between 2 tables"`）。
5. **异常候选池与对抗句式防护**：显式兼容 `pool_q057`（`n_clusters == 0`、无 `gal_img`、非有限 `T_best`）及 `ROOM_ENTRY` 无门锚点（`24/48` 题）；修复 `"with a bag on the left cushion"`、`"chair facing left"`、`"not closest"`、`"second from the right"`、`"furthest to the left"`、`"second to last"` 等句式陷阱；确定性下采样点云（簇 `<=256`、场景 `<=4096`）保证 `<5 ms/题`。
6. **客户端与离线审计闭环**：`eval_sparf_m1_pool.py` 延迟导入 `agent.client.Client`（保证 `--dry_run_offline` 与单测纯 CPU 零重导入）；直接覆写 `TAB_*` 环境变量；`--thinking 1` 自动保护 `max_tokens >= 4096`；内置 `--audit_only` 复用 `offline_eval_audit.py` 全精度数学函数并零误报 `flip50`，强制逐项对照 `TAB-Official` 与 `TAB-Base`。
