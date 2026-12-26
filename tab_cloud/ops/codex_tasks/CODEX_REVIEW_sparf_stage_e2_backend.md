# CODEX_REVIEW_sparf_stage_e2_backend

- 评审性质：按用户明确指示，由 Antigravity 替代处于额度冷却期的 Codex 执行独立对抗式只读代码与方案审查（对象：`PLAN_sparf_stage_e2_backend.md`、`TAB-Agent/agent/tools/sparf_backend_v3.py`、`tab_cloud/eval_sparf_stage_e.py`、`tab_cloud/tests/test_sparf_stage_e2.py`）。
- 审查裁决：**APPROVE WITH REVISIONS（发现 6 项必须先修复的工程与视觉一致性隐患 A1–A6，修复后可进入 Stage E-2 离线消融）**。

## 1. 阻断与高优缺陷清单（A1–A6）

1. **A1（阻断 — Top-7 场景下 Pass-1 提示词颜色回绕碰撞）**：
   - 位置：`sparf_backend_v3.py` 调用了旧版 `build_canonical_prompt`，该函数使用 `PALETTE_5_NAMES[slot % 5]`。
   - 后果：当 E2-A 在高密度房间选出 7 个入围候选时，槽位 5（TEAL）与槽位 6（GOLD）在提示词中被错误写成了 `BLUE` 与 `ORANGE`，直接与 BEV/Wide RGB/Strip/度量表上的 `PALETTE_8` 矛盾。
   - 修复：在 `sparf_backend_v3.py` 内实现专属 `build_v3_pass1_prompt`，严格使用 `PALETTE_8_NAMES`、说明灰底背景邻居并在启用 E2-B 时说明实景相机坐标列 `Cam(dx,dy,#LR)`。
2. **A2（阻断 — Pass-2 跨图颜色失配）**：
   - 位置：`adjudicate_sparf_v3_from_state` 中 Pass-2 复用 Pass-1 的 `wide_ok`（按 Pass-1 槽位着色），但 `p2_bev`、`p2_strip` 与 `p2_table` 按 Pass-2 子列表重新从槽位 0 着色。
   - 后果：例如 `#11` 在广角图中是 `MAGENTA`、在 Pass-2 BEV 和特写条带中突然变成 `BLUE`，极易诱发 VLM 误判与破坏性翻转。
   - 修复：引入跨全流程不可变的 `slot_map: Dict[int, int]`（记录每个 `orig_id` 在 Pass-1 中的唯一色板槽位），透传给 `render_canonical_bev_v3`、`render_rgb_strip_v3`、`render_wide_rgb_from_selection`、`format_v3_metric_table` 与 `build_context_preserving_pass2_prompt`，保证同一个候选 ID 在 Pass-1 与 Pass-2 的所有图像和表格中颜色 100% 恒定。
3. **A3（高优 — E2-D 双尺度裁决泄漏 `TAB_THINKING=1` 思考预算）**：
   - 位置：`adjudicate_sparf_v3_from_state` 中 E2-D 直接调用 `client.response`，未隔离外层 `TAB_THINKING` / `TAB_API_MAX_TOKENS` / `TAB_THINKING_BUDGET`。
   - 修复：用 `try/finally` 上下文临时强制 `TAB_THINKING=0`、`TAB_API_MAX_TOKENS=256`，结束后精确恢复原环境变量。
4. **A4（高优 — `eval_sparf_stage_e.py` 缺少逐条落盘、安全断点续跑与 VLM 环境签名）**：
   - 位置：`eval_sparf_stage_e.py` 仅在循环结束一次性写盘，且 `run_id` 未纳入 `thinking`/`thinking_budget`/`max_tokens`/`img_max_side`/`temperature`。
   - 修复：新增 CLI 推理参数配置并计入 `run_id`（满足 B1 规范）；改为逐条 `flush` 追加写盘；支持 `--resume`（强校 `run_id` 一致性、裁剪中断残行、拒收重复/越界 `idx`）与单题异常隔离。
5. **A5（中优 — Pass-2 门控需覆盖 `confidence == 'low'`）**：
   - 修复：当 Pass-1 显式输出 `confidence == 'low'` 时即使 `attr/rel` 为 `match` 也触发 Pass-2 复核。
6. **A6（中优 — `parse_extent_response` 需剥离 `<think>` 标签并拒绝非字符串值）**：
   - 修复：解析前剥离 `<think>...</think>`，并拒绝 `bool`/非字符串 `extent` 值，安全回退 `'atomic'`。

## 2. 实数据零 GPU 预审计核验（Dev-250 `frozen_pool_dev250`，0 GPU / 0 API）

- **E2-A 实测**：全局 `@0.50` 召回 `121/132 (91.67%) -> 125/132 (94.70%)`（`+4/-0` 零回退，均入围数 `4.79`），密集群（`N >= 10`）从 `20/29 (68.97%)` 升至 `24/29 (82.76%, +13.79pp)`。
- **E2-B 实测**：在全部 101 道 `ANCHOR_FACING` 查询中，`43/101 (42.6%)` 触发双系角度/中心告警，其中 `14/101 (13.9%)` 达到 `>= 135°` 反向半球；全集 250 题 `margin < 0.15` 占 `106/250 (42.4%)`，验证了 E2-C 选择性门控阈值合理。
- **隔离合规性**：Stage D 工单 16 文件 MD5 漂移数为 `0`，`Split-V`/`Split-T1`/`Split-T2` 保持零触碰。
