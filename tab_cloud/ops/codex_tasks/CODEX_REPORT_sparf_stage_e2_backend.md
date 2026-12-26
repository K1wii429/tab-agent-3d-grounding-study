# CODEX_REPORT_sparf_stage_e2_backend

- 任务编号：`sparf_stage_e2_backend`
- 执行方式：按用户指令，由 Antigravity 替代 Codex 完整执行独立对抗审查（`CODEX_REVIEW_sparf_stage_e2_backend.md`）、6 项审计缺陷修复（A1–A6）与回归验证。
- 验收状态：**PASS（70/70 全量本地单元测试通过，16/16 Stage D 试点文件 MD5 零漂移，6/6 新产出文件纯 LF）**

## 1. 对抗审查发现与闭环清单（A1–A6）

| 编号 | 级别 | 发现的问题 | 修复落地 | 对应单测 |
|---|---|---|---|---|
| A1 | 阻断 | Top-7 场景调用旧版 `build_canonical_prompt` 导致槽位 5/6 回绕撞色（`BLUE`/`ORANGE` vs `TEAL`/`GOLD`） | 新增 `build_v3_pass1_prompt`，严格对齐 `PALETTE_8_NAMES`、灰底背景邻居与 E2-B 相机坐标列 | `test_13` |
| A2 | 阻断 | Pass-2 复用 Pass-1 广角图时，BEV/条带/表格重新从槽位 0 着色导致跨图颜色冲突 | 引入全流程不可变 `slot_map` 透传至全部渲染器、表格与提示词，保证跨轮同 ID 恒色 | `test_13` |
| A3 | 高优 | E2-D 双尺度裁决泄漏外层 `TAB_THINKING=1` 思考预算 | `try/finally` 临时强制 `TAB_THINKING=0`、`TAB_API_MAX_TOKENS=256` 并清除 `TAB_THINKING_BUDGET`，结束精确复原 | `test_14` |
| A4 | 高优 | `eval_sparf_stage_e.py` 缺少逐条落盘、安全断点续跑与 VLM 环境签名 | 接入 `--thinking`/`--thinking_budget`/`--max_tokens`/`--img_max_side`/`--usage_log` 进 `run_id`；支持逐条 `flush`、`--resume` 强校 `run_id`、裁剪残行、拒收重复/越界 `idx` 与单题异常隔离 | `test_15` |
| A5 | 中优 | Pass-2 门控未覆盖 `confidence == 'low'` | 在 `should_trigger_pass2_gated` 纳入 `low_p1_confidence` 触发原因 | `test_16` |
| A6 | 中优 | `parse_extent_response` 未剥离 `<think>` 且未拦截 `bool`/非字符串 | 解析前剥离 `<think>...</think>`，拒绝非字符串 `extent` 并安全回退 `'atomic'` | `test_14` |

## 2. 零 GPU 实数据预核验（Dev-250 `frozen_pool_dev250`，0 GPU / 0 API）

- **E2-A（密集群 Top-7 + 空间分散度 MMR）**：全集 `@0.50` 召回 `121/132 (91.67%) -> 125/132 (94.70%)`（`+4/-0` 零回退，均入围数 `4.79`）；高密度房间（`N >= 10`）从 `20/29 (68.97%)` 升至 `24/29 (82.76%, +13.79pp)`。
- **E2-B（规范系 vs 实景相机双系诊断）**：101 道 `ANCHOR_FACING` 查询中 `43/101 (42.6%)` 触发双系告警，其中 `14/101 (13.9%)` 达到 `>= 135°` 反向半球；全集 250 题 `margin < 0.15` 占 `106/250 (42.4%)`。

## 3. 全量回归验收记录

- 测试命令：
  ```powershell
  C:\Users\K1wii\Work\tabenv\Scripts\python.exe -m unittest `
    tab_cloud/tests/test_sparf_stage_e2.py `
    tab_cloud/tests/test_sparf_b1b5_pool_v2.py `
    tab_cloud/tests/test_sparf_m3.py `
    tab_cloud/tests/test_sparf_m2.py `
    tab_cloud/tests/test_sparf_m1.py `
    tab_cloud/test_r1_gpu_scripts.py
  ```
- 实测结果：`Ran 70 tests in 24.514s — OK`（70/70 PASS，0 failures，0 errors）。
- Stage D 隔离核验：`RUN_TICKET_sparf_pool_v2_pilot16.md` 所列 16 个文件 MD5 漂移数为 `0`。

## 4. 离线池落地后的 Stage E-2 正交消融命令清单（纯 CPU，0 GPU）

待 Stage D 16 题试点通过且 Stage E-1 拉回 `tab_cloud/e2e_results/sparf_pool_v2_dev250/` 后，按以下顺序在本地 CPU 逐项消融（全部默认 `--resume` 断点安全）：
1. 纯几何检查（0 API）：`python tab_cloud/eval_sparf_stage_e.py --pool_dir tab_cloud/e2e_results/sparf_pool_v2_dev250 --anno tab_cloud/anno_250_with_gt.json --all_e2 --dry_run_geometry`
2. 单项与组合消融：先跑 `--e2a --e2b`，再加 `--e2c`，最后跑 `--all_e2`（均开启 `--thinking 1 --thinking_budget 1024 --resume` 并绑定独立 `--usage_log`）。
