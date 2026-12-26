# CODEX_REPORT_sparf_b1b5_pool_v2

- 任务编号：`sparf_b1b5_pool_v2`（对应任务单 `tab_cloud/ops/codex_tasks/CODEX_TASK_sparf_b1b5_pool_v2.md`）
- 验收状态：**PASS（54/54 本地单元测试通过，16/16 目标文件纯 LF `cr=0`，legacy 52-key 签名 100% 向后兼容）**
- 协作交接说明：
  - Codex 在 `workspace-write` 模式下干净完成了前 6 个文件的改动，随后在 64,724 tokens 处触发 OpenAI ChatGPT 额度上限退出（`rc=1`）。
  - Antigravity 逐一审核了 Codex 的 6 处改动，并无缝补全了剩余 9 个核心文件、版本化缓存 `cached_parse_dev250_v2.jsonl` 与 Stage D 云端试点工单 `RUN_TICKET_sparf_pool_v2_pilot16.md`。

## 1. 交付文件与分工清单

### Codex 完成（6 个文件，经 Antigravity 复核通过）
1. `TAB-Agent/agent/client.py`：跨重试持久化 `disabled_params`，记录 `finish_reason`、`truncated`、`effective_thinking`、`effective_thinking_budget`、`stripped_params`。
2. `tab_cloud/build_locked_val_split.py`：`attach_gt_bboxes_object_disjoint` 保留原始 `type`，将 mesh 计数写入独立字段 `mesh_type`。
3. `TAB-Agent/agent/tools/sparf_frustum.py`：在 `all_frames` 早返回前统一过滤非有限位姿（NaN/Inf）。
4. `TAB-Agent/agent/tools/sparf_superpoints.py`：参数化 `ext_min_gain: float = 0.035`。
5. `TAB-Agent/agent/tools/sparf_factor_graph.py`：修正 `front_to_back` / `back_to_front` 序数符号，新增 `global_lr_rank`、`nms_iou` 参数及 `nms_suppressed_ids`。
6. `TAB-Agent/agent/tools/sparf_canonical_view.py`：解析器拒绝 `bool`、有效 JSON 内含非法 `pick` 时禁用正则兜底；双选验证条带新增 `rendered_ids` 与 `require_all=True` 空白面板拒收。

### Antigravity 补全（10 个文件 + 版本化解析缓存 + 云端试点工单）
7. `TAB-Agent/agent/tools/sparf_pool_v2.py`（新增）：场景级去重 RGB-D 资产库（原始 RGB 字节 + 无损 `uint16` 毫米深度 PNG + 精确 `T_d2w`）与无截断单题 `.json`/`.npz` 读写及 SHA-256 强校验。
8. `TAB-Agent/agent/tools/sparf_pipeline.py`：修复 B3 空 `explicit_anchors=[]` 被回退吞掉的缺陷并透传 `alt_target_class`；实现 B4 阈值感知顺序无关 SAM 3 缓存（兼容旧单测预置列表缓存）、独立缓存命中/回退计数及 `synonym_fallback` 写回 `frame_obs`；实现 B5 共享推理函数 `render_sparf_pass1_bundle` / `run_sparf_pass2_verification` / `adjudicate_sparf_from_state`、分离 `p1_record`/`p2_record` 及 `sparf_pool_v2` 写出。
9. `tab_cloud/e2e_harness_eval.py`：实现 B1 版本化 SPARF `cfg_sig` 与含 `scene_id` 的 `planned_sig`（`--arch legacy` 52-key 签名 100% 字节不变）；实现 B3 `_sanitize_parsed_override` 白名单、`--cached_parse` 严校验与 `--require_zero_api` 硬门禁；实现 B5 外层 GT 后验指标（`p1_pick_iou`、`p2_pick_iou`、`p2_flip_class`、`top5_oracle_iou`、`top7_oracle_iou`、`winner_atomic_iou`、`winner_complete_iou`）及断点重复/越界 `idx` 拒收。
10. `tab_cloud/eval_sparf_pool_v2.py`（新增）：纯 CPU 离线评估与复现脚本（`geometry_audit`、`replay_render_check`、`vlm_eval`），直接调用共享 `adjudicate_sparf_from_state`。
11. `tab_cloud/run_sparf3d_full250_dev.sh` 与 `tab_cloud/run_sparf3d_locked_val_300.sh`：修正过时 `arch=sparf3d_m3` 日志标签，新增 `trap cleanup_shutdown EXIT` 异常安全关机。
12. `tab_cloud/run_sparf_pool_v2_pilot16.sh` 与 `tab_cloud/run_sparf_pool_v2_dev250.sh`（新增）：纯 LF、严格 `--dump_pool_only --require_zero_api` 导出脚本，指向 `cached_parse_dev250_v2.jsonl`。
13. `tab_cloud/holdout_data/cached_parse_dev250_v2.jsonl`（新增）：从 `results_sparf3d_v2_full250_dev.jsonl` 与 `anno_250_with_gt.json` 构建的 250 条纯净解析缓存（含 `scene_id`、`description_sha256`、`alt_target_class`、完整保留 58 条空 `explicit_anchors=[]`，零 GT 字段）。
14. `tab_cloud/tests/test_sparf_b1b5_pool_v2.py`（新增）：覆盖 B1–B5 与 `sparf_pool_v2` 在线/离线一致性的 14 项回归测试。
15. `tab_cloud/ops/RUN_TICKET_sparf_pool_v2_pilot16.md`（新增）：Stage D 16 题真机试点标准工单（含 16 文件 MD5 表与停费要求）。

## 2. 独立验收结果

- **测试命令**：
  ```powershell
  C:\Users\K1wii\Work\tabenv\Scripts\python.exe -m unittest `
    tab_cloud/tests/test_sparf_b1b5_pool_v2.py `
    tab_cloud/tests/test_sparf_m3.py `
    tab_cloud/tests/test_sparf_m2.py `
    tab_cloud/tests/test_sparf_m1.py `
    tab_cloud/test_r1_gpu_scripts.py
  ```
- **实测结果**：`Ran 54 tests in 9.756s` — **OK（54/54 PASS，0 failures，0 errors）**
- **换行符与校验**：16/16 上传文件均为纯 LF（`cr=0`），`cached_parse_dev250_v2.jsonl` 通过 250/250 `description_sha256` 与 `_sanitize_parsed_override` 校验（58 条空 `explicit_anchors=[]`）。
- **工作区卫生**：`AGENTS.md` 与 `tab_cloud/e2e_results/audit_full250_cpu_replay.txt` 已恢复，`Split-T1` 与 `Split-T2` 保持 100% 封存，未执行任何 `git commit` 或 `git push`。
