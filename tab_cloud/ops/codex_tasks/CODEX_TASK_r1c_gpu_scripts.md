# CODEX_TASK_r1c_gpu_scripts — 可选计时钩子、R1/R2/R7 补测脚本与回归单测

## 1. 任务目标
实现 Track B 全部云端低成本补测脚本、向后兼容的前端消融开关、可选阶段耗时钩子，以及严格的 mock 回归单元测试（覆盖 Codex 评审 `T10`–`T22`）。默认参数下冻结版 `E2E-Frozen (v6.3)` 行为与输出必须 **100% 保持不变**。

## 2. 严格文件白名单与禁令

**仅允许创建或修改以下 7 个文件**（全部纯 LF 换行、UTF-8）：
1. `TAB-Agent/agent/tools/view_consensus.py`（仅在 `compute_view_consensus_matrix` 与 `cluster_masks_view_consensus` 增加 3 个默认向后兼容参数）
2. `tab_cloud/e2e_harness_eval.py`（仅增加默认关闭的可选 `--profile_stages` 参数与独占阶段计时/显存记录）
3. `tab_cloud/run_r1_confound_check.sh`（新建，独立于 `run_e2e_v63.sh`！）
4. `tab_cloud/run_r2_qwen3vl32b.sh`（新建，本地 vLLM 显存准入与接入冒烟！）
5. `tab_cloud/run_r7_frontend_ablation.py`（新建）
6. `tab_cloud/run_r7_frontend_ablation.sh`（新建）
7. `tab_cloud/test_r1_gpu_scripts.py`（新建，`unittest`）

**严格禁止**：
- 修改 `TAB-Agent/agent/client.py`、`tab_cloud/gt_b4_harness.py`、`tab_cloud/run_e2e_v63.sh`、`tab_cloud/run_full250.sh`、`tab_cloud/test_view_consensus.py`、`paper/*` 或任何冻结的历史 `.jsonl`/`.manifest.json`/`.log`。
- 调用 `C:\Users\K1wii\Work\tabenv\Scripts\python.exe` 或申请沙盒提权（Stage 5 由 Antigravity 运行全部测试）。
- 执行 `git commit` / `git push` 或连接 AutoDL / 读取 SSH 凭据。

## 3. 各文件精确规格

### 3.1 `TAB-Agent/agent/tools/view_consensus.py`
仅新增 3 个向后兼容关键字参数（默认值严格等于现网冻结行为）：
- `compute_view_consensus_matrix(..., use_mutex=True, use_depth_buffer=True, consensus_mode='label_map')`
  - `use_mutex=True`：保留 L214 同帧互斥门控；`False` 时允许同帧节点参与计算。
  - `use_depth_buffer=True`：保留 L172 `depth_m = fm.get('depth_m', None)`；`False` 时传入 `depth_m=None` 跳过深度遮挡检查。
  - `consensus_mode='label_map'`：保留现有 `obs_label` 共识逻辑完全不变；`'containment'`：实现 MaskClustering 风格的 **对称跨视角相互包含率**（对每对节点 `(i, j)`，在节点 `i` 的源帧 `f_i` 与节点 `j` 的源帧 `f_j` 上直接校验对方可见投影落入自身掩码 `local_id` 的指示，同时统计共视支撑帧中 `obs_label[i, f] == local_id_j` 或 `obs_label[j, f] == local_id_i` 或二者互落入对方前景掩码的比例；若 `i` 与 `j` 为同帧且 `use_mutex=True` 仍为 0；须校验 `consensus_mode in ('label_map', 'containment')` 否则抛 `ValueError`）。
- `cluster_masks_view_consensus(..., use_mutex=True, use_depth_buffer=True, consensus_mode='label_map')`
  - 将 3 个参数透传给 `compute_view_consensus_matrix`。
  - 当 `use_mutex=False` 时，跳过 L1215 与 L1295 的 `fa.isdisjoint(...)` 互斥门控。

### 3.2 `tab_cloud/e2e_harness_eval.py`
- 新增 CLI 参数 `--profile_stages`（`action='store_true'`，默认 `False`）。
- **当 `--profile_stages` 为 `False` 时**：输出 JSONL 字段与计算路径 **100% 与现网一致**（不新增 `stage_timings` / `peak_vram_mb` 字段）。
- **当 `--profile_stages` 为 `True` 时**：在 `run_single_query_e2e` 内使用轻量上下文/计时栈（`time.perf_counter()`，严格防嵌套重复计数！）记录 **独占耗时（exclusive）** 并写入输出 JSONL：
  - `stage_timings`: `{'t_parse_api_s', 't_sam3_s', 't_vc_cluster_s', 't_fusion_bev_s', 't_reason_api_s', 't_core_refine_s', 'query_total_s', 'unattributed_s'}`（全部非负 `float`，`round(..., 4)`，且各阶段之和 `<= query_total_s + 1e-3`，`unattributed_s = max(0.0, query_total_s - sum_exclusive)`）。
  - `peak_vram_mb`: 若 `torch.cuda.is_available()` 则在每条 query 前 `reset_peak_memory_stats`、后记录 `max_memory_allocated / (1024**2)`；否则 `None`。
  - 若开启 `torch.cuda.is_available()`，仅在 profiler 开关开启时做 `torch.cuda.synchronize()` 并在注释中注明轻微同步开销。
- 检查并确保 `e2e_harness_eval.py` 现有 52 个 manifest 配置键与 `--allow_legacy_resume` 逻辑不被破坏（`profile_stages` 仅在开启时写入 `cfg`，避免破坏既有 v6.3 manifest 兼容）。

### 3.3 `tab_cloud/run_r1_confound_check.sh`（纯 LF，`set -euo pipefail`）
- **严禁调用 `run_e2e_v63.sh`**（其内部 L18–20 会强制覆盖为 `1 / 1024 / 4096`！）。
- 直接调用 `e2e_harness_eval.py`，严格对齐 `TAB-Base`（`run_full250.sh` L6–8）主推理参数：
  - `export TAB_THINKING=0`
  - `export TAB_IMG_MAX_SIDE=640`
  - `export TAB_API_MAX_TOKENS=1024`
  - `export TAB_GEN_TEMPERATURE=0`
  - `export TAB_FORCE_MULTI_IMAGE=1`
  - `export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"`
  - `export DASHSCOPE_API_KEY="$(tr -d '\r\n ' < /root/relay_key)"`
- 其余冻结算法参数（`--k_frames 24` ... `--no_floor_ground`）与 `run_e2e_v63.sh` 逐项完全一致，并附加 `--profile_stages`。
- 独立输出目录：`SAVE_DIR="${OUT_DIR:-/root/autodl-tmp/e2e_results/r1_confound_nothink640}"`；支持 `ONLY_IDX` 冒烟（不与全量混写）、`AUTO_SHUTDOWN=0|1`（`sleep 900; shutdown -h now` 兜底）；打印显式配置横幅与完成标记 `R1_CONFOUND_DONE`。

### 3.4 `tab_cloud/run_r2_qwen3vl32b.sh`（纯 LF，`set -euo pipefail`）
- 参数化支持：
  - `MODE="${MODE:-bf16_80g}"`（可选 `bf16_80g` / `bf16_tp2` / `awq_48g`）
  - `SPLIT="${SPLIT:-dev250}"`（可选 `dev250` / `nr3d250`）
  - `MODEL_NAME` 默认按 `MODE` 自动匹配（`bf16_*`: `Qwen/Qwen3-VL-32B-Instruct`；`awq_48g`: `Qwen/Qwen3-VL-32B-Instruct-AWQ`，并显著打印量化披露警示！）
  - `VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000/v1}"`
- **硬准入预检**（在跑 `e2e_harness_eval.py` 之前）：
  1. 用 `nvidia-smi` 打印 GPU 数量与显存（提醒 `bf16_80g` 需单卡 >= 75 GB，且 SAM3 固定占用 `cuda:0`，`bf16_tp2` 需确保双 48 GB 卡剩余显存足以容纳 SAM3 `fp16`！）。
  2. 用 `$PY` 请求 `${VLLM_URL}/models`，硬校验返回的 `data[].id` 包含 exact `$MODEL_NAME`，否则立即 `exit 2` 拒绝静默回退远程 API！
- 严格路由至本地 vLLM：`export DASHSCOPE_BASE_URL="$VLLM_URL"`, `export DASHSCOPE_API_KEY="EMPTY"`, `export TAB_FORCE_MULTI_IMAGE=1`, `export TAB_THINKING=0`（避免 Qwen3-VL-Instruct 端点拒绝 `enable_thinking` 参数，或提供 `TAB_THINKING_OVERRIDE` 可选变量）, `export TAB_IMG_MAX_SIDE=1024`, `export TAB_API_MAX_TOKENS=4096`, `export TAB_GEN_TEMPERATURE=0`，并传 `--model "api:${MODEL_NAME}" --profile_stages`。
- 独立输出目录 `/root/autodl-tmp/e2e_results/r2_qwen3vl32b/${MODE}_${SPLIT}`；支持 `ONLY_IDX`、`AUTO_SHUTDOWN=0|1` 与完成标记 `R2_QWEN3VL32B_DONE`。

### 3.5 `tab_cloud/run_r7_frontend_ablation.py` + `tab_cloud/run_r7_frontend_ablation.sh`
- **纯零 VLM API 成本**（若传入 `--cached_parse`，否则允许 `--oracle_only` 风格的类别名直取 `a['object_name']`，严禁意外产生远程 API 费用！）。
- 支持两种显式隔离模式：
  1. `--mode components`（固定 `--k_frames 24`，完全同一批 SAM3 掩码）：
     - 复用 `ablate_clustering_frontend.extract_mask_nodes_for_frames` 与 `cluster_masks_aabb_baseline`。
     - 在完全相同的 `mask_nodes` / `frames_meta` 上运行 5 个变体：`aabb_union`, `vc_full`, `vc_no_mutex`, `vc_no_depth`, `vc_containment`。
     - 记录每个变体的 `n_clusters`, `oracle_iou`（top-14）, `top14_bboxes`, `frame_ids`（精确保存该 query 使用的帧下标！）, 以及 **等簇数预算 Oracle IoU**：`oracle_iou_at_k`（`k in {5, 10, 14}`）与 `oracle_iou_eq_min`（取各变体簇数最小值 `min_c`，消除簇数不均混杂！）。
  2. `--mode k_scale`（`--k_frames_list 12,24,48`）：
     - 独立为每个 `k` 选帧（保存精确 `frame_ids` 列表，注明采用均匀采样 `np.linspace`），跑 `vc_full` 与 `aabb_union`，按 `k` 输出独立结果文件（避免与固定 24 帧组件消融混淆！）。
- 完整支持 `manifest.json` `run_id` 校验与断点续跑、`--only_idx` 冒烟。
- `run_r7_frontend_ablation.sh`（纯 LF）支持 `MODE=components|k_scale`、`CACHED_PARSE`、`ONLY_IDX`、`AUTO_SHUTDOWN=0|1`，独立输出目录 `/root/autodl-tmp/e2e_results/r7_frontend_ablation/`，完成标记 `R7_ABLATION_DONE`。

### 3.6 `tab_cloud/test_r1_gpu_scripts.py`（纯 `unittest`，零 GPU / 零网络）
覆盖 Codex 评审的 `T10`–`T22`：
- `T10`: Mock `urllib.request.urlopen` 调用 `agent.client.Client._response_api`，验证 `TAB_THINKING=0`, `TAB_API_MAX_TOKENS=1024`, `TAB_IMG_MAX_SIDE=640` 真正体现在最终 JSON body（`enable_thinking is False`, `max_tokens == 1024`）及 JPEG 缩放到 `<= 640px`。
- `T11`: 静态+动态核查局部环境覆写（`e2e_harness_eval.py` 与 `gt_b4_harness.py`）在正常及异常路径下均通过 `finally` 恢复环境变量（检查 AST / `try..finally` 结构，必要时用 mock 函数直接运行异常路径验证）。
- `T12`: Mock 本地 vLLM URL 路由（`DASHSCOPE_BASE_URL=http://127.0.0.1:8000/v1` + 校验 `Client` 请求 URL 精确为 `http://127.0.0.1:8000/v1/chat/completions`，不回退远程）。
- `T16`/`T17`: 用合成 3D 掩码测试 `compute_view_consensus_matrix` / `cluster_masks_view_consensus`：
  - 默认参数 (`use_mutex=True, use_depth_buffer=True, consensus_mode='label_map'`) 与旧调用结果逐元素完全一致；
  - `use_mutex=False` 允许同帧节点成边/合并（构造同帧两重合/近邻掩码对照验证）；
  - `use_depth_buffer=False` 在存在遮挡前景深度时产生与 `True` 不同的可见性结果；
  - `consensus_mode='containment'` 合法返回 `[0,1]` 对称矩阵，非法模式抛 `ValueError`。
- `T14`/`T15`: 核查 `e2e_harness_eval.py` 新增的独占阶段计时辅助类/函数（若抽成模块级 `_StageProfiler` 方便单测！）：嵌套 `sam3` 调用不重复计入外层阶段、`unattributed_s >= 0`、关闭时输出无 `stage_timings` 键。
- `T18`: 测试 `run_r7_frontend_ablation.py` 的等簇数预算计算函数（`oracle_iou_eq_min`、`oracle_iou_at_k`）与 `frame_ids` 均匀采样确定性。
- `T22`: 对 `run_r1_confound_check.sh`, `run_r2_qwen3vl32b.sh`, `run_r7_frontend_ablation.sh` 做静态检查：纯 LF（`b'\r' not in raw`）、含 `set -euo pipefail`、含 `AUTO_SHUTDOWN` 兜底、`run_r1_confound_check.sh` 绝不调用 `run_e2e_v63.sh` 且显式 `export TAB_THINKING=0 / TAB_IMG_MAX_SIDE=640 / TAB_API_MAX_TOKENS=1024`、`run_r2_qwen3vl32b.sh` 含 `/models` 硬校验与 `127.0.0.1`。

## 4. 交付要求
- 最终输出列出：Status（DONE/BLOCKED/FAILED）、全部 7 个创建/修改文件清单及改动摘要、Stage 5 需由 Antigravity 执行的测试命令、以及任何发现的源码边界风险。
