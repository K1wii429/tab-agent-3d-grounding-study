# Codex Plan Review — `r1_major_revision`

## 1. Summary Verdict

**判定：Major Revision Required，暂不建议直接进入实现阶段。**

双轨设计与四张独立工单的拆分方向合理，但已经发现配置对等、归档数据选择、统计推断和实验可复现性方面的实质性问题。

**本次为部分审查。** 按照你规定的第 5 条，检查过程中出现重复访问拒绝错误，已停止进一步检查。以下明确区分已核实的仓库事实与尚待验证的风险。

| 审查项目 | 判定 |
|---|---|
| Track A 本地复算 | 有条件可行 |
| R1 配置对等 | 存在已证实的参数覆盖问题 |
| R2 本地 32B | 需要补充接入验证 |
| R7 前端消融 | 尚不能批准 |
| 四工单拆分 | 建议采用 |
| 冻结结果保护 | 需要增加强制验收门槛 |

---

## 2. Blocking Flaws

### B1. R1 三个环境变量不能保证全部调用配置一致

**严重程度：P0，已核实。**

实际读取与覆盖路径如下。

| 文件及行号 | 实际行为 |
|---|---|
| `run_full250.sh:6–8` | 设置 `0 / 640 / 1024` |
| `run_e2e_v63.sh:18–20` | 强制设置 `1 / 1024 / 4096` |
| `client.py:82` | 读取 `TAB_IMG_MAX_SIDE` |
| `client.py:322` | 读取 `TAB_API_MAX_TOKENS` |
| `client.py:335–336` | 在 `TAB_USAGE_REALTIME` 相关路径处理 `TAB_THINKING` |
| `e2e_harness_eval.py:285–300` | 查询解析阶段临时强制关闭 thinking，设置 256 tokens |
| `gt_b4_harness.py:981–995` | 单簇验证阶段临时强制关闭 thinking，设置 128 tokens |

因此，`gt_b4_harness.py` 确实读取并修改了 `TAB_API_MAX_TOKENS`，但已确认的是 `ask_single_cluster_verify()` 的局部覆盖。真正的通用请求预算读取发生在 `client.py`。

**修订要求**

- 禁止直接通过外层 export 后调用原始 `run_e2e_v63.sh` 实现 R1，其内部会重新覆盖参数。
- 区分全局推理配置与各调用阶段的局部配置。
- 明确验证 `TAB_USAGE_REALTIME` 的实际取值及其控制分支。
- 使用 mock client 捕获最终请求参数，不能仅检查 shell 环境变量。
- 将实验名称限定为“主要推理配置对齐”，直到所有调用路径均完成验证。

### B2. Suite A 存在同名近似的空归档陷阱

**严重程度：P0，已核实。**

实际 PowerShell JSONL 解析结果如下。

| 文件 | 记录数 | 唯一 idx |
|---|---:|---:|
| `suite_a_clustering_aabb_vs_vc.jsonl` | 0 | 0 |
| `suite_a_full_clustering_aabb_vs_vc.jsonl` | 250 | 250 |

完整文件包含以下字段。

```text
idx
scene_id
type
run_id
target_cls
n_masks
aabb_n_clusters
vc_n_clusters
aabb_oracle_iou
vc_oracle_iou
aabb_top14_bboxes
vc_top14_bboxes
elapsed_s
```

必须显式指定 `suite_a_full_clustering_aabb_vs_vc.jsonl`。

禁止使用模糊匹配后选取第一个文件，也禁止空输入自动产生零值统计。

此外，该文件只有聚类摘要、Oracle IoU 和 Top-14 框等信息，无法单独支持重新执行 mask-level 的 `no_mutex`、`no_depth_buffer` 或 containment 消融。

### B3. 历史版本轨迹存在明确的不完整数据

**严重程度：P0，已核实。**

| 归档 | 记录数 | 唯一 idx | 可用范围 |
|---|---:|---:|---|
| `results_e2e_full250_v31.jsonl` | 151 | 151 | Partial |
| `smoke_v64_16.jsonl` | 16 | 16 | Smoke |
| `results_e2e_full250_v63.jsonl` | 250 | 250 | Full |
| `suite_c_nr3d/results_e2e_nr3d.jsonl` | 250 | 250 | Full |

v3.1 实际读取到的首行字段为：

```text
idx scene_id target_cls anchors explicit_anchors
n_raw_clusters n_clusters pick raw_oracle_iou
oracle_iou pred_iou pred_bbox n_coarse_hits
n_fine_frames n_windows cov_ratio why elapsed_s type
```

v3.1 缺少新版的 `pass1_conf`、`pred_iou_pre_refine`、`rescue_triggered` 等字段。

建议版本表强制增加：

- `n_observed`
- `n_expected`
- `coverage`
- `evaluation_scope`
- `comparable_to_full250`

禁止将 v3.1 的 151 条和 v6.4 的 16 条直接纳入全量版本排名。

### B4. R2 尚未证明本地 vLLM 接入与显存方案可运行

**严重程度：P0，部分核实。**

`e2e_harness_eval.py` 已确认存在以下路径。

```python
# L2534
ap.add_argument('--model', default='api:qwen3.5-35b-a3b')

# L2707
model = Sam3Model.from_pretrained(
    args.sam_path, dtype=torch.float16
).to('cuda:0').eval()

# L2708
client = None if (args.oracle_only and args.cached_parse) else Client(args.model)
```

这意味着：

1. 默认模型仍然指向 API。
2. 必须显式传入 `--model`。
3. SAM3 固定占用当前可见设备的 `cuda:0`。
4. vLLM 权重预算之外，还需预留 SAM3、KV cache、视觉编码器及运行时工作空间。
5. `TP=2` 双 48GB 不自动保证能够与 SAM3 共存。

尚未完成 `Client` 本地模型分支检查，因此不能确认裸模型名、`api:` 前缀或 OpenAI-compatible 本地服务哪一种接入方式实际有效。

R2 必须先增加独立的模型接入 smoke 与显存准入检查，再开放全量运行。

### B5. 精确账单、wall-clock 与反事实统计缺乏已确认的数据来源

**严重程度：P0。**

v6.3 首行已确认存在：

```text
pass1_pick
pass2_pick
pass1_conf
pred_iou_pre_refine
pred_iou_core_only
pred_iou
pred_iou_raw
rescue_triggered
rescue_succeeded
rescue_prompt
elapsed_s
```

首行未见以下字段：

```text
prompt_tokens
completion_tokens
reasoning_tokens
retry_count
request_start_time
request_end_time
stage_timings
peak_vram_mb
no_active_rescue
```

因此需要建立明确的证据等级。

| 指标 | 当前可支持程度 |
|---|---|
| Pass 1 置信度 | 存在字段，仍需检查全量缺失率 |
| Rescue 触发次数 | 存在字段，可进一步聚合 |
| CoreRefine 前后差异 | 存在相关字段，需验证阶段语义 |
| `sum(elapsed_s)` | 可计算累计查询耗时 |
| 精确 wall-clock | 需要独立起止时间或可靠日志 |
| Retry token | 需要请求级 usage 或完整日志 |
| `no_active_rescue` 反事实 | 缺少直接字段，需验证能否重建 |

不能将缺失 token 当作零，也不能将累计查询耗时直接标为 wall-clock。

---

## 3. Edge Cases & Risks

### E1. 阶段计时存在跨函数重复计算风险

已定位以下实际函数。

| 函数 | 起始行 | 风险 |
|---|---:|---|
| `coarse_scan_class_frames` | 385 | 内部调用 SAM3 |
| `refine_target_bbox_multiview` | 664 | 内部再次调用 SAM3 |
| `complete_target_bbox_core_projection` | 740 | 包含 SAM3 重试路径 |
| `run_active_visual_rescue` | 998 | 包含分割及进一步细化 |
| `scan_class_clusters` | 1149 | 分割与聚类阶段可能交织 |
| `run_single_query_e2e` | 1595 | 总调度及多个分支 |

若简单同时包裹父函数和子函数，可能产生重复计时。

建议明确区分：

- `exclusive_stage_time`
- `inclusive_stage_time`
- `query_total_time`
- `unattributed_time`

GPU 同步计时应仅在 profiler 开启时生效，并披露同步开销。

### E2. R7 不能预设三个独立开关一定足够

当前尚未完成 `view_consensus.py` 函数体检查，不能确认 `mutex`、深度缓冲及 containment 的具体耦合关系。

工单应要求先检查：

- mutex 是否同时影响相似度构图与最终合并。
- depth buffer 是否同时决定可见性、分母和支持视图。
- containment 是否改变边权、候选边集合或聚类更新。
- Top-k 是否在同一评分规则和候选池上执行。

每个消融都应保持其他计算路径不变，并提供默认配置回归证据。

### E3. `k_frames=48` 无法从仅有的 24 帧掩码直接得到

计划同时要求“同一批 24 帧 SAM3 掩码”和 `{12,24,48}` 缩放实验，需要明确拆开。

建议：

- 固定 24 帧进行组件消融。
- 独立准备最大 48 帧的候选集合进行缩放实验。
- 保存每个 query 的 frame ID 清单。
- 明确是否采用嵌套采样，以及该采样是否改变冻结算法原有选帧策略。

### E4. 场景聚类统计仍需完善

McNemar 精确检验并不会自动处理同场景查询的相关性。

建议将普通 McNemar 作为配对查询级结果，同时提供场景级稳健推断。连续指标的符号翻转也应共享同一场景的翻转符号。

Holdout 的 18 对 8 场景比较尤其需要注意：

- 明确 query-weighted 与 scene-weighted estimand。
- 置换单位使用场景。
- 说明分组可交换性假设。
- 不将 Nr3D 重叠与否直接解释为因果效应。

MDE 需要声明显著性水平、双侧设定、配对不一致比例、场景相关性及多重检验处理方式。

### E5. Token 定价比例方向有歧义

计划写作“`1:1 / 1:4 / 1:6` 输出:输入”。

若意图是输出 token 单价为输入的 1、4、6 倍，则应定义：

\[
C(r)=T_{\mathrm{input}}+rT_{\mathrm{output}},
\quad r\in\{1,4,6\}
\]

并将比例标为输入:输出，避免反向计算。

---

## 4. Concrete Revision Recommendations

建议采用四张独立工单，增加明确的文件权限边界和数据接口。

### 工单 A — `CODEX_TASK_r1a_audit.md`

**建议写入白名单**

```text
tab_cloud/audit_r1_revision.py
tab_cloud/test_audit_r1_revision.py
tab_cloud/e2e_results/audit_r1_revision.json
tab_cloud/e2e_results/audit_r1_revision.txt
```

审计 JSON 至少包含：

```json
{
  "schema_version": "1.0",
  "sources": {},
  "coverage": {},
  "paired_statistics": {},
  "cluster_diagnostics": {},
  "version_history": {},
  "suite_a": {},
  "refinement": {},
  "token_accounting": {},
  "geo_refine": {},
  "nr3d": {},
  "configuration_diff": {},
  "limitations": []
}
```

每项关键统计保留来源、样本量、分母、缺失数、计算方法与可用状态。无法获得的数据输出 `null` 和原因。

### 工单 B — `CODEX_TASK_r1b_figures.md`

**建议写入白名单**

```text
paper/generate_figures.py
paper/下现有对应图表输出文件
```

仅消费工单 A 的审计 JSON。

- 禁止自行重新选择归档。
- 禁止硬编码尚未复核的统计数字。
- 必需字段缺失时明确失败。
- 区分 `unseen relative to Dev` 与 `unseen across all datasets`。

### 工单 C — `CODEX_TASK_r1c_gpu_scripts.md`

**建议写入白名单**

```text
tab_cloud/e2e_harness_eval.py
tab_cloud/run_r1_confound_check.sh
tab_cloud/run_r2_qwen3vl32b.sh
tab_cloud/run_r7_frontend_ablation.py
tab_cloud/run_r7_frontend_ablation.sh
tab_cloud/test_view_consensus.py
tab_cloud/test_r1_gpu_scripts.py
```

以下文件建议设为条件白名单，完成源码耦合检查后再决定是否开放。

```text
TAB-Agent/agent/tools/view_consensus.py
tab_cloud/gt_b4_harness.py
实际 Client 实现文件
```

所有补测使用独立输出目录与 manifest，禁止覆盖历史结果。

### 工单 D — `CODEX_TASK_r1d_manuscript.md`

**建议写入白名单**

```text
paper/draft_main_conference.md
paper/现有参考文献文件
paper/新增复现附录文件
```

要求每个关键数字可追溯到审计 JSON 的字段路径。

尚未执行的 GPU 实验不得写成已完成结果。匿名仓库占位声明也不能表述为已经公开发布。

### 推荐执行依赖

```text
A ──→ B ──→ D
│           ↑
└───────────┘
C ──→ 补测验收 ──→ A 更新 ──→ B/D 更新
```

C 可以与 A 并行开发。工单及 DSH 话术由 Antigravity 验收后另行生成。

---

## 5. Missing Tests/Verification Checks

以下建议列为 Antigravity 强制验收项。

| ID | 验收内容 | 通过标准 |
|---|---|---|
| T01 | Suite A 文件选择 | 明确读取 full 文件，250 条唯一 idx |
| T02 | 空归档保护 | 空文件触发明确错误 |
| T03 | v3.1 覆盖率 | 151 条，标记 partial |
| T04 | v6.4 覆盖率 | 16 条，标记 smoke |
| T05 | 配对完整性 | idx、scene_id、样本身份一致 |
| T06 | 缺失字段处理 | 缺失与零严格区分 |
| T07 | McNemar | 人工构造 discordant pairs 验证 |
| T08 | 聚类 Bootstrap | 同场景整体重采样，固定 seed |
| T09 | Holm 校正 | 固定检验族，与参考结果一致 |
| T10 | R1 参数 | 捕获最终请求的 thinking、图片尺寸与 token 上限 |
| T11 | 环境恢复 | 正常及异常退出后恢复局部覆盖参数 |
| T12 | R2 本地接入 | 验证请求目的地和模型标识，无意外远程回退 |
| T13 | R2 显存 | SAM3 与 VLM 同时加载后完成多模态推理 |
| T14 | Profiler 关闭 | 原有预测与输出结构保持一致 |
| T15 | Profiler 开启 | 阶段计时非负，明确重叠及未归类时间 |
| T16 | R7 默认模式 | 与冻结 VC 的候选框及 Oracle IoU 一致 |
| T17 | R7 消融隔离 | 每次只改变指定组件 |
| T18 | 缩放实验 | 保存并验证实际 frame ID |
| T19 | Smoke 与续跑 | 不混入全量结果，不跨配置续跑 |
| T20 | 冻结保护 | 实现前后历史归档内容哈希一致 |
| T21 | 原有单测 | 全部通过，实际数量重新确认 |
| T22 | Shell 脚本 | LF、语法、退出码、失败保护与关机条件通过 |

---

## 6. Inspection Stop Report

根据第 5 条操作限制，已停止进一步检查。

首次 Python 检查的原始错误为：

```text
No Python at '"C:\Users\K1wii\AppData\Local\Programs\Python\Python312\python.exe'
```

随后 PowerShell 检查 `frozen_pool_dev250` 时出现以下错误，并在递归检查中再次出现：

```text
Get-ChildItem : 对路径“D:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\tab_cloud\e2e_results\frozen_pool_dev250”的访问被拒绝。
```

```text
FullyQualifiedErrorId : DirUnauthorizedAccessError,Microsoft.PowerShell.Commands.GetChildItemCommand
```

因此，以下事项仍未完成实证核查：

- `frozen_pool_dev250` 内部结构及本地 `mask_cache` 完整性。
- `view_consensus.py` 的实际函数耦合。
- `audit_validation_suites.py` 与原有单测的完整逻辑。
- 本地 vLLM 客户端分支。
- 三份 manifest 的 52 项配置键。
- 审稿包与计划中所有统计数字的逐项复算。

**最终建议：批准四工单拆分，暂缓批准 GPU 全量执行和论文数字定稿。** 优先修正 B1–B5，并完成剩余只读源码核查。

本轮未修改、创建或删除任何文件，未执行 Git 提交或推送，未连接 AutoDL，未调用 SSH。