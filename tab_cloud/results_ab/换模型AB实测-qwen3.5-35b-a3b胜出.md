# TAB-Agent 换模型 A/B 实测（第三轮）：qwen3-vl-plus vs qwen3.5-35b-a3b

日期：2026-11-03　实例：AutoDL RTX 3090 24G（已关机）
接口：中转站 `https://tokendance.space/gateway/v1`
样本：scanrefer_val_250_refined 的前两条（scene0527_00 毛巾 obj 11 / scene0606_00 椅子 obj 27）
设置：图片长边 640、`enable_thinking=false`、`max_tokens=1024`、SAM3 fp16、`TAB_SAM_BATCH=1`、`TAB_COARSE_RES=0`

## 一、总表

| 模型 | q000 毛巾 IoU | q001 椅子 IoU | 平均 IoU | acc@0.5 | 总 token | 单查询 token | 总耗时 | 单查询成本 | 250 条 API 成本 |
|---|---|---|---|---|---|---|---|---|---|
| **qwen3.5-35b-a3b** | **0.5153** | **0.6256** | **0.5705** | **2/2** | 663k | **331k** | 788 s | **¥0.65** | **≈ ¥163** |
| qwen3.5-27b（上轮基线） | 0.5021 | 0.6107 | 0.5564 | 2/2 | 858k | 429k | 1550 s | ¥1.09 | ≈ ¥272 |
| qwen3-vl-plus | 0.4950 | 0.0000 | 0.2475 | 1/2 | 891k | 446k | 980 s | ¥0.75 | ≈ ¥187 |
| qwen3.5-flash | 0.0000 | no_bbox | 0.0000 | 0/2 | 964k | 482k | 714 s | ¥0.36 | ≈ ¥90 |

（250 条 API 成本按官方价 × 实测单查询 token 估算，未含 GPU；GPU 约 ¥50–85/29h）

## 二、结论

**qwen3.5-35b-a3b 是唯一在三项上同时赢过 27b 的：IoU 更高（0.5705 vs 0.5564）、token 少 23%（331k vs 429k）、速度快一倍（788s vs 1550s）。**
官方对它的描述是"overall performance is comparable to that of the Qwen3.5-27B"，实测与描述一致，且更省——因为它是 MoE（35B 总参、3B 激活）。

**qwen3-vl-plus 不推荐用于本任务**：q000 与 27b 基本持平（0.4950），但 q001 完全跑偏（预测框在场景另一侧，IoU=0）。
它与论文同族（Qwen3-VL），视觉 benchmark 强，但在"多约束+共现关系"的 ScanRefer 查询上不如 Qwen3.5 系列稳定。

**qwen3.5-flash 依旧不可用**（0/2）。

## 三、注意：n=2，不能当定论

两条样本的方差极大（vlplus 一条 0.495、一条 0）。要在 250 条上确认，至少需要 20–30 条同分布抽样。
但 a3b 的三个优势方向一致（IoU、token、速度都朝好的方向），且官方定位就是 27b 的等价替代，因此**建议全量跑用 a3b，而不是 27b**。

## 四、这轮顺手修掉的三个 harness bug（影响复现，建议保留）

1. **`action=None` 崩溃**（`loop.py`）
   `_parse_output` 没解析出 Action 时，`re.match(r'^Finish\[...\]$', None)` 抛 `TypeError`，整个查询直接 `status=exception`。
   修复：解析不到 Action 时回一条"格式不对，请重写"的 observation，进入下一步而不是崩掉。

2. **Action 格式不容错**（`loop.py::_parse_action`）
   a3b 会输出 `Action: Tool Call: query_parse({...})`，原正则 `Action:\s*(\w+)\(` 不认 `Tool Call:` 前缀，导致它**连续 20 步全部被判为"Invalid Action format"**，21 秒就放弃（no_bbox）。
   修复：剥离 `Action:`/`Tool Call:`/`function_call:` 等前缀，并容忍 `{tool_name}({...})` 的包裹写法。
   **修完后同一条查询从 no_bbox 变成 IoU 0.6256**——这一条如果不修，会把它误判成"模型不行"。

3. **中转站空响应重试**（`client.py`）
   中转站偶发 HTTP 200 但 `content` 为空（`json.loads("")` 报 `Expecting value: line 1 column 1`）。
   修复：空响应短退避重试最多 4 次。本轮两个模型各 0 次触发，说明该问题与模型/时段有关，仍应保留。

## 五、本轮花费

| 项目 | 金额 |
|---|---|
| 中转站 token（vlplus 89 万 + a3b 66 万 + 重跑 35 万 ≈ 190 万） | ≈ **¥1.5** |
| 3090 卡时（约 1.9 小时） | ≈ **¥3.5** |
| 合计 | ≈ **¥5** |

## 六、文件

- `results_ab/vlplus/`：qwen3-vl-plus 的 results.jsonl、usage.jsonl、单条 res_q*.json
- `results_ab/a3b/`：qwen3.5-35b-a3b 的 results.jsonl、usage.jsonl、q001 重跑 usage_q1.jsonl
- `results_ab/a3b_q1/`：q001 修复解析器后重跑的 results.jsonl
