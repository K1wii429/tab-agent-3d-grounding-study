## Status

**DONE — R1/R7 图表脚本、主稿与可复现附录已完成整合，静态核查通过。** 图片生成与运行时验收留给 Antigravity Stage 5。

## Files Changed

| 文件 | 改动摘要 |
|---|---|
| `paper/generate_figures.py` | Figure 3a 增加 R1 数据点，新增 Figure 6 三面板及一致性校验，`main()` 生成全部六张图。 |
| `paper/draft_main_conference.md` | 更新摘要、引言、实验、局限与结论，补齐 R1 配对统计、成本、阶段剖析及 R7 组件与帧数消融，表格连续编号至 Table 14。 |
| `paper/reproducibility_appendix.md` | 更新审计来源、运行状态、五个 manifest ID、显存、计时及历史缺失字段说明。 |

## Verification Commands & Outputs

使用 PowerShell `Get-Content`、`ConvertFrom-Json`、`Select-String`、严格 UTF-8 解码及内存静态检查完成核验。

| 核查项目 | 输出 |
|---|---|
| 审计 JSON 顶层键 | PASS — 15 |
| 数值与一致性检查 | PASS — 53/53 |
| UTF-8 / LF | PASS — 3/3，CR=0 |
| 参考文献原文 | PASS — 未修改 |
| 双向引用 | PASS — 22/22 |
| 禁用词 / 正文内部路径泄漏 | PASS — 0 / 0 |
| 表格连续编号 | PASS — Table 1–14 |
| Markdown 表格列数 | PASS |
| Figure 链接与脚本输出名 | PASS — 6/6 |
| 新增审计结果硬编码 | PASS — 0 |
| R1 独占阶段合计 | PASS — 20.6186676 s，100% |
| 虚构 R2 结果 | PASS — 0 |

## Risks/Deviations

- 审计显示 R1 与冻结版的 unique 神谕命中分别为 **49/92、48/92**，multiple 均为 **84/158**。正文按实际数据区分。
- R7 两次独立的 24 帧运行分别得到 **50.00%** 和 **46.80%**，已分表报告。
- 冻结版 104 次双视角触发及 R1 GPU 型号来自任务说明，附录已明确其来源边界。
- 按三文件白名单限制，本报告直接通过回复交付。未生成图片、调用 `tabenv`、申请提权、连接云端或执行 Git 提交。

## Open Items

由 Antigravity 在 Stage 5 使用指定环境执行以下命令。

```powershell
python -B paper/generate_figures.py

Push-Location tab_cloud
python -B -m unittest -v test_audit_r1_revision
Pop-Location
```

验收重点包括：

- 确认输出 `ALL_FIGURES_REGENERATED_OK`。
- 检查六组 PNG/PDF，重点检查 Figure 3a 标签及 Figure 6 的图例、标注和终点间距。
- 按附录 Section E 执行只读审计复算。

**仅 R2 保持待 80 GB 云端执行状态。**