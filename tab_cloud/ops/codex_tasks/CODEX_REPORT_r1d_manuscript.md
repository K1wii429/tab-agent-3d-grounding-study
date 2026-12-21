## Status

**DONE** — 已完成两文件白名单内的 R1d 主稿大修与可复现附录。

## Files Changed

| 文件 | 修改内容 |
|---|---|
| [draft_main_conference.md](paper/draft_main_conference.md) | 校准统计结论，补齐 22 篇文献、算法伪代码、11 张表格、成本分析、消融检验及局限性 |
| [reproducibility_appendix.md](paper/reproducibility_appendix.md) | 新建附录，包含 52 项配置、环境变量差异、提示词协议、复算说明及实验隔离记录 |

## Verification Commands & Outputs

使用 PowerShell `Get-Content`、`ConvertFrom-Json`、`Get-FileHash`、正则匹配及 UTF-8 字节检查完成静态验证。

```text
UTF-8 valid, BOM=False, CR=0       PASS (2/2)
References / citations             22/22
Unmatched citations               0
Forbidden expressions / paths     0
Figure links                      5/5
Numbered tables                   11/11
Manifest keys                     52/52
Manifest value mismatches         0
Version history mismatches        0/9
Token cost mismatches             0/4
Refinement decomposition          PASS (4/4)
Source SHA256 matches             4/4
```

## Risks/Deviations

- 严格遵守两文件白名单，未创建额外的 `CODEX_REPORT_r1d_manuscript.md`，本回复作为交付报告。
- 如实披露 51 项配置完全一致，另 1 项 `dual_view_always` 在 Dev 中缺失。
- 历史诊断及仲裁数据沿用原稿，并在附录说明审计 JSON 未重新计算这些项目。
- 未执行 Python、Git 操作、云端连接或提权，未修改冻结结果及图表。

## Open Items

- **Antigravity Stage 5**：运行 Python 审计与单元测试复核。
- **R1、R2、R7**：脚本和协议已准备，仍待云端执行。主稿未声称这些实验已有结果。