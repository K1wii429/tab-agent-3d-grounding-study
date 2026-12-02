# 工作区规则

## 科研 / 论文任务：按需调用 ScholarSeed 技能库

本地已迁移 ScholarSeed 技能库至当前工作区：

```
d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\ScholarSeed\skills\community\<skill-name>\SKILL.md
```

当任务涉及科研、论文、文献、研究设计、审稿、形式化验证或论文笔记时，按需先读取对应技能的 `SKILL.md` 再执行。

### 技能索引

| 技能 | 用途 |
|---|---|
| `academic-research-guidance` | 学术概念、论文理解、科研方法论咨询 |
| `literature-review` | 撰写或修改 Related Work、文献综述 |
| `precise-literature-search` | 针对精确研究问题检索候选论文 |
| `agentic-search` | 分层式论文发现与深挖 |
| `fast-search` | 快速确认论文或概念 |
| `web-search` | 公开网页检索并给出引用 |
| `pdf-evidence` | 论文 PDF 带页码证据定位 |
| `highlights-to-insights` | 论文全文与批注整理笔记 |
| `project-literature` | 项目内文献库管理 |
| `research-idea-partner` | 生成与打磨研究想法 |
| `design-research-validation` | 设计或评审实验验证方案与消融实验 |
| `formal-verification` | 数学命题形式化验证 |
| `find-skill` | 技能检索 |
| `plugin-create` | 编写本地工作流插件 |
| `scholarseed-product-operations` | ScholarSeed 产品侧操作 |

## 项目背景（TAB-Agent 复现与优化）

- 核心代码：`TAB-Agent/`（论文 TAB-Agent, EMNLP 2026）
- API 复现脚本与说明：`TAB-API-复现/`
- 云端实验脚本、结果与报告：`tab_cloud/`
- 本地单条复现工作区与点云：`tab_workspace/`
- DSH 迁移交接上下文：`DSH_HANDOFF.md`
- 外部环境：原 Python 虚拟环境位于 `C:\Users\K1wii\Work\tabenv`（未复制，避免硬编码路径失效）；云端 AutoDL 3090 通过 `tab_cloud/ssh_run.py` 与 `TAB_SSH_*` 环境变量连接。
- 核心结论文档：`tab_cloud/汇报版-优化工作.md`、`tab_cloud/技术报告-优化实验.md`、`tab_cloud/失败归因报告-54条.md`、`tab_cloud/优化方案总结与失败特征.md`
