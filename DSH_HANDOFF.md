# DSH 项目迁移交接文档

本文件整理自 DeepSeek Harness 会话「三维重建论文汇报准备」（会话 ID：`session-e60351d4-ad3d-4ebe-ac9c-b6e5e351463f`，共 218 轮对话，周期至 2026-12-01），便于在 Antigravity 中无缝继续推进。

## 1. 迁移目录对照

原目录均已完整保留，以下目录已复制到当前工作区 `d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity`：

| 工作区目录 | 原路径 | 内容说明 |
|---|---|---|
| `TAB-Agent/` | `C:\Users\K1wii\Work\TAB-Agent` | TAB-Agent 主代码仓库，含 API 适配、缺陷修复与消歧模块 |
| `TAB-API-复现/` | `C:\Users\K1wii\Work\TAB-API-复现` | 早期 API 方式复现说明、测试脚本与模型下载脚本 |
| `tab_cloud/` | `D:\tab_cloud` | AutoDL 3090 云端评测套件、ScanRefer 250 条全量结果、14 组优化/诊断实验脚本与结果、全部 Markdown/Word 报告与图表 |
| `tab_workspace/` | `D:\tab_workspace` | 本地单条复现工作区（scene0050_00）、重建点云 `.ply` 文件及早期汇报文档 |
| `ScholarSeed/` | `C:\Users\K1wii\Work\ScholarSeed` | 达摩院 ScholarSeed 科研技能库，用于实验设计评审与文献调研 |

未复制但仍可用的本地环境：
- Python 3.12 虚拟环境：`C:\Users\K1wii\Work\tabenv`（含 Open3D 等依赖，因 venv 含绝对路径未直接复制）
- 点云查看软件：CloudCompare 2.13.2（已安装在 D 盘）
- 云端算力：AutoDL RTX 3090 实例（当前处于关机停计费状态；连接凭证通过 `TAB_SSH_*` 环境变量传入，不在仓库中明文保存）

## 2. 研究主线与已完成成果

### 2.1 阶段一：论文调研与本地单条复现
- 选定目标论文：TAB（Think, Act, Build，EMNLP 2026，Agentic 3D Visual Grounding）。
- 改造 `TAB-Agent/agent/client.py` 支持 API 模式，在本地无独显笔记本上端到端跑通 ScanNet `scene0050_00` 单条查询，3D IoU = 0.7397，并导出点云结果至 `tab_workspace/`。

### 2.2 阶段二：ScanRefer val refined 250 全量复现
- 在 AutoDL 3090 上用 SAM3（本地 GPU）+ `qwen3.5-35b-a3b`（词元跳动中转站 API）全量跑通 250 条评测集，标注 GT 与论文逐条对齐（误差 0.0000）。
- 定位并修复两处真实代码缺陷：
  1. 类别名未转义（如 `counter/desk` 的斜杠破坏掩码缓存路径）。
  2. 预测框解析器硬编码 `chat_history[-2]`，遇到格式重写时错位。
- 修复后基线成绩：
  - 平均 IoU：0.3977（论文官方 0.4213）
  - acc@0.25：65.2%（论文官方 71.2%）
  - acc@0.5：41.2%（论文官方 45.2%）
  - 失败条数从 12 条降至 1 条（0.4%）。

### 2.3 阶段三：从复现转向改进与系统性失败归因
- 针对 multiple 子集中的 54 条零分样本（IoU = 0），系统性验证了 9 类优化方案（序数词几何排序、约束清单校验、终局校验、修框、多帧投票/换用 `qwen3-vl-plus`、掩码生长 3 版、显式关系过滤、序数共识、失败预测），均未通过预设判据。
- 借助 ScholarSeed 的 `design-research-validation` 评审实验设计，并对 54 条零分样本完成 479 个候选级 3D 反投影诊断，得出核心瓶颈结论：
  - 好掩码稀疏：947 条帧记录中 IoU >= 0.5 的帧仅占 3.1%（29 个），无法靠便宜统计量选帧（选帧约等于随机 5.1%）。
  - 候选排名靠后：正确候选在 SAM 置信度榜中通常排在第 5 至 12 名，top-k 过滤容易丢弃。
  - 缺乏实例身份：跨视角掩码难以聚类融合；VLM 在干净 GT 实例上的选择效率为 66%（acc@0.5 可达 37.5%），而在残缺跨视角候选上降至 25%（跨帧画布尝试仅 2.1%）。
  - 上界量化：基线 2 帧现状 3.7%，单帧 SAM3 天花板 5.9%，24 帧神谕天花板 27.8%，GT 实例 + VLM 整帧标注可达 37.5%。

## 3. 关键文档索引

建议后续开发或写论文时优先查阅：
- 导师汇报总览：`tab_cloud/汇报版-优化工作.md`
- 完整技术报告（含全部 14 组实验）：`tab_cloud/技术报告-优化实验.md`
- 54 条零分样本归因：`tab_cloud/失败归因报告-54条.md`
- 实验设计评审：`tab_cloud/验证评审-失败方案与实验设计.md`
- 优化方案汇总与失败特征：`tab_cloud/优化方案总结与失败特征.md`
- 全量 250 条复现报告：`tab_cloud/最终报告-full250.md` 与 `tab_cloud/复现成果说明.md`
- 早期复现过程讲解：`tab_workspace/复现过程讲解-向导师描述.md`

## 4. 下一步可选方向

1. 方向 A（分析型论文，风险低、数据已齐）：系统阐述免训练 3D grounding agent 在同类物体场景失败的因果链与量化瓶颈。
2. 方向 B（方法改进，工程风险较高）：引入 3D 实例分割模型（如 Mask3D）替代逐帧 2D 掩码反投影，直接为候选提供 3D 实例身份（需解决 MinkowskiEngine 等环境依赖）。
