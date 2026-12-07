# 从复现 TAB 到独立 3D Grounding：改进与实验计划

**建议只押一条主线：先保住候选身份，再把额外视角预算花在能区分候选的地方。** 多帧不是目的：新帧要么补到此前缺失的表面，要么提供区分两个真实候选的证据。其余模块只在证明有净收益后进入默认配置。主结果只用一条不读取 TAB 预测、不读取 GT 的独立 E2E 路径。

依据是 `CODEX-REVIEW.md:3` 和本地 9 个项目文件；下文源码行号相对于 `tab-agent-3d-grounding-study/`。历史数值是文档报告值或论文参考值，不是本次复跑结果。`INVENTORY.md:21` 只用于定位缺失产物，未读取其中未落盘的源码、逐条预测或日志。所有涨点区间均为**规划假设**，验收数字是预设门槛，不是预测置信区间。

## 1. 先做 1–2 天的无 GPU 修复

### 第 1 天：改稿和补证据

**主表、摘要、结论一起改（P0-1、P0-3）。** 从 `paper/draft_main_conference.md:94` 改表：每行绑定 `run_id / split / planned n / 有效框数 / Acc@0.25 / Acc@0.5 / mIoU / multiple@0.5 / s/query / 证据状态`。缺字段填 `—`，不要用另一版本补。正文按下面分区；正文保留最终结果，逐条回放不了的统计量和耗时从主张中撤下。

| 分区 | 立即可落笔的口径 |
|---|---|
| TAB 参考 / 本地对照 | 论文 71.2% / 45.2% / mIoU 0.4213 只作参考。本地修复前 39.2% 和修复后 41.2% Acc@0.5 单列；后者是混合实验的历史对手，不是官方逐条基线。`tab_cloud/技术报告-优化实验.md:37` |
| 独立 E2E，ScanRefer 250 | v2.1：46.4% / 33.2% / 0.2904，34.4 s/query；v4.3：`—` / **38.8%（97/250）** / 0.3357，52.7 s/query。两行都是历史全量，不冠以新配置。`tab_cloud/技术报告-优化实验.md:209`、`00_项目总览与文件导航.md:23` |
| 混合后处理，ScanRefer 250 | 66.0% / 45.6%（114/250）/ 0.4000；耗时留空。恢复并核对配对后才写 `+13/−2`、`p=0.00739`，列头明确 **vs. 本地修复后 TAB**。`paper/draft_main_conference.md:102` |
| 开发、诊断、跨库 | v5.2 val50 单表：最终 20/50，精修前 21/50 为阶段指标；GT-controlled 的 17/52 → 30/52 单列选 ID；oracle 单列覆盖上界；Nr3D 122/210 单列 `instance-matching`，同时交代计划 250、缺 40，68.0% 只作协议待核的参考。`00_项目总览与文件导航.md:24`、`paper/draft_main_conference.md:114`、`paper/draft_main_conference.md:133` |

摘要 `paper/draft_main_conference.md:5`、贡献 `paper/draft_main_conference.md:23`、结论 `paper/draft_main_conference.md:168` 用同一口径。**可直接替换的摘要结果句：**“我们在 ScanRefer 上分别评估独立 RGB-D grounding 与接在本地 TAB 复现后的几何后处理。独立 v4.3 在 250 条上的 Acc@0.5 为 38.8%，平均 52.7 s/query；混合后处理为 45.6%，本地 TAB 为 41.2%。受控选 ID 实验用于定位消歧问题，不计入 E2E；在可用的 Nr3D 210 条上，独立 v2.1 的实例匹配率为 58.1%。目前未建立超越 TAB 论文结果的证据。”把现有 `SOTA`、`intrinsic ceiling`、超加性、无偏转移改为可检验问题，而非摘要结论。

**证据包按主表行收，不按版本名猜配置（P0-2、P0-3、P1-5）。** 先请作者从已有离线归档交付 split/GT、修复后 TAB、v2.1、v4.3、混合输入/脚本/输出、v5.2、Nr3D，再补受控和失败归因。待找的例子：`INVENTORY.md:1029`（标注）、`INVENTORY.md:1639`（TAB raw）、`INVENTORY.md:1259`、`INVENTORY.md:1261`、`INVENTORY.md:1270`（E2E raw）、`INVENTORY.md:1025`（混合分析相关脚本，仅目录线索）、`INVENTORY.md:1559`（Nr3D）、`INVENTORY.md:1162`、`INVENTORY.md:1744`（候选、投票诊断）。核心 `gt_b4_harness.py` 也要和实际启动配置一起交付（`INVENTORY.md:1515`、`INVENTORY.md:1663`）。交不出的行标“仅汇总，未回放”，不反推逐条预测或历史 CLI。

- **最小交付物：** `manifest.json`（split、代码及依赖/权重哈希、完整有效参数、模型快照或实际请求标识、prompt/parse 哈希、帧与标定清单、随机种子）；`queries`（计划分母与稳定键映射）；`predictions.jsonl`（每条状态、原精度 `pred_bbox`、各阶段候选 ID 和 bbox、选用帧、调用与重试成本）；独立 `gt`、CPU scorer 和由它生成的 `summary`。文本、请求和诊断图只保留回放必需信息，不记录凭证；只有服务别名时，不承诺能重现同一次模型响应。混合行还必须有两路输入哈希及逐条 `keep/swap/average` 决策。
- **回放验收：** 用 `(dataset, scene_id, object_id, ann_id)` 或数据集稳定 utterance ID 配对；旧档只剩 `idx` 时，先用原标注顺序与描述哈希核对映射，证实不了则不配对。按预定 split 左连接，CPU 从原框重算计数；给 TAB 对手名、`赢/输/同对/同错`、场景级 95% CI。`paper/draft_main_conference.md:114` 把 `vs. Uniform Random` 和 `vs. B2-v2` 分列；前者按逐条候选数算 Poisson-binomial，后者按配对翻转算 McNemar，没有逐条记录就不补 p。只保存 4 位 IoU 且找不到原框的记录不能用于阈值边界复核。
- **54 条另立账本：** 分别交付选入的原始 run、产生诊断表的 run 和相同 query 的阶段日志；投票 2/54 或 4/54 用同一指标重算，查不到就删数字（`tab_cloud/技术报告-优化实验.md:54`、`tab_cloud/技术报告-优化实验.md:100`、`paper/draft_main_conference.md:51`）。旧小样本效率结论同步从交接稿撤下（`DSH_HANDOFF.md:44`）。

### 第 2 天：把评测入口改成可回放的协议

以下是待改位置，不是已改代码。先做纯 CPU 的 manifest/评分/断点测试，GPU 加载放在预检之后。

| 位置与编号 | 具体修改与验收 |
|---|---|
| `tab_cloud/e2e_harness_eval.py:1805`、`tab_cloud/e2e_harness_eval.py:1844`、`tab_cloud/e2e_harness_eval.py:1860`（P0-2） | 预检全 split、拒绝未知/重复 `idx`。按预期 query 集合及有效配置的 SHA-256 隔离输出；普通 `--only_idx` 是独立诊断 scope，不能 append 到全量文件。正式分片另设任务清单，只有全量 `run_id` 一致、分片互斥、键集合完整才合并。resume 核对行级 `run_id + query_key + description_hash`；旧无 manifest 文件只读导入，不能续写。用同一个输出路径测试“同配置续跑成功、切版本/改描述/切筛选拒绝”。 |
| `tab_cloud/e2e_harness_eval.py:1428`、`tab_cloud/e2e_harness_eval.py:1880`、`tab_cloud/e2e_harness_eval.py:1910`、`tab_cloud/e2e_harness_eval.py:1932`、`tab_cloud/e2e_harness_eval.py:1940`（P0-2） | 收窄执行重试边界，先完成推理或构造终态，再统一写一条；图片清理、打印失败不触发重新推理或重复 append。终态分 `ok/no_clusters/data_missing/invalid_prediction/runtime_error`，后几种保留 `bbox=null`、原因、尝试次数和总耗时。CPU 汇总把无预测记 0，一条有效非相交框仍是 `ok`；意外缺行标 `missing_record`、计 0 且阻止发布，重复行/未知键直接报错。结束对账计划/写入/各状态数，不以 `DONE` 代替成功。测试三次超时仍写一行、坏帧不改变分母、断电残半行不被当成完成。 |
| `tab_cloud/e2e_harness_eval.py:66`、`tab_cloud/e2e_harness_eval.py:1411`、`tab_cloud/e2e_harness_eval.py:1489`、`tab_cloud/e2e_harness_eval.py:1767`（P0-2） | 区分“几何框之间的 IoU”和“评分”。统一校验框为 6 个有限数、尺寸严格正、体积和并集有限；GT 非法阻断 benchmark，预测非法记失败，JSON 禁止 NaN。打印可四舍五入，机器记录和 scorer 必须用全精度，按 `>=` 判两档阈值。测试 `0.24996/0.25/0.49996/0.5`、NaN、负尺寸、无框和不相交；覆盖早返回与正常路径。 |
| `tab_cloud/e2e_harness_eval.py:201`、`tab_cloud/e2e_harness_eval.py:1275`、`tab_cloud/e2e_harness_eval.py:1851`、`tab_cloud/e2e_harness_eval.py:1872`、`tab_cloud/e2e_harness_eval.py:1898`（P0-2） | `--cached_parse` 由只读描述的生成器产出，校验 `query_key + description_sha256`、split、解析 schema/代码、prompt、模型/解码签名贯通；只允许文本解析字段，不接 `dataset_class/gt_bbox/object_id`。留生成脚本及其无 GT 输入清单，哈希只证明一致性，不单独证明来源。提供缓存时文件不存在、缺项、重复、错签名一律在加载 SAM 前报错；若要补生成，按新完整缓存重建 manifest。尤其禁止部分 oracle cache 配 `client=None` 后隐式调用解析。 |
| `tab_cloud/e2e_harness_eval.py:1206`、`tab_cloud/e2e_harness_eval.py:1445`、`tab_cloud/e2e_harness_eval.py:1480`、`tab_cloud/e2e_harness_eval.py:1756`、`tab_cloud/e2e_harness_eval.py:1883`（P0-2、P1-3） | 推理函数不接 `gt_bbox`；只见 `opaque_query_id/scene/description/RGB-D/calibration`。输出不可变候选池、选择和最终框，评分进程再读 GT。`--oracle_only` 改为评分同一份候选 dump，而不是重新分支跑一套地标；oracle 框文件与 `pred_bbox` 不可互作输入。禁用 GT/实例文件访问后用 stub 走通推理，并验证更换评分 GT 不会改变预测哈希。 |
| `tab_cloud/e2e_harness_eval.py:927`、`tab_cloud/e2e_harness_eval.py:1011`、`tab_cloud/e2e_harness_eval.py:1613`、`tab_cloud/e2e_harness_eval.py:1675`、`tab_cloud/e2e_harness_eval.py:1746`（P1-3、P1-4、P1-5） | 在调用侧验 `tile/shortlist/pick` 为整数且属于实际允许 ID，shortlist 去重并记录丢弃；无法决策记 `invalid_prediction`（原因 `invalid_id`），不偷换第 1 框。记录 `base_pick_id/base_box → core_box → floor_box → rescue_id/rescue_box → final_id/final_box` 和变更原因；把 `produced_box` 与离线 `hit` 分开。把 refine/core/floor/rescue/tiebreak 和 verify 固化为独立有效开关，复用到救援内部；测试关闭 core 不进 legacy 或救援 core、关闭 rescue 不同时改变独立 verify。 |

## 2. 八条可验证的方法方向

指标先统一：`R@0.5` 是给定阶段至少一框达标的查询数 / 全部计划查询数；`C@0.5` 是**精修前**同一候选池有达标框时选中它的比例。没有补框/救援时，Acc@0.5 = `R×C`。若 `R=60%`、`C=80%`，才刚好到 48.0%；`R=55%` 即使 `C=80%` 也只有 44.0%。这解释了为什么只换 VLM 或只多塞候选都不够。比较两个后端时固定候选池；比较两个前端时同时报各自 `R`、同一后端的真实 E2E 和逐条翻转。各 idea 的增益**不能相加**。

### M1｜让 View-Consensus 的合并规则能被反例检验

- **锚点：P1-1、P1-2。** `TAB-Agent/agent/tools/view_consensus.py:71`、`TAB-Agent/agent/tools/view_consensus.py:154`、`TAB-Agent/agent/tools/view_consensus.py:1163`、`TAB-Agent/agent/tools/view_consensus.py:1226`。先把遮挡检查与表面一致性分开：严格关联只用深度有效且 `|z_proj−z_obs|≤ε(z)` 的独立像素，近投影点做 z-buffer；`ε` 在 RGB-D 往返校准的开发样例上定一次。缺深度、遮挡、重叠掩码歧义记未知。每帧至少 8 个独立有效像素、归属 `ceil(0.60×n)` 票；两节点可靠对到同一 mask 计支持，可靠共视但背景计无支持，分属可靠的不同 mask 计冲突。支持率为支持帧数除以支持、无支持、冲突三类帧总数；留帧 ID，近重复位姿合成一票，未知不计入。
- **实现与保证：** 先做保守 complete-link：跨簇**每一对**都须有至少 2 个不同位姿的支持、支持率 ≥0.60、无 `cannot-link`；同帧不同掩码（预先排除重复检测）、在两个可靠视角持续分属不同 mask，或越过硬空间门控都不合并，未知边不通融。所有后续去重走同一检查。单节点满足条件，每次只在所有跨对满足时合并，因此簇内任意两节点都有合格关联证据、无硬冲突，`A–B、B–C` 不替代 `A–C`；**不保证现实中一定是同物体**。盲区严重时保留独立框，不用降门槛冒充同一证书。
- **预期与验证：** 希望同掩码下误并少 ≥25%（相对）、`R@0.5` 净增 2–4 pp；如果碎裂抵消，这条没有价值。先跑两把邻椅、单像素多点、缺深度、前/侧面只有桥帧等 CPU 反例，再共享 SAM 掩码比较简单 AABB/体素聚合、当前 MaskClustering-style VC、证书版；固定去噪和 14 席，离线盲核误并/误裂，并报告节点数、内存和 P95。不要把本地适配叫作原版 MaskClustering。成本约 2–3 个工程日；稀疏图和邻接 bitset 可省计算，严格版若只让簇更碎且不涨 `R`，保留证书用于防误并诊断，不进默认。

### M2｜保留 24 帧母池，再用有限预算补视角或补词

- **锚点：P1-2、P1-3、P1-5。** `tab_cloud/e2e_harness_eval.py:1129`、`tab_cloud/e2e_harness_eval.py:1154`、`tab_cloud/e2e_harness_eval.py:1294`、`tab_cloud/e2e_harness_eval.py:1344`、`tab_cloud/e2e_harness_eval.py:1357`、`TAB-Agent/agent/tools/view_consensus.py:347`。先固定可用的旧 24 帧 ID、分割词、掩码与候选框；在多帧过滤前 dump 候选。单帧好框不删除，降权后有机会补位。新帧、新词和重聚类产物只追加假设，不原地替换旧框；记录 `frame_id/mask_id/seg_prompt/parent_id`。同义词去重用 M1 的实例证据，不因 AABB IoU 相似删除原候选；后续补框用候选实际分割词。
- **实验与预期：** 开发配置初始保留 robust top-10 原 ID/框，最多 4 个补位。在同样的 12 个额外全分辨率 `帧×词` 槽位下，一组均匀补帧；另一组把母池框中心和边面采样投影到候选帧，按新增方位上的深度有效区域、相邻候选投影可分程度贪心选帧，避开与已选帧近重复位姿。投影只是选帧信号，不是实际表面证据；零候选时用共享粗扫的命中区间。先单独测补帧，再用相同 12 个槽位替换部分帧为 alias 检测，别把两份预算叠加。预期 top-14 `R@0.5` +4–8 pp、E2E +2–5 pp，理由是能同时找回被过滤的单帧框及补到互补表面。只保证冻结母池的候选框不丢、未截断的并集 oracle 不降，不保证 VLM 选对。
- **成本与止损：** 实现 1–2 天，SAM 精扫最多从 24 到 36 个 `帧×词`，粗扫另记。对比 `raw → top14` 与 `top14 → shortlist` 的流失；若增加候选只抬 raw oracle、top14 不涨，先修配额；若 top14 涨而最终赢输相抵，先修 M3/M7，不再加席位。

### M3｜让 VLM 比较同一 ID 在不同视角的证据，不做逐帧多数票

- **锚点：P1-4、P1-5、P0-3。** `tab_cloud/e2e_harness_eval.py:390`、`tab_cloud/e2e_harness_eval.py:522`、`tab_cloud/e2e_harness_eval.py:547`、`tab_cloud/e2e_harness_eval.py:1526`、`tab_cloud/e2e_harness_eval.py:1648`。给候选跨帧固定 ID/颜色。第一视角保留描述参照；第二视角按“新增可见候选/锚点、独立深度一致像素、未见属性面”选，要求绕候选方位至少差 25°，没有好第二视角就标缺失，不复制假装有新证据。用轮廓和不遮挡属性的原色 crop；一次联合选择，请模型返回 `ID + 支持该 ID 的 view_id/证据` 或 `not_observable`。第二帧可验证属性与关系，但不把它的左右轴当成描述的左右轴。
- **验证与预期：** 同池、同模型、同像素/token 上限，比较重复 V1、同相机高清 crop、真正互补的 V2。正确框在池且有 ≥2 个候选时，目标 `C@0.5` +8–12 pp；假设它只影响约一半查询，且其中约 60% 有正确框，约相当于全体 +2.4–3.6 pp（精修前）。之后才在**每个模型内部**做同输入对照，例如 a3b 单/双视角、plus 单/双视角；若 plus 单视角已经同样好，按实际成本选便宜配置，不把模型差归给多视角。
- **成本与风险：** 约 2 天渲染/ID 契约，主对照只用一次选 ID 调用，无新增 SAM；记录实际图片 token。若 V2 只是更清楚的同一表面、方位不满足或反转空间参照，收益可能为零或负；V2 打不过同视角 crop，则保留 crop，停掉多视角调用。

### M4｜把 Heading-Up 和空间表拆开测，先证明坐标是对的

- **锚点：P1-4、P0-3。** `tab_cloud/e2e_harness_eval.py:51`、`tab_cloud/e2e_harness_eval.py:1583`、`tab_cloud/e2e_harness_eval.py:1609`、`tab_cloud/e2e_harness_eval.py:1644`。本地未见 helper 正文，恢复实际版本后从调用契约验。若标定采用已读代码的 `T_d2w`/`T_c2d` 约定，用 `A·T_d2w·T_c2d` 得彩色相机位姿；水平前向 `u`、右向 `r=u×z_up`，图像向右用 `r·(p−cam)`，向上用 `u·(p−cam)`。验证 yaw 0/90/180、非零 RGB–depth 外参、左右镜像、近竖直/空云（明确回退），表和 BEV 共用对象 ID 与完整类名，不用 `target_cls.split()[0]` 当筛选键。
- **对照与预期：** 真实固定池，`world BEV / Heading-Up BEV` × `无表 / 有表` 四格；同一相机中心、方形画布内同一圆形范围、比例和点集，只换旋转，留相机箭头。无表给不含几何关系的等量 ID 文本；固定第一人称、分辨率、模型、thinking 关、解码与调用数。表明确 `left/right` 参照、`near/far` 距离定义；主看有方向子集的左右/序数错率和净命中，无方向作负对照。旋转本身先按 0–2 pp 全体规划，空间表若有效可能另有 1–3 pp；没有依据预支二者交互。
- **成本与止损：** helper 到齐后 1–2 天做数值测试，四组多花 VLM 不花 SAM。坐标测试不过不跑 VLM；旋转不降低方向错率就用更简单的 world BEV，表单独决定。只有四格同 query 的交互 CI 支持时才谈交互，不把“联合胜基线”叫超加性。

### M5｜地标要被绑定到关系，不能只是多给 4 个座位

- **锚点：P1-3、P1-1。** `tab_cloud/e2e_harness_eval.py:181`、`tab_cloud/e2e_harness_eval.py:1448`、`tab_cloud/e2e_harness_eval.py:1462`、`TAB-Agent/agent/tools/view_consensus.py:542`、`TAB-Agent/agent/tools/view_consensus.py:559`。将解析改为带文本 span 的 `(target_role, relation, anchor_role, frame)`；词界匹配，区分 `nearest/farthest/left_of/on`，同类参照复用同一实例池、禁止 self-match。先给每个地标角色保留不超过 3 个实体假设；在一个一致的绑定下计算带间隔的有符号值，例如 `farthest from A` 排 AABB 表面距离降序，`left of A` 看声明坐标轴上的相对左移。找不到可辨认的 A 或参照系不确定时标未知，退回稳健排序，不凭空补 `table/door`。
- **Matched-budget 对照：** 冻结同一个 raw target pool、锚点扫描（如最多 2 类×12 帧）、FP 参照、模型和调用上限。比较 `robust10`（单独量化席数）、`robust14`（`_rob_key` 全排序）、`10+4 最近地标`、`10+4 typed relation`，主对比后两者各自对 `robust14`；不要用 `--reserve_robust` 充当消融。再在**同一个且同序的 14 ID 池**做关系表开/关，只看排序以外的信息值。记录真实耗时：诊断阶段两臂都共享已计算锚点，生产里无锚点的对照不应被强算锚点成本。
- **预期、成本、止损：** 显式关系子集期望 +5–10 pp、全体约 0–2 pp（取决于覆盖率与地标找到率），重点验远/近反向、同类参照和多地标一致性。约 2–3 天，加地标分割与解析成本。至少 100 条显式关系查询后仍不胜 `robust14`，去掉地标抢席；若固定 ID 的关系表有效，只保留关系表。

### M6｜修框只修同一实例，并在没用来补全的视角验收

- **锚点：P1-3、P1-2、P1-5。** `tab_cloud/e2e_harness_eval.py:698`、`tab_cloud/e2e_harness_eval.py:788`、`tab_cloud/e2e_harness_eval.py:1705`、`TAB-Agent/agent/tools/view_consensus.py:836`、`TAB-Agent/agent/tools/view_consensus.py:887`、`TAB-Agent/agent/tools/view_consensus.py:1031`。固定已选 ID 和原框，取真实表面种子，不足就不补。用候选实际分割词找新帧 mask，要求对种子独立像素支持高于最近竞争实例；新增体素须有至少两个不在原支持帧中的已校验视角，保留原点作身份对照但不虚增新体素票数，不因票不够回退到未筛数据。用另外两帧的深度/掩码检验新增表面，支持无提升或空域/邻居冲突增加则保留原框。接地单独做：找足迹下与目标相邻的局部支撑平面，有台阶/桌面歧义就不改 `z_min`。
- **预期与验证：** 精修只能对同 ID 错尺寸的样本赚回，优先查原框 IoU 在 0.25–0.5 和刚过 0.5 的双向翻转。规划全体 +1–3 pp；以固定选 ID、同新帧缓存的原框/core/core+floor/新门控比较，报告 `0→1`、`1→0`，额外按薄腿/大平面/台阶列结果。约 2–4 天、触发时最多 8 个新 SAM 槽位（含验证），阈值由开发集一次冻结。若净收益 ≤0、或损失超过 1% 全体查询，默认关对应分支；不要拿精修前分数当已精修系统的结果。

### M7｜固定 shortlist 容量，救回被初筛丢掉的候选

- **锚点：P1-4、P1-5。** `tab_cloud/e2e_harness_eval.py:1613`、`tab_cloud/e2e_harness_eval.py:1627`、`tab_cloud/e2e_harness_eval.py:1650`。先量 `R(top14)−R(shortlist)`；在 `N>shortlist_cap` 且 top 排名无明确间隔时，保留原首选和前 `cap−1`，只把最后一席给有独立证据的池外 ID（例如在 V1 不可辨，但 V2 可确认关键属性；关系表对该 ID 有确定支持）。没有新证据保留原名单。终审只在实际 ID 集内选，等预算下不增加 tiebreak。
- **预期、实验与成本：** 同 top14、同一 Pass 1 响应、同 3/4 席与两次调用，比较原 top-k 与证据候补，有能力时另报不截断的诊断组而不列同预算。比如 250 条有 8 个 shortlist 逐出，找回并选对其中 4 个只贡献 1.6 pp，还要减掉新逐出；因此规划 0–2 pp。一天可做重放，新增算力主要是读取已有多视图证据。若逐出 <5/250，或候补造成同等/更多损失，不优先做这条。

### M8｜按失败发生的阶段救援，不把 54 条当成一种失败

- **锚点：P1-5、P1-3。** `tab_cloud/技术报告-优化实验.md:54`、`tab_cloud/e2e_harness_eval.py:1335`、`tab_cloud/e2e_harness_eval.py:1397`、`tab_cloud/e2e_harness_eval.py:1690`、`tab_cloud/e2e_harness_eval.py:1734`。先对齐原 run，再回看 `掩码→清理前/后簇→top14→shortlist→pick→core→floor→rescue`。以下旧分档仅用于确定排查次序；当前没有逐条档位，不能点名哪条一定可救。

| 排查顺序（历史报告档位） | 动作与退出标准 |
|---|---|
| 先查 A：6 条最佳候选 ≥0.5 | 回放相同 ID 的阶段轨迹；top14/shortlist 逐出用 M2/M7，选错用 M3，选对后丢框先隔离 M6。先修有明确证据的断点；A 全救且不误伤也只值 6/250 = 2.4 pp。 |
| 主攻 B：16 条最佳候选 0.25–0.5，另查非零近失 | 盲查是正确实例尺寸错、误并还是身份错。优先对“正确 ID、尺寸错”试 M6，对误并试 M1。若 54 零分确属同一基线 run，按 `paper/draft_main_conference.md:99` 的 50/158 还应补查另外 54 个 `multiple` 非零但 <0.5，别只挑零分。 |
| 后查 C/D：11 条弱候选、21 条 <0.1 | 扩帧 oracle 只做离线诊断，先区分原轨迹不可见、漏采和 SAM 漏检。新位姿确实找到好框才投入补视角；同视角有目标却始终无 mask，才在固定槽位试 alias 或局部高分辨率。两者都没抬同池上界时，停止加 VLM。 |

- **实现、预期与风险：** 将救援触发改为可线上观察的空池、候选缺可见证据或相互冲突；最多追加 6 个 `帧×词`、一次候选核验。原结果不直接覆盖：空池可接受经核验的新框；非空时仅当旧候选被新证据否定、有独立支持的新候选才替换。冻结规则后在**所有**样本上比较不救援、同预算均匀补帧、触发式补帧，记录覆盖和净翻转。例如触发率 20%、触发组净 +15 pp 才相当于全体 +3 pp；规划 0–3 pp。约一天可做归因（有 trace 才可），另 2 天做救援；盲查一批成功对照，若用同预算赢不了均匀补帧或输多于赢，关闭救援。

## 3. 实验路线图：先跑三组问题，不先重跑所有版本

**跑前冻结（P0-2、P0-3）。** 历史 250、val50/阈值调参所见场景、54/49 诊断队列只用于开发；用 `scene_id` 列出已暴露集合，新 holdout 与它场景不相交，检查 ScanRefer/Nr3D 的 ScanNet 场景重叠。前三个是开发筛选，不是可发表的终检；无法划出未看过的场景，就只报告开发/回放。各组同 query 配对，失效仍计失败。每个实验预注册一条主对比，次要比较列全并标探索性，确认性多重比较用 Holm 或预先规定层级。

**共同起跑配置（P1-1 至 P1-4）：** 这是建议的新基线，不冒充 v4.3 或 v5.2：锁 SAM3 `fp16`、`thresh=0.45`、现 VC `tau_vc=0.55/min_covis=2`、固定 24 帧清单、固定 `robust14` 排序、解析只读描述且同一缓存。第一轮关自动降阈值、自动类名替换、额外粗扫兜底、地标注入、refine/floor/rescue/verify/tiebreak，避免偷偷改处理。固定实际可用的 `qwen3.5-35b-a3b` 快照、`temp=0`、thinking 关、同提示与分辨率上限；独立的单次 FP-only 入口须实现，**当前 `--no_two_pass` 不等于 FP-only**（`tab_cloud/e2e_harness_eval.py:1673`）。对比组共享的 SAM/解析可缓存，但每组各自计应耗预算。

| 顺序 | 每组用相同查询的配置 | 样本量与晋级/止损 |
|---|---|---|
| **E1：母池有没有增长空间？**（M2，P1-2/P1-3/P1-5） | A：固定 24 帧同池 `robust10` 和 `robust14` 两个读取结果；B：`24+12`，12 帧均匀补；C：`24+12`，12 帧按新覆盖/候选分歧从轨迹补。B/C 同用预设粗扫缓存（可用 48 帧、长边 384，`thresh=0.35`）、同一个分割词、同 VC、同 14 席和受保护前 10；全分辨率 `帧×词` 上限 36，记录实际帧 ID。先 CPU 算池覆盖，过线后才跑同一 VLM。 | **220–250 条/组**，尽量覆盖 ≥80 个场景，保留 `unique` 对照，不只跑 54。主指标 C 对 B 的 top14 `R@0.5`：方向性晋级门槛 +3 pp，且 C 对 A14 至少 +6 pp；旧前 10 ID/框逐条原样保留。若 C 不胜 B，停止主动补帧，最多保留有净收益的均匀补帧；两组都不上升，停加帧，优先 M1 或查 SAM。这个 n 只够筛方向，不宣称 +3 pp 显著。 |
| **E2：第二视角是否真比高清单视角强？**（M3，P1-4/P0-3） | 冻结 E1 晋级池（若无则 A14）；一次调用的同一 `800×800` 双槽画布、头部和 ID 配色固定。A：V1+重复 V1；B：V1+同相机 crop；C：V1+互补 V2 的 crop，缺视角用显式空位。B/C 对同一组 ID 用相同的原色裁剪规则、上下文边距、标注与像素上限，只换第二槽的相机。无 BEV/表、thinking 或 shortlist，用合法同池 ID 一次决策。主对比 C vs B。 | **320–400 条/组**起步，目标 **180–220 条**固定池有达标框且有多候选；按开发 pilot 的有效比例提前定 N，覆盖方向、关系、属性题，留 `unique` 对照。晋级：该固定子集 `C@0.5` 至少 +8 pp，全队列精修前 Acc@0.5 至少 +3 pp，P95 和计费 token 都不超过 B 的 1.25×。报配对 CI；若无正方向，保留最佳同视角版本。若有信号但区间很宽，按事先锁的扩样规模重验，不凭点估计进主结果。 |
| **E3：补框是在救对的 ID，还是在弄坏它？**（M6，P1-3/P1-5） | 锁同一个初选 ID，含稀疏 ≤5 支持帧候选与稳定对照，rescue 全关。共享最多 8 个新帧、同一原候选分割词的缓存，6 帧供补全，2 帧只供新版验收。G0 原框；G1 同预算旧 core 规则、不接地；G2 G1 开启 floor；G3 同预算新身份门控、floor 关。禁止任一组另选帧、追加降阈值调用。主对比 G3 vs G0，另看 G2 vs G1。 | **220–250 条/组**，力求 **≥80 个**按稀疏/形状条件触发，纳入原来成功的查询量误伤。晋级门槛全体净 +2 pp 以上（250 条至少 +5 命中），损失 ≤1% 全体，`Acc@0.25`、mIoU 不下降；列出近阈样本救回和台阶/薄物体损失。G3 不过门槛就用原框，floor 单独净负就关。小分组只定位失效，不作独立胜出结论。 |

**后续顺序。** (1) 用 E1 的掩码离线跑 M1 三个聚类对照，先过反例，再试至少 100 条多候选 query（跨多个场景），之后决定是否做整套配对；若误并减少但 `R`/最终结果被碎裂抵消，不替换当前聚类（P1-1/P1-2）。(2) 用 E2 的冻结池做 M4 四格（约 180–250 条/组，争取 ≥100 条方向题）、M5 等 14 席和固定 ID 表（约 200–250 条/组，含 ≥100 条显式关系），都不过各自等预算基线则删模块（P1-3/P1-4）。(3) 只有逐出损失和新增视角上界确实够大，才跑 M7/M8（约 200–250 条/组，按推理前可观测信号纳入、力求 ≥60 个实际触发；触发太少就按全体收益上界止损）。每次验完，在开发集对晋级组件做一次合并回归，重新测配对 `+/−`、@0.25、mIoU、`multiple` 与成本；不能叠加各单项涨点。

**最后只锁一版跑独立 holdout 和同配 TAB（P0-1、P0-3）。** 用场景级 paired bootstrap 给差值 95% CI（同一场景所有 query 成组重采），另报逐条赢/输；历史 exact McNemar 仅在实际同对手的配对数据上复算，不对论文单个汇总数做配对。样本量以开发集估计的配对不一致率 `d`、目标净差 `δ` 为准：独立 query 粗算 `n≈(1.96+0.84)^2 d/δ²`（双侧 5%、80% power），再按场景方差膨胀。若 `d=0.20`、目标 +6 pp，取 **550–700 条/组**；+5 pp 约 750–950，+4 pp 约 1,200–1,500（示例 design effect 1.2–1.5）。先锁 N，别边看 p 值边加样本。TAB 尽量同数据、SAM3、VLM、标定和评分；另保留原 TAB 策略/预算，报告两者 cold/warm P50/P95、分割帧、请求、图像/文本/thinking tokens、重试和 GPU/主机配置，不以人为压低 TAB 的预算换胜利。

**什么才叫超过 TAB？** 历史 250 如能严格回放，97→114 至少需 **+17 净中**才越过 45.2% 点值；开发目标留余量：**≥120/250（48.0%）@0.5、≥178/250（71.2%）@0.25、mIoU ≥0.4213、`multiple` ≥67/158**。这是对历史参考的目标，不是显著性。定版另须在未见 holdout 上胜同配 TAB（Acc@0.5 差值 95% CI 下界 >0，`multiple` 同向，@0.25 与 mIoU 不低于预注册非劣界，例如 −2 pp、−0.01）。只有拿到同协议官方逐条结果或能核验官方配置/输入并复跑，才可进一步对原版做相应声明；否则写“胜同配本地 TAB”，不把两种结论混用。

**Nr3D 排在 ScanRefer 冻结之后（P0-3）。** 先对齐实例匹配协议并恢复缺场景；`TAB-Agent/result_nr3d.py` 仅见 `INVENTORY.md:993`，不能用 ScanRefer IoU 当实例 ID。若只能拿到 210，跑同 210 的 TAB 配对，列出未覆盖 40 条的场景和难度，限定结论；不称胜 68.0%。若完整 250 与参考协议一致，目标至少 175/250（70.0%）、同配置信区间支持提升，并分别报 `hard/dep`。现有 122/210 即使其余 40 全对也仅 162/250；若新增 40 条做对 28 条，原 210 条需净多对 **25 条**才能到目标，不值得只为补分母花算力。跨库不再回调阈值。

## 4. 不再投入的方向

- **不在 val50 或同一 250 上调完又报胜。** val50 只做 smoke test；旧网格只留敏感性附录。拿场景隔离 holdout 替换反复扫阈值（P0-3；`00_项目总览与文件导航.md:24`、`paper/draft_main_conference.md:108`）。
- **不把 GT-controlled、最佳候选或两路并集当 E2E。** 这些只回答“候选提供后会怎样”，不是可选到的成绩；不以其 p 值或旧版速度替代默认系统（P0-1、P0-2；`tab_cloud/技术报告-优化实验.md:155`、`tab_cloud/e2e_harness_eval.py:1483`、`paper/draft_main_conference.md:153`）。
- **不复刻八帧硬投票、无差别上旗舰、扩大每帧 top-k 就交给 VLM。** 旧试验未稳定救回；多图共享错误不是独立票。只投资同 ID 的互补证据和等输入的模型对照（P1-4、P1-5；`tab_cloud/技术报告-优化实验.md:98`、`tab_cloud/e2e_harness_eval.py:547`）。
- **不再做全量掩码生长、盲目接地、无门控改框。** 旧单轴修框上界小，生长基本没赢。只在同 ID、有新观测和独立验证时改框；不要连改采帧、清理、补全再猜哪项起效（P1-2、P1-3、P1-5；`tab_cloud/技术报告-优化实验.md:95`、`tab_cloud/技术报告-优化实验.md:102`、`TAB-Agent/agent/tools/view_consensus.py:1031`）。
- **不继续做裸框双路径对称仲裁，也不把其负结果当作证伪全部地标/关系。** 保留历史混合作为对照，主预算给独立 E2E；关系只做 M5 的同预算对照。不优先加预计算 3D 实例模型，除非离线证据表明传感覆盖/SAM 是瓶颈，并把改变输入假设的结果另表（P1-1、P1-3、P1-5；`paper/draft_main_conference.md:148`、`tab_cloud/技术报告-优化实验.md:105`、`DSH_HANDOFF.md:58`）。

## 5. 如果只改三件事：按投入产出排

| 优先级 | 做什么 | 做成的标准 |
|---|---|---|
| **1｜花两天建立可信对照和逐条账本**（P0-1/P0-2/P0-3；`tab_cloud/e2e_harness_eval.py:1844`、`tab_cloud/e2e_harness_eval.py:1932`） | 先恢复已有记录并隔离预测与 GT，所有阶段可复盘。它不直接涨点，但能决定下一个 GPU 小时该花在哪。 | 已归档主表行能用 CPU 从原框重算，计划键恰一行，错误不丢分母；改版本/描述时续跑必拒绝；精度边界、无 GT 推理测试通过。缺证据的行不用于胜出结论。 |
| **2｜保住并扩大真实候选池**（P1-2/P1-3/P1-5；`tab_cloud/e2e_harness_eval.py:1154`、`tab_cloud/e2e_harness_eval.py:1294`） | 做 M2；只有误并有明确损失且 M1 在同掩码对照过线才换聚类。 | 原前 10 的 ID/框逐条不变；开发全体 top14 `R@0.5` 目标 **≥60%，且较冻结 24 帧 A14 至少 +6 pp**，绝对精扫预算 ≤36 `帧×词`；固定后端不能出现涨 oracle、掉实际 Acc 的回归。 |
| **3｜把可用框变成正确 ID，再冻结独立 E2E**（P1-4/P1-5/P0-3；`tab_cloud/e2e_harness_eval.py:1526`、`tab_cloud/e2e_harness_eval.py:1613`、`tab_cloud/e2e_harness_eval.py:1701`） | 优先 M3 同 ID 多视角；按 `shortlist` 流失才做 M7，M6 不过关默认无精修。 | 同一真实候选池 `C@0.5` 目标 **≥80%**，并胜过等预算的单视角高清对照；最终不是只赢一条，按第 3 节的历史分数线、独立 holdout、同配 TAB 配对 CI 和成本账本验收。 |

如果在公平预算下只证明了速度–精度权衡，或只有依附 TAB 的几何补全有效，就把论文定位为对应的可复现贡献。**自己的方法是可独立运行、可用同预算实验推翻的实例关联与视角选择规则，不是给不同版本的最佳数字起一个新名字。**
