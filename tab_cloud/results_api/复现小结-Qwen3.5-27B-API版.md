# TAB-Agent 复现小结（Qwen3.5-27B API 版，免费 1M token 额度内）

日期：2026-11-02　实例：AutoDL RTX 4090 24G（已关机）

## 一、本次配置（与论文原方案的差异）

| 环节 | 论文/原方案 | 本次 |
|---|---|---|
| 视觉语言模型 | Qwen3-VL 本地部署（bf16） | **百炼 qwen3.5-27b（API，原生视觉语言 Dense 模型）** |
| 思考模式 | — | **关闭**（`enable_thinking=false`；开启时单次输出 1382 token/26s，关闭后 3 token/1.2s） |
| 送图分辨率 | 原图 1296×968 | 客户端缩到长边 640（约 302 token/帧；原图 1202 token/帧） |
| SAM3 | fp16 | **fp16 GPU**（与 fp32 掩码 IoU 0.9992/0.9998，等价） |
| 计算设备 | 4090D 24G | 4090 24G；VLM 上云后显存只需 SAM3 ≈ 2.5GB |
| 评测数据 | ScanRefer val 250 条（refined 子集） | 同 |

## 二、结果（2 条，全部 status=ok）

| # | scene | 目标 | 描述要点 | IoU | 耗时 |
|---|---|---|---|---|---|
| q000 | scene0527_00 | towel（multiple） | 三条并排毛巾中靠门的最右一条白毛巾 | **0.5021** | 876 s |
| q001 | scene0606_00 | chair（multiple） | 最左桌子以西、深棕色四腿、最靠玻璃门的椅子 | **0.6107** | 674 s |

- 平均 IoU **0.5564**；acc@0.25 = **2/2**；acc@0.5 = **2/2**
- 样本量极小（2 条），**不足以与论文数值做统计比较**，只用于验证"API 版链路能跑通且输出合理"

## 三、Token 账本（实测，非推算）

| 项目 | 数值 |
|---|---|
| 总调用次数 | 547 次 |
| 输入 token | 848,185 |
| 输出 token | 9,429 |
| **合计** | **857,614（占 1M 免费额度 85.8%，剩余约 14.2 万）** |
| q000 | 286 次调用，465,126 in + 5,028 out ≈ **47.0 万** |
| q001 | 261 次调用，383,059 in + 4,401 out ≈ **38.7 万** |
| 单帧类调用（≤3000 tok，滤波/打分/识别） | 486 次，合计 487,303 in |
| 片段类调用（>3000 tok，frame_expansion 参考视频片段） | 61 次，合计 360,882 in（占总输入 **42.5%**） |
| 单次输入最大 | 9,235 token |

**结论：单条查询 ≈ 38–47 万 token（均值 ~43 万）→ 1M 免费额度只够 2 条完整查询。**

## 四、成本

| 项目 | 金额 |
|---|---|
| API（免费额度内） | **¥0**（用掉 85.8 万 / 100 万 token） |
| GPU（4090 × 约 46 分钟） | ≈ **¥2.2** |
| 合计 | ≈ **¥2.2** |

## 五、全量 250 条的预估（按实测单价外推，不含优化）

| 项目 | 估算 |
|---|---|
| Token | 250 × 43 万 ≈ **1.07 亿 token**（输入约 1.06 亿 / 输出约 110 万） |
| API 费用（$0.3/M in，$2.4/M out） | ≈ $34 ≈ **¥235** |
| GPU（单进程串行，250 × ~13 min ≈ 54 h） | ≈ **¥156** |
| 合计 | ≈ **¥390**；若 4 进程并行，GPU 可压到 14–16h ≈ ¥45，总计 ≈ **¥280** |

**省钱方向（需在报告里披露为"偏离原设置"）**
1. 送图长边降到 448（142 token/帧，约为 640 的 47%）→ API 费用近乎腰斩，约 ¥120；
2. frame_expansion 是最大成本项（占输入 42.5%），但它由 pipeline 决定，改它会改变方法本身，不建议；
3. SAM 掩码缓存（`TAB_MASK_CACHE_DIR`）跨条复用已生效，可省 GPU 时间但不省 token。

## 六、本次踩坑与验证记录

1. **百炼账号欠费**会以 `Arrearage` 拒绝所有模型（含 qwen-plus），与 key/模型名无关；充值后立即恢复。
2. **图像 token 与分辨率强相关**：1296×968 → 1202 token；640×480 → 302；448×336 → 142。`max_pixels`/`min_pixels`/`vl_high_resolution_images` 在 compatible-mode 下**无效**，只能客户端预缩放。
3. **qwen3.5 默认开思考**：不开 `enable_thinking=false` 时单次输出可达 1382 token、耗时 26s。
4. **transformers 5.4 的 Sam3 文本 prompt 批前向有 bug**（`shape '[8,32,8,32]' is invalid`），必须 `TAB_SAM_BATCH=1` 串行；单帧 fp16 在 4090 上 104 ms/帧，每条 ~400 帧 ≈ 42 s。
5. 新实例系统盘是全新的，需要重建：`transformers==5.4.0`、`open3d`、`qwen_vl_utils`、`numpy==1.26.4`、`apt libegl1 libgl1`、**用系统 libstdc++ 覆盖 conda 版**（否则 open3d 报 `GLIBCXX_3.4.30 not found`）。数据盘拷贝把旧 30B 模型（18G）也带过来了，已删除腾出空间。

## 七、当前可复用的资产

- 数据盘（关机保留）：`/root/autodl-tmp/{tab-agent, tab_cloud, models/sam3, models/qwen3-vl-8b-awq, scannet-frames(117场景), scannet-dataset, mask_cache, vllm-env(已装好 transform+open3d)}`
- 一键启动：`bash /root/autodl-tmp/tab_cloud/run_api.sh --limit N`
- 额度守门：`bash /root/autodl-tmp/tab_cloud/token_guard.sh 995000`
- API key：`/root/tab_api_key`（chmod 600）

**注意：实例若"释放"后重新克隆数据盘到新机器，系统盘（apt 库、libstdc++ 替换、conda base）不会跟过去，需重跑 `fix_env.sh` + apt 那两步。**
