# TAB-Agent API 复现操作手册（百炼 DashScope + 无独显 CPU）— 实测修订版

**结论**：可以复现。作者的 `agent/client.py` 本身预留了 `mode = "api"` 分支（原版直接抛 `Not support API now`），整个 agent 对 VLM 的唯一接口是 `Client.response(messages)`，主循环 `loop.py` 的设备迁移代码已兼容非本地模式——**只需替换 client.py 一个文件，其余零改动**。已核对源码确认：所有 VLM 调用（query_parse / vlm_filter / vlm_score / vlm_identify_id / vlm_frame_expansion 的视频输入 / ReAct 主循环）都汇聚到 `client.response()`。

**架构**：VLM 推理决策 → 百炼 API；SAM3 文本概念分割 + open3d 点云 → 本地 CPU。

## ⚠️ 实测后确定的差异点（记录/汇报务必注明）

1. **VLM 用 `qwen3-vl-plus` 而非论文的 Qwen3-VL-32B-Instruct**：实测百炼 /models 列表不含开源 32B（账号 VL 模型只有 qwen3-vl-plus / qwen-vl-ocr），商用增强版权重与论文不同 → 属近似复现。
2. **数据按需抽取**：官方 HF 数据 zip 是 99GB + 10.4GB，磁盘装不下；用 HTTP Range 只抽单场景 scene0050_00（901 文件：300 jpg + 300 png + 301 txt）。
3. **SAM3 走 ModelScope 镜像** `facebook/sam3`（HF 上是 gated 仓库需登录申请；镜像校验值精确匹配）。
4. **masks_filter 补丁**（agent/tools/grounding.py）：CPU 粗筛 300 帧太慢（实测 24–50s/帧且会因内存吃紧/降频恶化），加了 (a) 640px 降采样筛选（结果仍记原始路径，后续阶段用原图）；(b) 持久缓存 D:\tab_data\mask_cache（每帧落盘，可断点续跑）；(c) torch.set_num_threads(8)。
5. requirements.txt 漏了 scipy，需补装。
6. Windows GBK 控制台打不出 ✅ emoji，运行前设 `$env:PYTHONIOENCODING="utf-8"`。

## 数据与目录（全部在 D 盘）

- 权重：`D:\tab_data\sam3`（model.safetensors 3.44GB + 配置，来自 ModelScope）
- 数据：`D:\tab_data\scannet-frames\scene0050_00`、`D:\tab_data\scannet-dataset\scene0050_00`
- 运行时工作区：`D:\tab_workspace`
- 粗筛缓存：`D:\tab_data\mask_cache`

## 一、环境安装

```powershell
git clone https://github.com/WHB139426/TAB-Agent.git
winget install -e --id Python.Python.3.12   # 3.13 没有 torch 2.4.1 轮子
py -3.12 -m venv C:\Users\K1wii\Work\tabenv
C:\Users\K1wii\Work\tabenv\Scripts\pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
C:\Users\K1wii\Work\tabenv\Scripts\pip install -r TAB-Agent\requirements.txt
C:\Users\K1wii\Work\tabenv\Scripts\pip install scipy -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 二、下载脚本（本目录）

- `download_sam3_modelscope.py` → D:\tab_data\sam3（断点续传）
- `download_data.py` → 从 HF zip 按 HTTP Range 抽取 scene0050_00 → D:\tab_data

## 三、运行

```powershell
cd C:\Users\K1wii\Work\TAB-Agent
$env:DASHSCOPE_API_KEY = "sk-..."
$env:TAB_API_MAX_TOKENS = "8192"
$env:PYTHONIOENCODING = "utf-8"
& C:\Users\K1wii\Work\tabenv\Scripts\python.exe -u main.py --device cpu `
  --client_id api:qwen3-vl-plus --sam_path D:\tab_data\sam3 `
  --scannet_video_path D:\tab_data\scannet-frames `
  --scannet_info_path D:\tab_data\scannet-dataset --cache_dir D:\tab_workspace
```

结果：`D:\tab_workspace\res.json`（gt/pred bbox + 3D IoU）、过程轨迹 `chat_history.json`、可视化图在各子目录。

## 四、预期问题与对策（均已在适配器/补丁里内置）

| 问题 | 对策 |
|---|---|
| video 帧列表被端点拒绝 | client.py 自动降级为逐帧多图重试（实测 qwen3-vl-plus 原生支持，未触发） |
| 429 限流 | 指数退避重试 |
| max_tokens 超限 | 自动减半重试 |
| top_k 不被接受 | 自动去掉重试（实测 qwen3-vl-plus 接受 top_k） |
| 思考段混进输出 | 自动剥离 `ampion` `<think>...</think>` 段 |
| 中断/崩溃 | 粗筛缓存逐帧落盘，重启自动跳过已算帧 |

## 五、成本与保真度

- API 端点是不同推理栈 → 结果与论文 bf16 有小幅偏差，属**近似复现**；单例 IoU + 端到端轨迹足够汇报。
- 汇报口径：**"VLM 用百炼 API（qwen3-vl-plus）替代本地部署的 32B 权重，SAM3 与几何部分本地 CPU 复现，粗筛阶段降采样 + 缓存优化"**——体现读懂了架构分层。

## 六、跑通后汇报怎么说

把汇报稿里"下一步"升级为已做的事：本周实现了 TAB 的 API 版复现（官方预留的 api 接缝 + 自写 DashScope 适配器），在无独显机器上跑通了官方单例端到端流程。这就是"从读论文到改代码"的实质产出。
