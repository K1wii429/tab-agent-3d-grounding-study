# TAB 单基准（ScanRefer 250 条）云端评测手册 — 4090D + 量化 32B

> 本套件位置：笔记本 `D:\tab_cloud\`。租好实例后整个文件夹上传，照抄下面命令即可。
> 所有 Windows 坑（字体/编码/缓存/依赖）已在补丁里修好，Linux 上直接能用。

## 〇、租什么实例

| 项 | 选择 |
|---|---|
| GPU | **RTX 4090 或 4090D（24GB）**，计费方式选**按量计费**（不要竞价，2.5 天不能被抢占） |
| 镜像 | PyTorch 2.x + CUDA 12.x + Python 3.10+ 的官方镜像 |
| 数据盘 | ≥50GB（默认就有，够用） |
| 地区 | 有货的都行；先 `无卡模式开机` 装环境（约 ¥0.1/时），装完再转 GPU |

## 一、上传套件

笔记本 PowerShell（AutoDL 会给你 ssh 命令，改一下路径）：

```powershell
scp -r -P <端口> D:\tab_cloud root@<主机>.autodl.com:/root/autodl-tmp/tab_cloud
```

（或用 AutoDL 网盘中转：把 tab_cloud 压缩成 zip 上传网盘，实例内 `unzip` 到 `/root/autodl-tmp/tab_cloud`）

## 二、装环境（实例内，无卡模式即可，20–40 分钟）

```bash
cd /root/autodl-tmp/tab_cloud
bash setup_env.sh 2>&1 | tee setup.log
```

装的东西：TAB-Agent 代码（自动打补丁）→ TAB 依赖（Linux 上自动装 CUDA 版 torch）→ vLLM 独立 venv → Qwen3-VL-32B-Instruct-AWQ 量化权重（~18GB）→ SAM3 权重（~3.4GB）。

## 三、下数据（评测标注 + ~100 个场景，约 8–12GB）

```bash
cd /root/autodl-tmp/tab_cloud
python download_annotations.py
python download_scenes.py 2>&1 | tee scenes.log
```

原理：标注 JSON 只有几 MB；250 条查询落在 ScanNet val 约 100 个场景，脚本用 HTTP Range 从作者的两个大 zip（99GB/10.4GB）里**只抽这些场景**（笔记本单例验证过的同款方案），断点续传。

## 四、启动 vLLM 服务（转 GPU 模式后）

```bash
# 无卡模式先关机，再正常 GPU 开机（按量计费从此刻开始）
tmux new -s vllm 'bash /root/autodl-tmp/tab_cloud/run_vllm.sh'
```

等 2–5 分钟到日志出现 `Uvicorn running on http://127.0.0.1:8000`。验证：

```bash
curl http://127.0.0.1:8000/v1/models
```

显存预期：vLLM 占 ~17GB（0.70×24），留给 SAM3 约 5–6GB，合计 ~22/24GB。

## 五、先冒烟 3 条，再放全量

```bash
# 冒烟（约 40-60 分钟）
tmux new -s bench 'bash /root/autodl-tmp/tab_cloud/run_benchmark_launch.sh --limit 3'

# 看进度（随时，任意设备）
tmux attach -t bench        # Ctrl+B 再按 D 退出，不影响运行
tail -20 /root/autodl-tmp/results/eval_*.log
```

3 条都出 `res_q00X.json`（iou 正常、无 OOM）→ 杀掉 bench 窗口，跑全量：

```bash
tmux new -s bench 'bash /root/autodl-tmp/tab_cloud/run_benchmark_launch.sh'
```

**断点续跑**：已完成的条目自动跳过（认 `res_qXXX.json`），中断/重启后直接重跑同一条命令。

## 六、跑完收尾

```bash
python /root/autodl-tmp/tab_cloud/summarize_results.py    # 生成 汇总.md + summary.json
```

1. **AutoDL 控制台点"关机"**（停 GPU 计费，数据保留）
2. 结果拷回笔记本（结果很小，~几 MB）：

```powershell
scp -r -P <端口> root@<主机>.autodl.com:/root/autodl-tmp/results D:\tab_cloud\results
```

3. 汇报用：`D:\tab_cloud\results\汇总.md`（acc@0.25 / acc@0.5 / mean IoU / 失败数），和论文表格对数字。

## 七、GPU 提速要点（已内置，无需操作）

| 提速手段 | 位置 | 预期收益 |
|---|---|---|
| **SAM3 粗筛批前向**（8 帧/次，`TAB_SAM_BATCH=8`） | grounding 补丁 | 粗筛 2–3×，总时长 **-25–40%** |
| **vLLM prefix caching**（agent 每步重发历史，前缀命中免重算） | run_vllm.sh | 循环步延迟 -30–50% |
| **CUDA expandable_segments**（抑制共卡显存碎片） | launch 脚本 | 稳定性↑，OOM 概率↓ |
| 失败自动回退：批前向 OOM/异常 → 自动降逐帧 | grounding 补丁 | 保证不因提速丢正确性 |

预期效果：单条 ~12–20 min → **~8–13 min**，250 条 **~40–55h（约 2 天）**。

**进阶（可选，冒烟后再决定）**：如果冒烟时 `nvidia-smi` 显示显存余量 >5GB，可以开第二个 worker 跑后半段（两个 worker 错开 CPU/GPU 阶段，吞吐再 +30–50%）：

```bash
# worker2 用独立缓存目录避免写冲突
tmux new -s bench2 'TAB_MASK_CACHE_DIR=/root/autodl-tmp/mask_cache2 \
  bash /root/autodl-tmp/tab_cloud/run_benchmark_launch.sh --start 125'
```

## 八、OOM 应急（按顺序试）

| 症状 | 对策 |
|---|---|
| vLLM 启动就 OOM | run_vllm.sh 里 `--gpu-memory-utilization 0.65 --max-model-len 4096` |
| 评测中途 CUDA OOM（SAM3 段） | `export TAB_SAM_BATCH=4`（再不行 1）＋ `export TAB_COARSE_RES=640` |
| 系统内存爆 | `export TAB_NUM_THREADS=8` |
| vLLM 被多图撑爆 | launch 脚本已强制逐帧多图；还爆就把 run_vllm.sh 的 `--limit-mm-per-prompt` 降到 `{"image": 32, "video": 0}` |

## 九、预期时间与费用（单基准，含 GPU 提速）

| 阶段 | 耗时 | 费用 |
|---|---|---|
| 装环境（无卡模式） | 20–40 min | ~¥1 |
| 下数据 | 30–60 min | GPU 计费后 ~¥2 |
| 冒烟 3 条 | ~40 min | ~¥2 |
| **全量 250 条** | **~40–55h（约 2 天）** | **¥120–200** |
| 合计 | ~2 天 | **~¥130–210**（3090 约 ¥90–140，多花半天） |

单条日志里会打印 `ETA x.x h`，随时知道还剩多久。

## 十、汇报口径（背下来）

> 在租用的 RTX 4090D 上完成了 TAB 在 ScanRefer 主基准 250 条查询的全量评测：VLM 采用 Qwen3-VL-32B-Instruct 的 int4 量化版本地部署（vLLM），SAM3 与多视重建在 GPU/CPU 本地运行，acc@0.25 = __%，acc@0.5 = __%（论文 bf16 原版为 __%），量化带来的差距约为 __ 个点。此前在无独显笔记本上还完成了云端 API 版（qwen3-vl-plus）的官方单例复现（IoU 0.74），两种部署方式的对比完整呈现了"权重替换 + 量化"两级近似的代价。

## 十一、本套件文件清单

| 文件 | 作用 |
|---|---|
| `setup_env.sh` | 一键环境（代码+补丁+依赖+vLLM+权重） |
| `run_vllm.sh` | vLLM 服务启动（24GB 共卡参数） |
| `download_annotations.py` | 拉评测标注 JSON |
| `download_scenes.py` | Range 按需批量抽场景（断点续传） |
| `run_benchmark.py` | 250 条评测驱动（逐条保存、自动续跑、失败不中断） |
| `run_benchmark_launch.sh` | 环境变量 + tmux 启动入口 |
| `summarize_results.py` | 汇总 acc@0.25/0.5 → 汇总.md |
| `patches/` | 笔记本上验证过的三个补丁（client/grounding/sub_tools） |
| `results/` | （笔记本侧）云端结果拷回来放这里 |
