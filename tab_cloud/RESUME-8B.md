# TAB 云端复现 · 停机状态与续跑指南

> 停机时间：2025-10-28 16:10 前后 | 累计花费 ≈ ¥55 | 实例：AutoDL 4090D (24GB)
> SSH: `ssh -p 41456 root@connect.cqa1.seetacloud.com`（关机后端口可能变化，以控制台为准）

## 数据盘现状（关机后全部保留，50GB 已用 ~46GB）

| 路径 | 内容 |
|---|---|
| `/root/autodl-tmp/models/qwen3-vl-8b-awq` | **8B int4 (7.5GB, 校验通过)** ← 最终方案 |
| `/root/autodl-tmp/models/sam3` | SAM3 fp16 (3.4GB) |
| `/root/autodl-tmp/models/qwen3-vl-30b-awq` | 30B int4 (17.3GB, 校验通过) — 备用，可删可留 |
| `/root/autodl-tmp/tab-agent` | TAB 代码（client.py/loop.py/grounding.py 已打全部补丁） |
| `/root/autodl-tmp/tab_cloud/` | 全部运行脚本 + patches/ + 诊断脚本 |
| `/root/autodl-tmp/scannet-frames/` + `scannet-dataset/` | 115 场景数据（完整） |
| `/root/autodl-tmp/vllm-env` | vLLM 0.11.0 + torch 2.8.0+cu126（12.4 驱动可用） |
| `/root/autodl-tmp/mask_cache/` | SAM 粗筛缓存（white towel 128 条已清毒，其余干净） |
| `/root/autodl-tmp/results/` | 评测日志（若干失败 smoke，无有效结果） |

## 续跑三步（开机后 SSH 进去）

```bash
# 1. 起 vLLM (8B, util 0.55, ctx 8192)
tmux new -s vllm 'bash /root/autodl-tmp/tab_cloud/run_vllm.sh > /root/autodl-tmp/vllm.log 2>&1'
# 等 ~2 分钟，确认: curl -s http://127.0.0.1:8000/v1/models

# 2. 清 smoke 残留
rm -f /root/autodl-tmp/results/res_q*.json /root/autodl-tmp/results/results.jsonl

# 3. 全量 250 条（可先 --limit 5 验证）
tmux new -s bench 'bash /root/autodl-tmp/tab_cloud/run_benchmark_launch.sh'
# 看进度: tail -f 最新 /root/autodl-tmp/results/eval_*.log；断线后 tmux attach -t bench
```

跑完：`python /root/autodl-tmp/tab_cloud/summarize_results.py` → 拉 results 回本地 → **记得 shutdown 关机**。

## 最终方案参数（已端到端验证）

- vLLM 0.11.0 + **Qwen3-VL-8B-Instruct-AWQ-4bit**（compressed-tensors int4）
  `--gpu-memory-utilization 0.55 --max-model-len 8192 --kv-cache-dtype fp8 --enable-prefix-caching`
  （8B 只占 13.2GB，SAM3 fp16 4.4GB 共存无压力，KV 4.96GB）
- SAM3 fp16 **GPU** 批前向（TAB_SAM_BATCH=8, TAB_COARSE_RES=0 原图粗筛）
- client.py 自愈：max_tokens 精确收缩 + input 超限裁剪历史（已部署）
- 预期：~12 分钟/条 × 250 ≈ 50-60h ≈ ¥160

## 关键教训（下次直接绕开）

1. **不要用 gitee LFS 下大模型**（连接假死、双份存储撑爆盘）→ 用 hf-mirror + aria2 16 线程，8B 只要 20 分钟。
2. **容器 cgroup 限 18 核**（nproc 显示 256 是宿主机）→ CPU 侧 SAM3 天花板 ~6.4 帧/分，多进程无用；24GB 卡上 30B+CPU池 ≈ ¥720 不划算。
3. **SAM3 量化上卡两条路都死了**：bnb 8bit（stride 崩）+ torchao int8（全 0 检出，毒缓存事故根源）→ SAM3 只能 fp16。
4. **显存共存账本**：vLLM 权重 18.1GB(30B)/7.1GB(8B) + oh + KV + SAM3 4.4GB，30B 差 200-400MiB 放不下，8B 余 10GB。
5. **改了 SAM 输出后必须清 mask_cache**（键只含 帧/类/阈值，不含模型版本），否则旧结果污染新 run。
6. 32B 链路当时也已全通（IoU 0.7397 单例），若未来上 48GB 卡可用同套脚本直接换 model_dir。

## 备用：恢复 30B（质量优先，需你扩容/双实例）

30B 权重完好（17.3GB 已校验），`run_vllm.sh` 改回 MODEL_DIR=qwen3-vl-30b-awq + util 0.85 + ctx 7680，
launch 改 `--device cpu TAB_SAM_WORKERS=3`（CPU 池模式），≈ ¥720。不建议，除非显存升级。
