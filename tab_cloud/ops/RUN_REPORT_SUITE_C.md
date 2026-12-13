# RUN_REPORT_SUITE_C

- 对应工单：RUN_TICKET_VALIDATION.md（顶会三套件验证）第 5 节 Suite C
- 方案规格：TOP_VENUE_VALIDATION_PLAN.md §3（跨数据集 Nr3D 零调参双口径验证）
- AutoDL 实例与 GPU：RTX 3090 24GB（24576 MiB，free 24135 MiB）/ 端口 19904 / host connect.nmb2.seetacloud.com
- 运行说明：初始阶段 0 与首轮 `STEP=prep` 阻塞止损由运维 Agent 执行；用户于 01:58 授权研发 Agent 接管通宵补齐 18 场景数据、冒烟门禁、全量 250 条 E2E-Frozen、双口径审计、产物拉回与关机验证（未触碰任何 10 个核心锁定文件，未执行 `git commit` / `git push`，未记录任何密码或 `/root/relay_key` 内容）。

## 总体结论：**Suite C 完整 250 条 `E2E-Frozen` 与双口径审计全部完成、无损拉回本地并已关机停费**

| 阶段 | 状态 |
|---|---|
| 阶段 0（预检 / 10 文件 MD5 / 33 项单测） | ✅ **全部通过**（32 PASS + 1 SKIP） |
| 数据准备修复与本地补齐 18 场景 | ✅ **完成**（升级 `download_scenes_bulk.py` v3 并本地并发拉取打包上传，MD5 100% 校验通过） |
| 阶段 1 `STEP=prep`（99 场景 / 250 条真值） | ✅ **完成**（`scannet-dataset=133`、`scannet-frames=133`，`nr3d_250_with_gt.json` 输出 250/250，缺失场景=0） |
| 阶段 1 冒烟 `STEP=e2e`（8 条 `idx=0..7`） | ✅ **通过门禁**（8/8 `ok`，8/8 有效 6-float 框与非零簇，均值 127.44 s/q，零报错） |
| 阶段 2 全量 `E2E-Frozen`（250 条） | ✅ **全部完成**（250/250，`ok=249` + `no_clusters=1`，`dup=0`，`miss=0`，均值 84.6 s/q） |
| 阶段 2 双口径审计（`ReferIt3D-Mesh-ID` + `IoU`） | ✅ **完成**（全 99 场景网格完整对齐 `TAB-Official` Nr3D 250/250） |
| 阶段 2 匹配基准 `STEP=base`（`TAB-Base Nr3D`） | ⏸ **待定**（单次预计 30+ 小时，未在通宵窗口启动） |

---

## 阶段 0：预检、MD5 与 33 项单测（全部通过）

- 10 个核心脚本 MD5：本地 = 远端 = 工单最新预期，10/10 全部一致。
- 33 项远端单测：32 PASS + 1 SKIP（Test 2 本地数据缺省跳过），退出码 0。

---

## 数据瓶颈排查与本地补齐（01:53 ~ 02:29）

### 首轮 `STEP=prep` 阻塞根因
1. 原 `download_scenes_bulk.py` v2 固定使用 64 MB 连续 Range 拉取与单线程 45s 读超时；缺失 18 场景在 `scannet-dataset.zip` 中分散存放，单场景仅约 15 MB 却触发 64 MB 盲目过拉，同时云端到 `hf-mirror.com` 单长连接被限速到 13.6–40 KB/s。
2. 远程整包实际体积为 `scannet-dataset.zip` 10.43 GB + `scannet-frames.zip` 99.13 GB（合计 ~110 GB），而缺失 18 场景真实需求仅约 1.32 GB 解压数据。

### 修复与补齐记录
- 升级 [download_scenes_bulk.py](file:///d:/HuaweiMoveData/Users/K1wii/Desktop/work%20for%20antigravity/TAB-3D-Grounding-Project/tab_cloud/download_scenes_bulk.py) 至 v3（MD5 `412b0383a11ba1edca1dd5349cd35116`，严格 LF 换行）：按缺失条目 `header_offset` 精准合并（`max_chunk<=6MB`、`max_gap<=256KB`），支持 `--scenes` 显式指定与多线程并发短块拉取（单请求 <=4 MB，失败自动重建 Session 退避重连），并通过本地合成 HTTP Range 单元测试（`SYNTHETIC_TEST_PASSED`）。
- 本地 6 线程从 `hf-mirror.com` 拉取缺失 18 场景（零 GPU 费用）：
  - `scannet-dataset.zip`：90 文件（压缩 104.0 MB / 解压 200.8 MB），耗时 18.7s（5.33 MB/s，HTTP 总拉取 105.22 MB）
  - `scannet-frames.zip`：16,218 文件含 5,400 张 `.jpg`（压缩 1,118.0 MB / 解压 1,124.7 MB），耗时 319.9s（3.34 MB/s，HTTP 总拉取 1,257.36 MB）
- 全部 18 场景校验无 `.part` 残留且 JSON/`axisAlignment =` 合法后，打包为 `nr3d_missing_18_scenes.tar`（1.355 GB，16,346 条目，MD5 `3e6a367554a6cd646de5d953bad79690`）上传至 AutoDL，远端 MD5 校验 100% 一致。
- 解压后校验：`scannet-dataset=133`、`scannet-frames=133`，`/root/autodl-tmp` 剩余 24 GB；重跑 `STEP=prep AUTO_SHUTDOWN=0` 仅用 1 分 37 秒完成 99 场景完整校验（`待下载 0`），生成 `nr3d_250_with_gt.json`（`250/250 条，缺失场景=0`）。

---

## 阶段 1：8 条独立冒烟门禁（全部通过）

- 启动命令：`STEP=e2e ONLY_IDX=0,1,2,3,4,5,6,7 AUTO_SHUTDOWN=0`（输出隔离至 `smoke_e2e.jsonl`）
- 校验结果：`n=8`（`idx=0..7`，包含新补齐场景 `scene0351_00`、`scene0598_00`），`status={'ok': 8}`，8/8 有效 6-float `pred_bbox`，8/8 非零簇，均值耗时 **127.44 s/q**（<= 150 s/q 门槛），零 Traceback / OOM / 鉴权报错 → **SMOKE_GATE_PASSED**。

---

## 阶段 2：Suite C 全量 250 条 `E2E-Frozen` 与双口径审计

- 运行参数：严格零调参复用 `E2E-v6.3 + alt_fp_path`（`run_id=a0875840589f2968`，`STEP=e2e AUTO_SHUTDOWN=1`），无任何针对 Nr3D 的参数调整。
- 完成情况：02:47:53 启动，09:15:48 完结（`SUITE_C_DONE`），共 **250/250** 条（`status={'ok': 249, 'no_clusters': 1}`，`dup=0`，`miss=0`）；中途分别于第 62 条与第 161 条遭遇 2 次网关读超时，均由 `client.py` 600s 超时与外层 3 次重试自动恢复。
- 耗时与速度：`mean = 84.6 s/q`、`p50 = 61.8 s/q`、`p95 = 191.5 s/q`、累计推理耗时 `5.87h`（截至第 249 条结束日志总调用 899 次，`in=2,113,570` / `out=3,230,187`）。

### Nr3D Complete 250 双口径对比结果（`ReferIt3D-Mesh-ID` + `3D IoU`）

| 系统（Nr3D 250） | OfficialMatch | 3D IoU@0.5 | 3D IoU@0.25 | mIoU | easy (136) | hard (114) | dep (96) | indep (154) | dev_overlap (210) | unseen (40) |
|---|---|---|---|---|---|---|---|---|---|---|
| `TAB-Official (Nr3D)`（官方释放 JSON 250/250 对齐） | **68.00%** (170/250) | **31.60%** (79/250) | **57.20%** | **0.3196** | **72.1%** | **63.2%** | **62.5%** | **71.4%** | **68.6%** | **65.0%** |
| `E2E-Frozen (Nr3D)`（零调参） | **58.40%** (146/250) | **23.20%** (58/250) | **44.40%** | **0.2486** | **72.1%** | **42.1%** | **56.2%** | **59.7%** | **58.1%** | **60.0%** |
| 差值 (`E2E - Official`) | **-9.60pp** (+27/-51, `p=0.0088`) | **-8.40pp** (+22/-43, `p=0.0125`) | **-12.80pp** | **-0.0710** | **0.0pp** | **-21.1pp** | **-6.3pp** | **-11.7pp** | **-10.5pp** | **-5.0pp** |

- Scene-Clustered Bootstrap 95% CI：`OfficialMatch diff = [-17.00, -2.31]pp`；`IoU@0.5 diff = [-14.53, -2.33]pp`；`mIoU diff = [-0.1106, -0.0309]`。
- 跨库基准参照（ScanRefer Dev-250）：`TAB-Official` (`45.20%` released / `46.4%` paper Table 1, `@0.25=71.20%`, `mIoU=0.4213`, `unique=56.52%`, `multiple=38.61%`)；`TAB-Base` (`41.20%`, `@0.25=65.20%`, `mIoU=0.3977`, `unique=57.61%`, `multiple=31.65%`, `563.1 s/q`)；`E2E-Frozen` (`42.40%`, `@0.25=58.00%`, `mIoU=0.3547`, `unique=51.09%`, `multiple=37.34%`, `88.0 s/q`)。

---

## 本地拉回校验与停机确认

- 已无损拉回至 [suite_c_nr3d](file:///d:/HuaweiMoveData/Users/K1wii/Desktop/work%20for%20antigravity/TAB-3D-Grounding-Project/tab_cloud/e2e_results/suite_c_nr3d) 与 [nr3d_250_with_gt.json](file:///d:/HuaweiMoveData/Users/K1wii/Desktop/work%20for%20antigravity/TAB-3D-Grounding-Project/tab_cloud/data_nr3d/nr3d_250_with_gt.json)：
  - `results_e2e_nr3d.jsonl`（340,595 B，`LOCAL_VERIFY_OK n=250 dup=0 miss=0`）
  - `results_e2e_nr3d.jsonl.manifest.json`（3,680 B）
  - `summary_suite_c_nr3d.txt`（1,313 B）
  - `run_suite_c_e2e.log`（89,131 B）、`run_suite_c_audit.log`（1,601 B）、`run_suite_c_prep.log`（1,063 B）
  - `nr3d_250_with_gt.json`（100,456 B）
- **关机验证**：09:18 执行 `sync; shutdown -h now`，09:19 复验 `ssh_run.py check` 报 `TimeoutError: [WinError 10060]`，确认实例已离线停机，计费已停。
