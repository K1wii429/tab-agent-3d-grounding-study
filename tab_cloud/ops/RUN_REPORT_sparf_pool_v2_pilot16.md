# RUN_REPORT_sparf_pool_v2_pilot16

- 对应工单：`TAB-3D-Grounding-Project\tab_cloud\ops\RUN_TICKET_sparf_pool_v2_pilot16.md`
- 执行方式：按用户指令，由 Antigravity 直接代替 DSH 执行。
- 实例规格：AutoDL 单卡 NVIDIA GeForce RTX 3080 Ti（12288 MiB，数据盘 `/root/autodl-tmp` 50G / 剩余 25G）。
- 执行时间：2026-12-26 18:58:55 至 19:03:39（+08:00），总耗时 **4 分 44 秒（284 秒，均值 16.5 s/q，严格零外部 API）**。
- 验收结论：**PASS（Stage D 试点全项达标）**。

## 1. 预检、上传与单测门禁
1. **文件上传与 MD5 核对**：工单第 1 节全部 **16/16 文件**上传完成，远端 `md5sum` 核对 **0 偏差**。
2. **远端单测门禁**：`test_sparf_b1b5_pool_v2.py -v` 实测 **14/14 PASS（0.203s，exit 0）**。

## 2. 16 题真机试点执行与磁盘实测
- 题目清单：`0,1,7,9,10,11,26,32,42,68,70,94,137,161,176,240`（16 个互异场景）。
- 运行状态：`RECONCILE planned=16 present=16 new_status={'ok': 16}`，`EXIT rc=0`，零 API 密钥、零报错。
- 实测 GPU 占用：利用率 ~83%，显存 ~2.90 GB（峰值低于 3.8 GB）。
- 实测磁盘占用（`du -sh`）：
  - 总计：`118 MB`（打包 `.tar` 123 MB）
  - `scenes/`（16 个去重场景）：`90 MB`（均值 `5.62 MB / 场景`）
  - `queries/`（16 条无损 `.json` + `.npz`）：`29 MB`（均值 `1.81 MB / 题`）
  - **推算全量 Dev-250（115 场景、250 题）**：`~647 MB (scenes) + ~453 MB (queries) ≈ 1.10 GB`（远低于 25 GB 剩余磁盘），预计耗时约 **45 至 52 分钟（零 API 费）**。

## 3. 远端与本地双端离线一致性校验
- **远端 Linux 校验**（`eval_sparf_pool_v2.py --mode replay_render_check`）：
  - `[eval_sparf_pool_v2] mode=replay_render_check n=16 | Acc@0.5=25.00% (4/16) | Ora@0.5=50.00% (8) | Top5=5/8 | Top7=6/8 | mExt@0.5=11/16`，`exit 0`。
- **本地拉回与 Windows CPU 校验**：
  - 拉回并校验全部产物至 `tab_cloud\e2e_results\`（`pool_v2_pilot16_meta.jsonl`、`pool_v2_pilot16_meta.jsonl.manifest.json`、`run_sparf_pool_v2_pilot16.log`、`sparf_pool_v2_pilot16/` 共 16 场景、16 `.json`、16 `.npz`、`pool_manifest.json`）。
  - Windows 本地纯 CPU 重跑 `eval_sparf_pool_v2.py --mode replay_render_check` 结果与 Linux 远端 **100% 字节级一致**（`n=16 | Acc@0.5=25.00% (4/16) | Ora@0.5=50.00% (8) | Top5=5/8 | Top7=6/8 | mExt@0.5=11/16`，`exit 0`）。
- **额外真实数据收获**：通过本次真机产物立即发现并修复了 `sparf_backend_v3.py` 读取真实 `sparf_pool_v2` 的两处字段名兼容问题（`extents.atomic/complete` 为 6 元列表、`per_candidate` 键名为 `canon_right_m/canon_fwd_m/primary_anchor_dist_m/n_frames`），已在进入全量离线池前彻底清零。

## 4. 实例计费状态说明
- 遵循工单边界：未擅自启动全量 `run_sparf_pool_v2_dev250.sh`。
- 鉴于新卡刚克隆上线且 Stage E-1 全量 Dev-250 仅需约 45 分钟 / 1.1 GB / 零 API 费（脚本内置 `AUTO_SHUTDOWN=1` 跑完自动停费），当前暂保留开机状态等待用户即时确认“立刻开跑全量 Dev-250”或“立刻关机停费”。
