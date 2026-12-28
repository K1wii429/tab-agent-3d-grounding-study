# RUN_REPORT_sparf_pool_v2_dev250

- 对应脚本：`TAB-3D-Grounding-Project\tab_cloud\run_sparf_pool_v2_dev250.sh`
- 执行方式：经用户指令确认，由 Antigravity 直接代替 DSH 在 AutoDL 单卡 RTX 3080 Ti（12 GB）上执行。
- 执行时间：2026-12-26 19:23:11 至 20:15:14（+08:00），总耗时 **52 分 03 秒（均值 12.49 s/q，严格零外部 API）**。
- 停费状态：**已确认关机离线停费**（20:21 实测 SSH `NoValidConnectionsError`）。
- 验收结论：**PASS（250/250 全量无损离线池落盘，SHA-256 与几何上界 100% 复现真机 M4）**。

## 1. 云端导出与磁盘占用实测
- 运行编号：`run_id = 0fe1e621c31dd364`，解析缓存 `cached_parse_dev250_v2.jsonl`（250 条，`sha=c6b1c826a3b8e97f`）。
- 完成度：`RECONCILE planned=250 present=250 new_status={'ok': 250}`，`EXIT rc=0`，零异常。
- 显存占用：2.90 GB 至 4.40 GB（RTX 3080 Ti 12 GB 游刃有余）。
- 实测磁盘占用：
  - 总计：`1018 MB`（打包 `.tar` 1,057,597,440 字节 / 1009 MB，SFTP 拉回耗时 187.2 秒，本地解压耗时 18.7 秒）
  - `scenes/`（115 个去重场景）：`573 MB`（均值 `4.98 MB / 场景`）
  - `queries/`（250 条无损 `.json` + `.npz`）：`446 MB`（均值 `1.78 MB / 题`）

## 2. 本地产物清单与纯 CPU 全量审计
- 本地路径：`tab_cloud\e2e_results\`
  - `pool_v2_dev250_meta.jsonl`（453,222 字节，250 行）
  - `pool_v2_dev250_meta.jsonl.manifest.json`（4,435 字节）
  - `run_sparf_pool_v2_dev250.log`（32,074 字节）
  - `sparf_pool_v2_dev250/`（115 个场景目录、250 个 `.json`、250 个 `.npz`、`pool_manifest.json`）
- **本地 Windows 纯 CPU 全量 SHA-256 与几何审计**（`eval_sparf_pool_v2.py --mode geometry_audit`）：
  - `n=250 | Acc@0.5(FG Top-1)=30.80% (77/250) | Ora@0.5=54.80% (137/250) | Top5=123/137 (89.78%) | Top7=125/137 (91.24%) | mExt@0.5=146/250 (58.40%)`，`exit 0`。
  - 与昨夜真机 M4 实测（`Ora@0.5 = 137/250`，`Top-5 = 123/137`，`mExt@0.5 = 146/250`）**100% 精确一致**。
- **Stage E-2 离线读取联调**（`eval_sparf_stage_e.py --all_e2 --dry_run_geometry`，纯 CPU 32.37 秒）：
  - `n=250 | ora50=137 | finalist_ora50=124 (90.51%) | mext50=146`，`exit 0`。

## 3. 下一步（全面进入 0 GPU 成本 Stage E-2 后端提分）
- 自此刻起，所有 Stage E-2 后端优化、提示词、双系诊断、选择性防翻转二轮与解耦双尺度裁决均可 **100% 在本地 CPU 离线池上零 GPU 费用极速迭代**；
- `Split-V (Locked-Val-300)`、`Split-T1 (Holdout-250)` 与 `Split-T2 (Nr3D-250)` 继续保持严格隔离，待 Dev-250 离线消融稳定突破目标区间后再安排真机复核。
