# RUN_TICKET_sparf_pool_v2_pilot16

- 目标任务：在单张 12GB-24GB AutoDL GPU 实例上运行 Stage D 的 16 题真机 GPU `sparf_pool_v2` 导出试点（严格零外部 API 调用 `--require_zero_api`，预计耗时 3 到 5 分钟，峰值显存约 2.5GB–4.0GB）。
- 核心验证目的：在跑全量 Dev-250 `sparf_pool_v2` 之前，先用 16 条代表性题目（含密集群、58 条空 `explicit_anchors` 代表、方向题、双尺度候选与低覆盖 Zoom 题：`0,1,7,9,10,11,26,32,42,68,70,94,137,161,176,240`）实测：
  1. 16 题离线池真实磁盘体积与场景去重后的单题增量（据此确认全量 250 题磁盘预算）；
  2. 真实纯 GPU 导出速度（确认 250 题耗时）；
  3. `--require_zero_api` 严格零外部 VLM/Parse API 调用；
  4. 拉回后本地 CPU 100% 离线复现 `eval_sparf_pool_v2.py --mode replay_render_check` 无损通过。
- 绝对边界：仅执行本工单规定的预检、上传与 MD5 核对、远端单测、16 题试点执行、产物拉回校验与立即关机停费。严禁修改任何算法/评测/脚本代码，严禁执行 `git commit` / `git push`，严禁擅自启动全量 `run_sparf_pool_v2_dev250.sh`。

## 1. 上传清单与本地 MD5 核对表（共 16 个文件，全部纯 LF `cr=0`）

| # | 本地相对路径（`TAB-3D-Grounding-Project\` 下） | 远端绝对路径 | 本地 MD5 |
|---|---|---|---|
| 1 | `TAB-Agent\agent\client.py` | `/root/autodl-tmp/tab-agent/agent/client.py` | `345c4a7fea921ee0ddc86825c2a595c1` |
| 2 | `TAB-Agent\agent\tools\sparf_frustum.py` | `/root/autodl-tmp/tab-agent/agent/tools/sparf_frustum.py` | `15b598b73820e44cbd6e26dbcdb3622d` |
| 3 | `TAB-Agent\agent\tools\sparf_superpoints.py` | `/root/autodl-tmp/tab-agent/agent/tools/sparf_superpoints.py` | `7a926ed7a9f19e39fe19a486909aa115` |
| 4 | `TAB-Agent\agent\tools\sparf_factor_graph.py` | `/root/autodl-tmp/tab-agent/agent/tools/sparf_factor_graph.py` | `027048cba02b9edccad87f8bc533aed0` |
| 5 | `TAB-Agent\agent\tools\sparf_canonical_view.py` | `/root/autodl-tmp/tab-agent/agent/tools/sparf_canonical_view.py` | `08da9b666e3ed5a66023d0d8c2c28d07` |
| 6 | `TAB-Agent\agent\tools\sparf_pipeline.py` | `/root/autodl-tmp/tab-agent/agent/tools/sparf_pipeline.py` | `1c9678c4362e16caae3737a3539c7d87` |
| 7 | `TAB-Agent\agent\tools\sparf_pool_v2.py` | `/root/autodl-tmp/tab-agent/agent/tools/sparf_pool_v2.py` | `bae7a221b12d88ddfe3b0350c3248e98` |
| 8 | `tab_cloud\build_locked_val_split.py` | `/root/autodl-tmp/tab_cloud/build_locked_val_split.py` | `a4ea6eab032da4d42320444fbd93c8fd` |
| 9 | `tab_cloud\e2e_harness_eval.py` | `/root/autodl-tmp/tab_cloud/e2e_harness_eval.py` | `1a8b25d059133d33ebf98ac33d7ab67c` |
| 10 | `tab_cloud\eval_sparf_pool_v2.py` | `/root/autodl-tmp/tab_cloud/eval_sparf_pool_v2.py` | `8a6352335c8501e8be892744e28444f6` |
| 11 | `tab_cloud\run_sparf3d_full250_dev.sh` | `/root/autodl-tmp/tab_cloud/run_sparf3d_full250_dev.sh` | `732a98a47354c4eb3a04f987c8550d32` |
| 12 | `tab_cloud\run_sparf3d_locked_val_300.sh` | `/root/autodl-tmp/tab_cloud/run_sparf3d_locked_val_300.sh` | `a472cf45ca0ac90e470d9471bf20ff35` |
| 13 | `tab_cloud\run_sparf_pool_v2_pilot16.sh` | `/root/autodl-tmp/tab_cloud/run_sparf_pool_v2_pilot16.sh` | `40f697a4d0bb67b9b5d83d99a1a4b73f` |
| 14 | `tab_cloud\run_sparf_pool_v2_dev250.sh` | `/root/autodl-tmp/tab_cloud/run_sparf_pool_v2_dev250.sh` | `256049854d38884bc59684632e2e2c87` |
| 15 | `tab_cloud\holdout_data\cached_parse_dev250_v2.jsonl` | `/root/autodl-tmp/tab_cloud/holdout_data/cached_parse_dev250_v2.jsonl` | `82a645377d6f3f1c5f613ab39d8cd6b2` |
| 16 | `tab_cloud\tests\test_sparf_b1b5_pool_v2.py` | `/root/autodl-tmp/tab_cloud/tests/test_sparf_b1b5_pool_v2.py` | `9030edbc3a2e2cb9daf5f61f72c8586c` |

## 2. 预检、单测与执行步骤

1. **环境预检**：确认 GPU 可用（`nvidia-smi`）、`/root/autodl-tmp` 剩余磁盘 >= 15GB、`/root/anno_250_with_gt.json`、`/root/autodl-tmp/scannet-dataset`、`/root/autodl-tmp/scannet-frames`、`/root/autodl-tmp/models/sam3` 均存在。
2. **上传并核对 MD5**：确保远端目录 `/root/autodl-tmp/tab_cloud/holdout_data` 与 `/root/autodl-tmp/tab_cloud/tests` 存在，逐一上传上述 16 个文件并运行 `md5sum` 核对 16/16 完全一致，且 `chmod +x /root/autodl-tmp/tab_cloud/run_sparf_pool_v2_*.sh`。
3. **远端单测门禁**（必须全绿才能跑 GPU）：
   ```bash
   PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud \
     /root/autodl-tmp/tabenv/bin/python -m unittest \
     /root/autodl-tmp/tab_cloud/tests/test_sparf_b1b5_pool_v2.py -v
   ```
   要求：**14/14 PASS，exit code 0**。任何失败必须立即停止并原样带回日志。
4. **启动 16 题真机试点**（不配置任何 API 密钥以双保险验证零 API）：
   ```bash
   AUTO_SHUTDOWN=0 bash /root/autodl-tmp/tab_cloud/run_sparf_pool_v2_pilot16.sh
   ```
   使用 `kick` 启动后每 2 分钟检查日志，直到出现 `SPARF_POOL_V2_PILOT16_DONE` 且退出码为 0。
5. **远端即时离线校验**（纯 CPU，约 10 秒）：
   ```bash
   PYTHONPATH=/root/autodl-tmp/tab-agent:/root/autodl-tmp/tab_cloud \
     /root/autodl-tmp/tabenv/bin/python /root/autodl-tmp/tab_cloud/eval_sparf_pool_v2.py \
     --pool_dir /root/autodl-tmp/e2e_results/sparf_pool_v2_pilot16 \
     --anno /root/anno_250_with_gt.json \
     --mode replay_render_check
   ```
   记录输出的 `n_queries=16`、`pass=16/16`、磁盘总占用 `du -sh /root/autodl-tmp/e2e_results/sparf_pool_v2_pilot16`（及 `scenes/` vs `queries/` 各自占用）与总耗时。
6. **打包拉回产物到本地**：
   将以下产物拉回 `TAB-3D-Grounding-Project\tab_cloud\e2e_results\`：
   - `/root/autodl-tmp/e2e_results/pool_v2_pilot16_meta.jsonl`
   - `/root/autodl-tmp/e2e_results/pool_v2_pilot16_meta.jsonl.manifest.json`
   - `/root/autodl-tmp/e2e_results/run_sparf_pool_v2_pilot16.log`
   - `/root/autodl-tmp/e2e_results/sparf_pool_v2_pilot16/`（建议远端 `tar -cf /root/autodl-tmp/e2e_results/sparf_pool_v2_pilot16.tar -C /root/autodl-tmp/e2e_results sparf_pool_v2_pilot16` 后拉回并在本地解压到 `tab_cloud\e2e_results\sparf_pool_v2_pilot16\`，同时校验 16 个 `queries/pool_q*.json` 与 `.npz` 及 `pool_manifest.json` 完整）。
7. **关机停费与填写回执**：
   - 拉回校验完成后**立即**执行 `sync; shutdown -h now` 并二次确认 SSH 不可连接（停费确认）。
   - 填写 `TAB-3D-Grounding-Project\tab_cloud\ops\RUN_REPORT_sparf_pool_v2_pilot16.md`，附上：MD5 核对结果、14/14 单测结果、16 题耗时与显存、`du -sh` 磁盘实测（含 `scenes/` 与 `queries/` 拆分）、`replay_render_check` 结果、以及停费确认时间戳。切勿写入任何 SSH 密码或 API Key。
