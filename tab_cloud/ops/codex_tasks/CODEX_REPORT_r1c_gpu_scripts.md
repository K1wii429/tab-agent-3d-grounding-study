## Status — DONE

已完成白名单内全部 7 个文件的实现，新增 14 个离线测试方法，覆盖 T10–T22。静态检查通过，Python 回归测试按要求留给 Antigravity Stage 5 执行。

## Files Changed

| 文件 | 改动摘要 |
|---|---|
| `TAB-Agent/agent/tools/view_consensus.py` | 新增互斥、深度缓冲和对称包含率三个开关，保留原默认值 |
| `tab_cloud/e2e_harness_eval.py` | 新增默认关闭的独占阶段计时、峰值显存记录及条件式 manifest 配置 |
| `tab_cloud/run_r1_confound_check.sh` | 独立 R1 补测脚本，采用 TAB-Base 推理参数 |
| `tab_cloud/run_r2_qwen3vl32b.sh` | 支持三种显存模式、两个数据集、本地 vLLM 准入检查和量化披露 |
| `tab_cloud/run_r7_frontend_ablation.py` | 实现五种组件消融、帧数扩展实验、等簇数预算、零 VLM 调用及断点续跑 |
| `tab_cloud/run_r7_frontend_ablation.sh` | R7 启动脚本，支持缓存解析、类别直取和独立冒烟输出 |
| `tab_cloud/test_r1_gpu_scripts.py` | 新增 14 个离线 `unittest` 测试方法 |

## Verification Commands & Outputs

已执行的静态检查结果如下。

| 检查 | 输出 |
|---|---|
| `bash -n tab_cloud/run_r1_confound_check.sh` | PASS |
| `bash -n tab_cloud/run_r2_qwen3vl32b.sh` | PASS |
| `bash -n tab_cloud/run_r7_frontend_ablation.sh` | PASS |
| `git diff --check`（限定两个修改文件） | PASS |
| PowerShell UTF-8、LF、尾部空白检查 | 7/7 PASS |
| 与 HEAD 比对原始 manifest 配置 | `cfg keys=52 identical=True` |
| 旧版续跑逻辑比对 | `legacy guards unchanged=True` |
| R1、R2 冻结算法参数比对 | `identical frozen flags=True` |
| 移除计时包装后比对原 E2E 函数体 | `True` |

### Stage 5 — Antigravity 执行

在项目根目录运行以下命令。

```powershell
$PY = 'C:\Users\K1wii\Work\tabenv\Scripts\python.exe'

& $PY -m unittest discover -s tab_cloud -p 'test_r1_gpu_scripts.py' -v

& $PY tab_cloud/test_view_consensus.py
```

预期新增测试全部通过，原回归套件输出 `ALL_VIEW_CONSENSUS_TESTS_PASSED`。

## Risks/Deviations

- **冻结版兼容性尚未经过运行时验证。** 静态比对确认原始 52 个配置键及续跑逻辑保持一致，最终行为一致性仍需 Stage 5 确认。
- R2 已检查 GPU 数量与总显存，并打印剩余显存。SAM3 实际可用余量仍需云端冒烟确认。
- R7 的 `oracle_iou_eq_min` 使用多视角筛选后、top-14 截断前的最小簇数。缺失解析缓存直接报错。
- Git 提示未来检出可能将 LF 转成 CRLF。当前交付的 7 个文件均已逐字节确认使用 LF。
- 工作区已有其他修改和归档目录访问异常，均未处理或改动。

## Open Items

- Antigravity 执行 Stage 5 新旧回归测试。
- 后续云端验证 R1、R2、R7 的冒烟运行及实际显存占用。

本阶段未调用 `tabenv` Python、未申请提权、未连接 AutoDL、未读取密钥、未修改冻结实验结果，未执行 Git commit 或 push。