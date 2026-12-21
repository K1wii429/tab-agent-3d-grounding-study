## Status

**BLOCKED** — 图表重绘代码已完成，静态检查与内存单元测试通过。审计 JSON 缺少 Geo-Refine 相对 TAB-Base 的配对 p 值，无法完整满足图 1 的要求。

## Files Changed

- `paper/generate_figures.py` — 394 行新增，356 行删除，UTF-8、纯 LF。

仅修改白名单文件。图 5 函数与原版本一致，未修改实验数据，未执行 Git 提交或推送。

## Verification Commands & Outputs

### 已执行

```powershell
git diff --check -- paper/generate_figures.py
git diff --stat -- paper/generate_figures.py
```

无空白字符错误。Git 提示未来可能自动转换为 CRLF，当前文件实际 CR 字节数为 0。

使用 `D:\python\python.exe -I -B -` 执行内存单元测试，未调用 `tabenv`，未生成图表文件。

```text
syntax / UTF-8 / LF / source restrictions / fig5 unchanged: OK
Dev s/q, speed, calls, total, C4, output: 563.1 6.40 81.7 21.5 7.9 2.22
+11.20pp (+39/-11, p=0.0001)
+7.60pp (+27/-8, p=0.0019)
+2.80pp (+7/-0, p=0.0156)
+0.00pp, CI [-5.11, +5.04]pp
14 Wilson bars OK
6 negative cases OK
Mock-only schema and figure checks OK. No image files written.
```

**图 3 分桶验证**

| 分组 | 五个分桶计数 | 合计 | 柱顶标注 |
|---|---|---:|---|
| Dev unique | 46 / 2 / 0 / 24 / 20 | 92 | Pre 95.8% (+1 ref) |
| Dev multiple | 58 / 26 / 6 / 34 / 34 | 158 | Pre 69.0% (+1 ref) |
| Holdout unique | 45 / 6 / 0 / 27 / 21 | 99 | Pre 88.2% |
| Holdout multiple | 50 / 23 / 2 / 38 / 38 | 151 | Pre 68.5% (+1 ref) |

四根柱子均通过 100% 校验。

**图 4 Token 数据验证**

| 实验 | Input | Output/Thinking |
|---|---:|---:|
| TAB-Base Dev | 103.0M | 1.3M |
| E2E Dev | 1.9M | 2.9M |
| E2E Holdout | 1.8M | 2.6M |
| E2E Nr3D | 2.1M | 3.2M |

### 动态校验

```python
assert sum(counts) == n
assert counts[0] + counts[1] == oracle
assert math.isclose(sum(shares), 100.0, abs_tol=1e-9)
```

另有显式校验覆盖 schema 版本、必需字段、正数分母、比例范围、版本可比性、Wilson 区间合法性及配对 Dev 总 token 节省倍数一致性。

### 实际读取的 JSON 字段

以下路径均相对于 `audit_r1_revision.json` 根节点，花括号表示多个字段或分支。

| 路径 | 字段 |
|---|---|
| 根节点 | `schema_version` |
| `version_history.versions[]` | `version`, `n`, `acc50`, `mean_elapsed_s`, `comparable_to_full250` |
| `paired_statistics['v6.3 vs TAB-Base'].acc50` | `n`, `a_pct`, `b_pct` |
| `paired_statistics['v6.3 vs TAB-Base'].multiple50` | `n`, `b_pct`, `b_hits`, `diff_pp` |
| `paired_statistics['v6.3 vs TAB-Official'].acc50` | `b_pct` |
| `suite_a.a2_clustering.{AABB-Union,View-Consensus}` | `oracle50`, `oracle25` |
| `suite_a.a2_clustering.vc_vs_aabb.acc50` | `n`, `diff_pp`, `b_wins`, `c_wins`, `mcnemar_exact_p` |
| `suite_a.a1_backend_2x2.cells.{world_notbl,hbev_notbl,world_tbl,hbev_tbl}` | `acc50`, `dir_acc50`, 首组 `n_dir` |
| `suite_a.a1_backend_2x2.contrasts['hbev_tbl vs world_notbl'].acc50` | `n`, `diff_pp`, `b_wins`, `c_wins`, `mcnemar_exact_p` |
| `suite_a.a1_backend_2x2.interaction` | `interaction_pp`, `ci95_pp` |
| `suite_a.a0_dual_view.{single_view_pre,dual_view_pre,dual_view_core_refine}` | `acc50`, `miou` |
| `suite_a.a0_dual_view.dv_vs_sv.acc50` | `n`, `diff_pp`, `b_wins`, `c_wins`, `mcnemar_exact_p` |
| `refinement.{dev_v63,holdout_e2e}.{unique,multiple}` | `n`, `oracle50`, `hit_pre`, `be_or_ref_miss_pre`, `topk_truncated`, `tightness_025_050`, `frontend_miss_lt025`, `zero_cluster`, `core_refine_cross_threshold_rescues` |
| `geo_refine.{v2.1,v6.3}.strategies.standard_e2e` | `acc50` |
| `token_accounting.{dev_base,dev_v63,holdout_e2e,nr3d_e2e}` | `calls`, `input_tokens`, `output_tokens` |
| `token_accounting.{dev_base,dev_v63}` | `total_tokens` |
| `token_accounting.dev_base` | `compute_sum_h` |
| `token_accounting.dev_v63` | `savings_factor['1']`, `savings_factor['4']`, `output_ratio_vs_base` |
| `nr3d` | `n_scenes` |
| `nr3d.{TAB-Official,E2E-Frozen}.{overall,easy,hard,dep,indep,dev_overlap,unseen}` | `n`, `official_match`, `official_match_wilson_ci95` |
| `cluster_diagnostics.{dev,holdout}` | `n_queries`, `n_scenes` |
| `cluster_diagnostics.holdout` | `acc50` |

## Risks/Deviations

1. **Geo-Refine 配对 p 值缺失。** 审计中的 `standard_e2e` 只有准确率与命中数，无法还原配对检验。脚本暂定读取以下路径，该路径目前不存在。

   ```text
   paired_statistics['Geo-Refine (v6.3) vs TAB-Base'].acc50.mcnemar_exact_p
   ```

   当前行为是生成标有 `paired p unavailable` 的图 1 草稿，继续处理其余图表，最后显式抛出 `KeyError`，不报告全量成功。

2. 图 1 原有缺乏审计字段支持的前端诊断数字已改为定性描述。图 3 保留任务明确要求的论文参考线 `46.4%`。

3. Geo-Refine 延迟沿用原脚本的两条流水线耗时相加估算，已在横轴注明。

4. 图 5 原图路径在当前沙盒中返回以下错误，未重试或申请提权。

   ```text
   Test-Path : Access is denied
   FullyQualifiedErrorId : ItemExistsUnauthorizedAccessError,Microsoft.PowerShell.Commands.TestPathCommand
   ```

5. 实际 Matplotlib 渲染、PNG/PDF 输出及标签碰撞尚未验证。

## Open Items

**Antigravity Stage 5** 需要确认 Geo-Refine 配对检验字段，并在具备原图访问权限的环境中执行以下命令。

```powershell
& 'C:\Users\K1wii\Work\tabenv\Scripts\python.exe' paper/generate_figures.py
```

检查输出文件及逐张目检。

```powershell
Get-ChildItem paper\figures -File |
    Where-Object { $_.Extension -in '.png', '.pdf' } |
    Select-Object Name, Length, LastWriteTime

Get-ChildItem paper\figures -Filter 'fig*.png' |
    Sort-Object Name |
    ForEach-Object { Invoke-Item -LiteralPath $_.FullName }
```

重点检查图 1 四行结果框、图 2 交互置信区间、图 3 Pareto 标注及分桶、图 4 Wilson 误差棒与八根 token 柱，以及图 5 原图完整性。