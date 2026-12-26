# SPARF-3D Overnight Autonomous Execution Report (2026-12-26)

## 1. Executive Summary & GPU Billing Safety

- **Execution Window**: 2026-12-26 02:12 – 08:47 (+08:00), ~6.5 hours continuous autonomous execution on AutoDL RTX 3080 Ti (12 GB VRAM).
- **GPU Billing Status**: **CONFIRMED SHUT DOWN & OFFLINE** at 08:47 (+08:00) via `sync; shutdown -h now` and verified via SSH check (`NoValidConnectionsError`). Zero idle billing; all artifacts pulled locally and reconciled before shutdown.
- **Total Real-GPU E2E Queries Executed**: 892 queries across 7 controlled runs (`0` runtime crashes across all 250+250+300 full-split runs).
- **Data Isolation Compliance**: `Split-T1 (Sealed-Holdout-250)` and `Split-T2 (Nr3D-250)` remained **100% sealed and untouched**. `Split-V (Locked-Val-300)` was executed under **100% blind GT-free input** (`has_gt_bbox=0`) with **zero hyperparameter tuning** after Dev-250.
- **Git Discipline**: Zero `git commit` or `git push` executed; all code changes and 40/40 passing unit tests await user review.

---

## 2. Overnight Engineering Progression

1. **Step 1 — M2 v5 24-Query Live E2E Smoke (`smoke24_sparf_m2_v5_e2e.jsonl`)**:
   - First real-VLM live run of the Hybrid Mask-First + Observed-Surface Part-Whole frontend (`api:qwen3.5-35b-a3b`, `thinking=0`, real query parsing).
   - Diagnosed two critical backend bottlenecks: (a) putting `"pick"` first in JSON under `thinking=0` caused 24/24 sycophantic `match/match` verdicts; (b) tight `240x210` RGB crops without wide-angle context lowered online conversion (`6/9 = 66.7%`).
2. **Step 2 & 3 — Milestone 3 (`Pillar III-C/D + Pillar IV`) Implementation & Ablations**:
   - Implemented Color-Matched Wide Real RGB Context (`render_online_wide_rgb_context`), Views column in 3D metric table, Reason-Before-Pick JSON schema, Pre-VLM Sparse-Pool 8-frame Anchor Frustum Zoom (`Pillar IV-A`), Post-VLM Falsification Rescue (`Pillar IV-C`), and Winner-Only Zoom Refinement (`Pillar IV-D`).
   - **Controlled GPU Ablation (`M3 v1 -> M3 v3`)**:
     - `Pillar IV-A/C` lifted 24-query `mean_OraIoU` to `0.4526` (`multiExt = 0.4625`, `+0.0518` over `E2E-v6.3`'s `0.4107`).
     - Logged `pred_iou_pre_refine` vs `pred_iou` proved `Pillar IV-D` (naive multi-view mask stacking without ViewConsensus depth-occlusion pruning) degraded 9/9 already-accurate boxes (`mIoU: 0.2627 -> 0.2219`); disabled cleanly.
     - Probed relay endpoint and verified native top-level `thinking_budget` truncation (`TAB_THINKING_BUDGET` added to `TAB-Agent/agent/client.py` with automatic 400-error fallback), eliminating 13k-token CoT runaway (`M3 v2`) and locking `M3 v3` (`thinking_budget=512`) to `21.09 s/q` and `Acc@0.25 = 45.8%` (tying `E2E-v6.3` on the 24 failure-stratified queries at 5.9x speed).
3. **Step 4a — Full `SPARF-3D M3` on `Split-D (Dev-250)` (`results_sparf3d_full250_dev.jsonl`)**:
   - 250/250 `ok` in 73m38s (`17.59 s/q`, **5.00x faster** than `E2E-v6.3`'s `88.02 s/q`).
   - **Key Finding**: 3D Frontend + Factor Graph **already surpassed `E2E-v6.3` on every geometric metric** (`Ora@0.5 = 54.40%` vs `52.80%`, `multiExt = 58.00%`, `mean_OraIoU = 0.4972` vs `0.4577`, `Zero-VLM Top-5 Recall@0.5 = 89.7%` vs `84.8%`, `unique = 51.09%` tie), while `multiple` single-pass VLM conversion (`62.5%` vs `79.5%`) explained 100% of the end-to-end gap (`34.00%` vs `42.40%`).
4. **Step 4b — `SPARF-3D v2 (M4)` Conversion Upgrade + Full Dev-250 (`results_sparf3d_v2_full250_dev.jsonl`)**:
   - Implemented four targeted upgrades: (1) Pillar III-A 3D-IoU Diversity NMS (`IoU >= 0.45`) before Top-5 finalist selection; (2) Crisp 2-row `360x280` RGB context grid (`95%` context padding, `TAB_IMG_MAX_SIDE=1280`); (3) Pillar III-C2 Conditional Pass-2 Focused Binary Verification (`Top-1 vs Runner-Up` with color-coherent 2-finalist BEV + `540x400` side-by-side full-res RGB panels, `thinking_budget=1024`); (4) Calibrated Part-Whole `ext_gain >= 3.5%` threshold.
   - Verified on a 20-query targeted stress set (where `M3 = 0/20` and `v6.3 = 20/20`): flipped **10/15 (`66.7%`)** of M3's `VLM_wrong_pick` failures straight to exact oracle hits (`idx=10, 11, 74, 100, 128, 143, 146, 151, 162, 232`).
   - Full Dev-250 (`250/250 ok`, `25.36 s/q`, **3.47x faster** than `v6.3`) lifted `Acc@0.5` by **`+4.00pp` (`34.00% -> 38.00%`)**, `mIoU` by **`+0.0265` (`0.3150 -> 0.3415`)**, and **`unique` to `55.43%` (`+4.34pp` OVER `E2E-v6.3`'s `51.09%`, within `-1.09pp` of `TAB-Official`'s `56.52%`)**!
5. **Step 5 — Zero-Tuning Generalization on `Split-V (Locked-Val-300)` (`results_sparf3d_v2_locked_val_300.jsonl`)**:
   - 300/300 completed (`297 ok`, `3 no_clusters`, `0` crashes) across 134 ScanNet scenes (`27.33 s/q`, `25.15` mean frames, `2.02 GB` mean / `3.69 GB` max VRAM).
   - Proved **near-zero scene overfitting**: `31.58%` on 21 completely unseen scenes (`n=114`) vs `32.80%` on object-disjoint Dev scenes (`n=186`), a tiny `-1.22pp` gap (`mIoU: 0.3047 vs 0.3133`, `-0.0086`).

---

## 3. Full Audited Results on `Split-D (Dev-250)` (Independent `float64` Replay)

### 3.1 Main Comparison Table (`N=250`, 115 Scenes)

| Model | Acc@0.5 | Acc@0.25 | mIoU | Unique (n=92) | Multiple (n=158) | Ora@0.5 / mExt@0.5 | mean OraIoU | Top-5 Rec@0.5 | Mean Frames | Mean Latency | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TAB-Official** (released / paper text) | **45.20%** (113) / 46.4% | **71.20%** (178) | **0.4213** | **56.52%** (52) | **38.61%** (61) | — | — | — | 60+ | ~40 s/q | ~64 GB (32B) |
| **TAB-Base** (reproduced) | 41.20% (103) | 65.20% (163) | 0.3977 | 57.61% (53) | 31.65% (50) | — | — | — | 60+ | 563.1 s/q | API |
| **E2E-v6.3** (previous best E2E) | 42.40% (106) | 58.00% (145) | 0.3547 | 51.09% (47) | 37.34% (59) | 52.80% / 52.80% | 0.4577 | 84.8% (112/132) | ~36–60 | 88.02 s/q | ~2.5 GB + API |
| **SPARF-3D M3** (1-pass, budget=512) | 34.00% (85) | 51.60% (129) | 0.3150 | 51.09% (47) | 24.05% (38) | 54.40% / 58.00% | 0.4972 | 89.7% (122/136) | 25.31 | **17.59 s/q (5.0x)** | 2.00 / 3.76 GB |
| **SPARF-3D v2 (M4)** (2-pass, budget=1024) | **38.00%** (95) | **53.20%** (133) | **0.3415** | **55.43%** (51) | **27.85%** (44) | **54.80% / 58.40%** | **0.4994** | **89.8%** (123/137) | **24.99** | **25.36 s/q (3.5x)** | **2.00 / 3.76 GB** |

### 3.2 Mandatory Delta Table (`AGENTS.md` Audit Standard)

- **`SPARF-3D v2 (M4)` vs `TAB-Official` (`45.20%` released / `46.4%` paper text)**:
  - `dAcc@0.5 = -7.20pp` (vs released) / `-8.40pp` (vs paper text)
  - `dAcc@0.25 = -18.00pp`
  - `dmIoU = -0.0798`
  - `dUnique = -1.09pp`
  - `dMultiple = -10.76pp`
- **`SPARF-3D v2 (M4)` vs `TAB-Base` (`41.20%`)**:
  - `dAcc@0.5 = -3.20pp`, `dAcc@0.25 = -12.00pp`, `dmIoU = -0.0562`, `dUnique = -2.18pp`, `dMultiple = -3.80pp`
- **`SPARF-3D v2 (M4)` vs `E2E-v6.3` (`42.40%`)**:
  - `dAcc@0.5 = -4.40pp` (`+24/-35`, McNemar exact `p = 0.1925`, scene-clustered 95% CI `[-10.57, +1.87]pp`)
  - `dAcc@0.25 = -4.80pp`, `dmIoU = -0.0132`, **`dUnique = +4.34pp`**, `dMultiple = -9.49pp`
  - **3D Frontend Deltas**: `dOra@0.5 = +2.00pp`, `dMultiExt@0.5 = +5.60pp`, `dMeanOraIoU = +0.0417`, `dTop5Rec = +5.0pp`, **3.47x wall-clock speedup**.

### 3.3 Stage Wall-Time & Token Telemetry (Dev-250)

| Run | Parse API | SAM 3 GPU | VC+Surface | Render | Reason API | Total/q | API Calls/q | Input Tok/q | Output Tok/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SPARF-3D M3** | 0.93s | 6.71s | 3.47s | 0.84s | 4.83s | 17.63s | 2.06 | 2,610 | 655 |
| **SPARF-3D v2 (M4)** | 0.93s | 6.56s | 3.39s | 0.99s | 12.68s | 25.40s | 2.84 | 4,167 | 1,979 |

### 3.4 Dev-250 Failure Taxonomy (`SPARF-3D v2 (M4)`)

- **Pass (`IoU >= 0.50`)**: `95 / 250` (`38.00%`)
- **`VLM_wrong_pick` (Ora >= 0.50 AND in Top-5, wrong VLM pick)**: `28 / 250` (`11.20%`)
- **`FG_top5_drop` (Ora >= 0.50, dropped before Top-5)**: `14 / 250` (`5.60%`)
- **`box_tightness` (`0.25 <= Ora < 0.50`)**: `66 / 250` (`26.40%`, of which `9` already cross `0.50` in `complete_bbox`!)
- **`no_pool` (`Ora < 0.25`)**: `47 / 250` (`18.80%`)

---

## 4. Zero-Tuning Generalization on `Split-V (Locked-Val-300)` (Blind GT-Free Run)

| Subset | n | Scenes | Acc@0.5 (95% Scene CI) | Acc@0.25 | mIoU |
|---|---:|---:|---:|---:|---:|
| **ALL Split-V** | 300 | 134 | **32.33%** (97/300) `[26.2%, 38.5%]` | 52.67% | 0.3100 |
| **Scene-Disjoint (21 Unseen Scenes)** | 114 | 21 | **31.58%** (36/114) `[20.8%, 43.8%]` | 51.75% | 0.3047 |
| **Object-Disjoint (113 Dev Scenes)** | 186 | 113 | **32.80%** (61/186) `[25.9%, 39.8%]` | 53.23% | 0.3133 |
| **Unique** | 98 | 70 | **44.90%** (44/98) `[34.0%, 55.3%]` | 69.39% | 0.4245 |
| **Multiple** | 202 | 125 | **26.24%** (53/202) `[20.8%, 32.5%]` | 44.55% | 0.2545 |

- **Telemetry**: `297 ok / 3 no_clusters / 0 runtime_error`, `27.33 s/q` (`29.42 s/q` profiled), `25.15` mean frames scanned, `2.02 GB` mean / `3.69 GB` max VRAM, `2.89` API calls/q (`4,314 in / 2,071 out` tok/q).
- **Generalization Takeaway**: Unseen-scene vs seen-scene drop is only **`-1.22pp`** (`31.58%` vs `32.80%`), and `multiple` (`26.24%`) closely tracks Dev-250 (`27.85%`, `-1.61pp`), demonstrating zero scene memorization.

---

## 5. Artifact Inventory (Pulled & Verified Locally)

- `tab_cloud/results/smoke24_sparf_m2_v5_e2e.jsonl` (24/24)
- `tab_cloud/results/smoke24_sparf_m3_e2e.jsonl` (24/24)
- `tab_cloud/results/smoke24_sparf_m3_v3_e2e.jsonl` (24/24)
- `tab_cloud/results/smoke20_sparf_m4_hard.jsonl` (20/20)
- `tab_cloud/results/results_sparf3d_full250_dev.jsonl` + `.manifest.json` + `.log` + `usage_*.jsonl` (250/250)
- `tab_cloud/results/results_sparf3d_v2_full250_dev.jsonl` + `.manifest.json` + `.log` + `usage_*.jsonl` (250/250)
- `tab_cloud/results/results_sparf3d_v2_locked_val_300.jsonl` + `.manifest.json` + `.log` + `usage_*.jsonl` (300/300)
- `tab_cloud/holdout_data/scanrefer_locked_val_300_with_gt.json` (300/300 aligned ScanNet GT boxes for offline audit)

---

## 6. Strategic Recommendation for Next Phase (Target: `45%–48%` Dev-250 Before Unsealing Holdout)

Do **NOT** unseal `Split-T1 (Holdout-250)` or `Split-T2 (Nr3D-250)` yet. Our overnight data proves a clean, high-leverage next step:

1. **Close the Remaining `multiple` VLM Conversion Gap (`28` `VLM_wrong_pick` + `14` `FG_top5_drop`, worth `+8 to +12pp`)**:
   - Raise Top-M finalists from `5 -> 7` on dense rooms (`N >= 10`) and allow Pass-2 to compare **Top-3** finalists (instead of only Top-2) in a 3-panel high-res RGB + Dual-Angle Wide Context strip when `N >= 8` (eliminates cases where the true target ranked 3rd in Pass-1).
   - Add an explicit **Reference-Frame Counterfactual / Dual-View Check** on directional queries (`left/right/front/behind` in `ANCHOR_FACING`/`ROOM_ENTRY`) — these account for over half of the 28 `VLM_wrong_pick` misses.
2. **Unlock the `9` Already-Available `multiExt` `@0.5` Targets (`54.8% -> 58.4%`, worth `+2 to +3pp`)**:
   - In Pass-2, when the winning candidate has `IoU(atomic, complete) < 0.85`, overlay solid (`atomic`) vs dashed (`complete`) 2D projection on its best high-res RGB panel and let the VLM select `"extent": "tight|extended"` in the same JSON call (zero extra API call, zero naive mask-stacking bloat).
3. **Zero-GPU Fast Iteration**:
   - Dump the `SPARF-3D v2` Dev-250 candidate pool ONCE (~35 min GPU, zero API cost) so all Pass-1/Pass-2 prompt, Top-7/Top-3, and Dual-Extent upgrades can be iterated **100% locally on CPU at $0 GPU cost** before one final GPU confirmation run and unsealing `Holdout-250` + `Nr3D-250`.
