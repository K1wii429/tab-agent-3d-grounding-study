# PLAN: Post-Stage E-2 Comprehensive Route Review & Architecture Selection

- **Task ID**: `post_e2_route_selection`
- **Date**: 2026-12-26
- **Author**: Antigravity (Coordinator) -> Requested by User for Codex Holistic Audit
- **Target Venue & Goal**: Top-tier venue (EMNLP / CVPR / ICCV class) zero-shot / training-free 3D Visual Grounding. Must decisively beat `TAB-Official` (`45.20%` released / `46.4%` paper on Dev-250) with a clean, generalizable, non-hacky single architecture that transfers cleanly to untouched `Split-V (Locked-Val-300)`, `Holdout-250`, and `Nr3D-250` under equal VLM budget (`api:qwen3.5-35b-a3b`).

---

## 1. Hard Empirical Evidence Base (All Verified on Disk)

### 1.1 Full Dev-250 Benchmark Ledger (n=250, 115 ScanNet scenes, same VLM `api:qwen3.5-35b-a3b`)

| System | Acc@0.5 | Acc@0.25 | mIoU | unique (92) | multiple (158) | Upstream Ora@0.5 | Ora->Acc Conv. | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| TAB-Official (released) | 45.20% (113) | 71.20% | 0.4213 | 56.52% | 38.61% | - | - | Paper text reports 46.4% |
| TAB-Base (our repro) | 41.20% (103) | 65.20% | 0.3977 | 57.61% | 31.65% | - | - | `tab_cloud/offline_eval_audit.py` |
| **E2E-v6.3** (`e2e_harness_eval.py` + `run_e2e_v63.sh`) | **42.40% (106)** | 58.00% | 0.3547 | 51.09% (47) | **37.34% (59)** | 52.80% (132) | **80.30%** (mult: **70.24%**) | SAM3, 24+12 frames, `erode=0`, VLM shortlist (`max_clusters=14`) + dual-view verify |
| SPARF-3D v2 (M4, online GPU) | 38.00% (95) | 53.20% | 0.3415 | 55.43% (51) | 27.85% (44) | 54.80% (137) | 69.34% | SAM3 16f + zoom, Factor-Graph Top-5 + Pass-2 |
| **SPARF-E2 v3.1** (`sparf_backend_v3.py`, 0 GPU offline) | **37.60% (94)** | 54.00% | 0.3396 | 54.35% (50) | 27.85% (44) | **54.80% (137)** | **68.61%** (mult: **53.66%**) | 95% CI `[31.13%, 44.20%]`; 418 API calls (1.67/q), `p2_flips=+0/-1`, `P1_only=38.00%` |

- Also note: On `Split-V (Locked-Val-300)`, SPARF-3D v2 M4 scored `32.33%` (unadjusted; untouched since then). `Holdout-250` and `Nr3D-250` remain 100% sealed.

### 1.2 Exact Failure Waterfall of SPARF-E2 v3.1 (n=250)

- `HIT`: `94/250` (`unique=50`, `multiple=44`)
- `VLM_wrong_pick` (GT >= 0.50 IS in Top-6 finalists, VLM picked wrong): `31/250` (`unique=5`, `multiple=26`; by frame mode: `PROXIMITY_ONLY=16`, `ANCHOR_FACING=14`, `ROOM_ENTRY=1`)
- `Finalist_drop` (GT >= 0.50 IS in pool, dropped outside Top-6 by Factor Graph): `12/250` (`unique=0`, `multiple=12`)
- `Extent_only_miss` (atomic < 0.50, complete >= 0.50): `9/250` (`unique=2`, `multiple=7`)
- `Upstream_pool_miss` (both atomic & complete < 0.50): `104/250` (`unique=35`, `multiple=69`)

### 1.3 Three Falsified Hypotheses from Stage E-2

1. **E2-D Dual-Extent VLM Selector (Falsified)**:
   - On `sparf_pool_v2_dev250`, `Oracle@0.5(atomic) = 137/250 (54.80%)` vs `Oracle@0.5(complete) = 113/250 (45.20%)`.
   - `atomic_only >= 0.50 = 33` vs `complete_only >= 0.50 = 9` (3.67:1 against `complete`, requiring `> 78.6%` single-crop 2D accuracy just to break even). Applying `complete` to E2 v3.1's 94 hits drops Acc@0.5 from `37.60%` to `31.20%` (`-6.40pp`).
2. **Pass-2 Anti-Flip Re-verification (Falsified)**:
   - Triggered on `161/250 (64.4%)` queries, costing ~320k input + ~200k output tokens, yielding **`0` constructive flips and `1` destructive flip (`-1` net)**; Pass-1 alone scored `95/250 (38.00%)`.
3. **Top-6 / Top-8 Factor-Graph Funnel vs Holistic VLM Shortlisting (Structural Gap)**:
   - On `sparf_pool_v2_dev250`, Factor-Graph Top-6 drops `12/82 (14.6%)` of `multiple` oracle targets before the VLM ever sees them, and the remaining `70` only convert at `44/70 = 62.9%` (`44/82 = 53.66%` overall multiple conversion).
   - Meanwhile, `E2E-v6.3` (`e2e_harness_eval.py`) shows up to `14` candidates (`--max_clusters 14`) on its floorplan + numbered gallery, lets the VLM itself shortlist (`--shortlist_max_k 3`), and runs dual-view verification (`--dual_view_verify`), achieving **`80.30%` overall conversion (`106/132`) and `70.24%` `multiple` conversion (`59/84`)**!

### 1.4 Upstream Pool Complementarity & Box Shrinkage Diagnosis

- Paired diff `SPARF-E2 v3.1` vs `E2E-v6.3`: `both=71`, `E2_only=+23`, `v6.3_only=-35` (McNemar `p=0.1480`; union of predictions alone is `129/250 = 51.60%`!).
- Of the `35` queries where `E2E-v6.3` beat `SPARF-E2`:
  - `18` are `upstream_pool_miss` in `sparf_pool_v2`, of which **11 are `0.30..0.49` near-misses** (only 1 is `0.00` zero-recall!), 3 are `extent_comp_ok`, 3 are `0.05..0.29`.
  - `5` are `finalist_drop` (dropped by Factor Graph Top-6).
  - `12` (`11 multiple`) are `VLM_wrong_pick`.
- Across all 250 queries in `sparf_pool_v2_dev250`:
  - `Oracle@0.25 = 203/250 (81.20%)`, with **`56` queries stuck in `[0.30, 0.49]`**!
  - Median volume ratio `V_atom / V_gt = 0.881` (`p25 = 0.625`) — `SPARF` 16-frame lifting + mask erosion/filtering systematically under-estimates 3D object extents compared to `E2E-v6.3` (`k_frames=24 + expand_extra_frames=12`, `erode_mask_px=0`, `bbox_q=[0,100]`, `fallback_coarse_frames=64`).
- Pool-level Oracle@0.5 comparison on Dev-250:
  - `frozen_pool_dev250` (`e2e_harness_eval.py` SAM3 pool): `132/250 (52.80%)` (`unique=48/92=52.17%`, `multiple=84/158=53.16%`)
  - `sparf_pool_v2_dev250` (`sparf_pipeline.py` SAM3 pool): `137/250 (54.80%)` (`unique=55/92=59.78%`, `multiple=82/158=51.90%`)
  - **Union (`frozen_pool + sparf_pool_v2`)**: **`161/250 (64.40%)`** (`unique=60/92=65.22%`, `multiple=101/158=63.92%`, `frozen_only=+24`, `sparf_only=+29`)!

---

## 2. Candidate Strategic Routes for Codex to Audit, Critique & Synthesize

We ask Codex to inspect the actual codebase (`tab_cloud/e2e_harness_eval.py`, `TAB-Agent/agent/tools/sparf_pipeline.py`, `TAB-Agent/agent/tools/sparf_3d_lift.py`, `TAB-Agent/agent/tools/sparf_factor_graph.py`, `TAB-Agent/agent/tools/sparf_backend_v3.py`, `tab_cloud/eval_sparf_stage_e.py`) and evaluate the following candidate routes — OR propose a superior unified Route D if warranted:

### Route A: Backend Transplant Only (0 GPU Offline First)
- Keep `sparf_pool_v2_dev250` (`Ora@0.5 = 54.80%`, 137/250) unchanged.
- Replace SPARF's Factor-Graph Top-6 pruning + Canonical BEV + Pass-2 backend with `E2E-v6.3`'s higher-converting holistic backend (up to 14 candidates visible on BEV/floorplan + numbered gallery -> VLM-driven shortlist -> dual-view verification, or single-pass holistic VLM).
- **Upside**: 100% 0-GPU testable immediately; isolates whether the `-11.7pp` conversion gap is purely backend design. If conversion jumps `68.6% -> 80%`, expected Dev-250 `Acc@0.5 ≈ 43.5%–44.5%`.
- **Risk / Ceiling**: Even at 80% conversion on 137 oracle queries, `0.80 × 54.8% = 43.8%` — STILL mathematically trapped below `TAB-Official` (`45.20%` released / `46.4%` paper)!

### Route B: Unified Single-Pipeline Upstream Upgrade + High-Conversion Backend (First-Principles Synthesis)
- **Do NOT** hack together two redundant SAM3 pipelines (`frozen_pool` + `sparf_pool`) as a bloated ensemble!
- Instead, diagnose *from code inspection* the exact upstream differences between `e2e_harness_eval.py` (`frozen_only=+24`) and `sparf_pipeline.py` (`sparf_only=+29`) so ONE clean, principled upstream proposal stage captures most of the `64.40% (161/250)` union ceiling:
  - What gives `e2e_harness_eval.py` its `+24` wins? (e.g., `k_frames=24 + expand_extra_frames=12`, `erode_mask_px=0`, `bbox_q=[0,100]`, `fallback_coarse_frames=64`, core-box refinement vs SPARF's 16 frames + erosion/SOR/clustering?)
  - What gives `sparf_pipeline.py` its `+29` wins? (e.g., lexical synonym expansion / rescue branch, anchor-guided view selection, multi-prompt scoring?)
  - Can we ALSO test **0-GPU scene-point-cloud (`pts_scene`) region-snapping / extent completion** on the `56` `[0.30, 0.49]` near-miss boxes locally first (using `sparf_pool_v2_dev250` which already stores 120k `pts_scene` points per scene!) to see how many of the 56 near-misses can be recovered purely geometrically?
- Pair this unified ~60–64% Oracle@0.5 upstream stage with the **winning holistic VLM backend** (validated first at 0 GPU on `sparf_pool_v2_dev250` and `frozen_pool_dev250`, where we can even test a 0-GPU upper-bound oracle-pool proxy by merging local pools purely as a diagnostic before investing GPU hours in the clean single-pipeline implementation!).
- **Upside**: Single clean, publishable architecture; realistic target `47%–51%` on Dev-250 (decisively beating `TAB-Official` `45.20% / 46.4%`), clear ablation story (Upstream Recall/Geometry + Holistic VLM Reasoning without brittle heuristic pruning).
- **Risk**: Requires 1 GPU run on AutoDL after 0-GPU backend & geometry verification to build the unified upstream pool and validate on `Split-V (Locked-Val-300)` + `Holdout-250` + `Nr3D-250`.

### Route C: Pivot Back to `e2e_harness_eval.py` (E2E-v6.3 -> v7) & Cherry-Pick Only Proven SPARF Components
- Acknowledge honestly that `E2E-v6.3` (`42.40%`) already outperforms `SPARF-3D v2` (`38.00%`) and `SPARF-E2 v3.1` (`37.60%`) by `+4.4pp / +4.8pp`, with much higher `multiple` accuracy (`37.34%` vs `27.85%`).
- Make `e2e_harness_eval.py` the primary codebase backbone and port ONLY the strictly proven SPARF gains into it (e.g., SPARF's `+29` upstream recall mechanisms: lexical synonym rescue, anchor-seeded zoom, plus clean multi-anchor metric table / canonical reference orientation ONLY if 0-GPU A/B proves positive on `frozen_pool_dev250`!).
- **Upside**: Starts from `42.40%` instead of `37.60%`; avoids throwing away `E2E-v6.3`'s proven `80.3%` VLM conversion engine; lowest engineering risk and cleanest ablation ladder (`TAB-Base 41.2% -> E2E-v6.3 42.4% -> v7 46–50%`).
- **Risk**: Need to ensure paper framing stays crisp and novel (not just incremental hyperparameter tuning on TAB-Agent).

---

## 3. Specific Questions Codex MUST Answer in `CODEX_REVIEW_post_e2_route_selection.md`

Please inspect the actual source code in this repository before answering (do not guess from the summary alone):

1. **Exact Code-Level Root Cause of the Two Gaps**:
   - Inspect `tab_cloud/e2e_harness_eval.py` vs `TAB-Agent/agent/tools/sparf_pipeline.py` & `sparf_3d_lift.py`: what exact code mechanisms explain (a) `frozen_only=+24` (box shrinkage / 56 near-misses) and (b) `sparf_only=+29` (especially `unique` `59.78%` vs `52.17%`)?
   - Inspect `e2e_harness_eval.py`'s VLM adjudication (prompt, visual layout, shortlist, dual-view verify) vs `sparf_backend_v3.py` & `sparf_factor_graph.py`: WHY does `E2E-v6.3` convert `80.30%` (`70.24%` multiple) while `SPARF-E2 v3.1` converts only `68.61%` (`53.66%` multiple)? Identify the exact failure mechanisms (e.g., Top-6 FG pruning, visual clutter, prompt structure, camera/BEV alignment, shortlisting vs forced single-shot choice).
2. **Composite Route Verdict (Route A vs Route B vs Route C vs Hybrid)**:
   - Which route (or staged combination, e.g., 0-GPU diagnostic Phase 1 -> unified single-pipeline Phase 2) offers the **highest expected publication-grade Acc@0.5 AND strongest scientific novelty/generalization** for top-tier submission?
   - Explicitly flag any hidden traps (overfitting to Dev-250, data leakage to `Split-V`/`Holdout`/`Nr3D`, ensemble/compute bloat reviewers would reject, or sunk-cost fallacy on SPARF components that didn't beat `E2E-v6.3`).
3. **0-GPU Offline Verification Sequence (Before Any AutoDL Spend)**:
   - Design the exact minimal 0-GPU experiment matrix we should run locally on `sparf_pool_v2_dev250` and `frozen_pool_dev250` (including whether scene-point-cloud snapping on the 56 near-misses is geometrically sound or prone to wall/floor bleed) with sharp Go/No-Go decision criteria before renting a GPU.
4. **Paper Story & Novelty Assessment**:
   - How should the winning unified method be framed scientifically (1-paragraph crisp method identity + 3 core verifiable claims) so it reads as a genuine, principled research contribution rather than engineering tuning on TAB-Agent?
