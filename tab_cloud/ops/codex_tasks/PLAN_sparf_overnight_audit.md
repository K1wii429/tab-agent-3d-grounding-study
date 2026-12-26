# Codex Independent Review Request: SPARF-3D Overnight Code, Experimental Outputs & Next-Phase Route

## 1. Review Objective

Perform a strict, adversarial, **read-only** audit of the overnight `SPARF-3D` (Milestones M2–M4) codebase and full-split experimental artifacts, and issue an explicit **Go / Revise / Reject** verdict on the proposed next-phase research and engineering route.

Do NOT trust summary claims in `OVERNIGHT_REPORT_sparf3d.md` at face value — inspect the actual source code, unit tests, shell scripts, JSONL outputs, manifests, and usage logs directly.

## 2. Primary Files & Artifacts to Inspect

### Core Algorithm & Harness Code
- `TAB-Agent/agent/tools/sparf_frustum.py` (Pillar I: SE(3) submodular frustum coverage, anchor zoom, lexical hierarchy, shared-vision SAM 3)
- `TAB-Agent/agent/tools/sparf_superpoints.py` (Pillar II: hybrid mask-first + observed-surface part-whole forest, 2D tightness gate, winner zoom helper)
- `TAB-Agent/agent/tools/sparf_factor_graph.py` (Pillar III-A: reference-frame disentangled 3D spatial factor graph, Diversity NMS, metric table)
- `TAB-Agent/agent/tools/sparf_canonical_view.py` (Pillar III-B/C/D: canonical BEV, wide RGB context, multi-row RGB grid, Pass-2 pairwise verification, prompt/parser)
- `TAB-Agent/agent/tools/sparf_pipeline.py` (End-to-end GT-free orchestrator: Pillar I -> II -> III -> IV)
- `TAB-Agent/agent/client.py` (API client + newly added `TAB_THINKING_BUDGET` support)
- `tab_cloud/e2e_harness_eval.py` (`_run_sparf3d_query_wrapper`, CLI args, `--arch legacy` 52-key `cfg_sig` isolation)

### Tests, Scripts & Reports
- `tab_cloud/tests/test_sparf_m1.py`, `tab_cloud/tests/test_sparf_m2.py`, `tab_cloud/tests/test_sparf_m3.py`, `tab_cloud/test_r1_gpu_scripts.py`
- `tab_cloud/run_sparf3d_full250_dev.sh`, `tab_cloud/run_sparf3d_locked_val_300.sh`, `tab_cloud/run_sparf_m4_smoke20_hard.sh`
- `tab_cloud/ops/OVERNIGHT_REPORT_sparf3d.md`

### Raw Experimental Outputs (Verify Consistency & Integrity)
- `tab_cloud/results/results_sparf3d_full250_dev.jsonl` (+ `.manifest.json`, `usage_sparf3d_full250_dev.jsonl`) — M3 (1-pass, budget=512)
- `tab_cloud/results/results_sparf3d_v2_full250_dev.jsonl` (+ `.manifest.json`, `usage_sparf3d_v2_full250_dev.jsonl`) — M4 / v2 (2-pass, budget=1024)
- `tab_cloud/results/results_sparf3d_v2_locked_val_300.jsonl` (+ `.manifest.json`, `usage_sparf3d_v2_locked_val_300.jsonl`) — Split-V blind generalization
- `tab_cloud/holdout_data/scanrefer_locked_val_300.json` & `tab_cloud/holdout_data/scanrefer_locked_val_300_with_gt.json`
- Reference baselines for comparison: `tab_cloud/e2e_results/results_e2e_full250_v63.jsonl`, `tab_cloud/anno_250_with_gt.json`

## 3. Summary of Overnight Results Reported

- **Dev-250 (`N=250`)**:
  - `TAB-Official` (released / paper text): `Acc@0.5 = 45.20%` (113/250) / `46.4%`, `Acc@0.25 = 71.20%`, `mIoU = 0.4213`, `unique = 56.52%`, `multiple = 38.61%`.
  - `TAB-Base`: `Acc@0.5 = 41.20%` (103/250), `Acc@0.25 = 65.20%`, `mIoU = 0.3977`, `unique = 57.61%`, `multiple = 31.65%`.
  - `E2E-v6.3`: `Acc@0.5 = 42.40%` (106/250), `Acc@0.25 = 58.00%`, `mIoU = 0.3547`, `unique = 51.09%`, `multiple = 37.34%`, `Ora@0.5 = 52.80%`, `FG/Pass-1 Top-5 Rec = 84.8%`, `88.02 s/q`.
  - `SPARF-3D M3` (1-pass, `thinking_budget=512`): `Acc@0.5 = 34.00%` (85/250), `Acc@0.25 = 51.60%`, `mIoU = 0.3150`, `unique = 51.09%`, `multiple = 24.05%`, `Ora@0.5 = 54.40%`, `mExt@0.5 = 58.00%`, `17.59 s/q`.
  - `SPARF-3D v2 (M4)` (2-pass, `thinking_budget=1024`): `Acc@0.5 = 38.00%` (95/250), `Acc@0.25 = 53.20%`, `mIoU = 0.3415`, `unique = 55.43%`, `multiple = 27.85%`, `Ora@0.5 = 54.80%`, `mExt@0.5 = 58.40%`, `mean_OraIoU = 0.4994`, `FG Top-5 Rec = 89.8%`, `25.36 s/q`, peak VRAM `2.00 GB` mean / `3.76 GB` max.
- **Split-V (`Locked-Val-300`, blind GT-free input, zero tuning)**:
  - ALL `n=300`: `Acc@0.5 = 32.33%` (97/300), `Acc@0.25 = 52.67%`, `mIoU = 0.3100`, `27.33 s/q`.
  - Scene-Disjoint (`n=114`, 21 unseen scenes): `31.58%` (`mIoU = 0.3047`) vs Object-Disjoint (`n=186`, 113 Dev scenes): `32.80%` (`mIoU = 0.3133`) -> `-1.22pp` scene-generalization drop.
  - `unique` (`n=98`): `44.90%`; `multiple` (`n=202`): `26.24%`.
- **Sealed Splits**: `Split-T1 (Holdout-250)` and `Split-T2 (Nr3D-250)` untouched.

## 4. Proposed Next-Phase Route (Under Review)

1. Keep `Holdout-250` and `Nr3D-250` sealed; do NOT unseal until Dev-250 convincingly surpasses `E2E-v6.3 (42.40%)` and challenges `TAB-Official (45.20%)`.
2. **Offline Pool Dump (~35 min GPU, $0 API)**: Dump the `SPARF-3D v2` Dev-250 candidate pool (plus pre-rendered images / frames?) ONCE so backend reasoning upgrades can be iterated **100% locally on CPU at $0 GPU cost**.
3. **Zero-GPU Backend Reasoning Iteration (Target: Dev-250 `45%–48%`)**:
   - Dense-room `Top-5 -> Top-7` finalists & `Pass-2` 3-way verification (instead of only 2-way) so targets ranked 3rd in Pass-1 are not permanently lost.
   - Reference-frame counterfactual / dual-view verification on directional queries (`left/right/front/behind`).
   - Pass-2 inline Dual-Extent visual selection (`tight` vs `extended` overlay on winner's RGB panel) to unlock the `9` already-available `multiExt` `@0.5` targets (`54.8% -> 58.4%`) without naive mask-stacking bloat.
4. **Git Hygiene**: Clean up working tree (note `git status` shows deleted `AGENTS.md` inside `TAB-3D-Grounding-Project` and many untracked logs/tmp dirs) and commit clean code milestones after user approval.

## 5. Specific Review Questions Required in `CODEX_REVIEW_sparf_overnight_audit.md`

Please inspect the repository directly and answer ALL five dimensions rigorously:

1. **Code Quality, Bugs & Invariants**:
   - Any logic bugs, edge cases, silent fallbacks, or GT-leakage risks in `sparf_frustum.py`, `sparf_superpoints.py`, `sparf_factor_graph.py`, `sparf_canonical_view.py`, `sparf_pipeline.py`, `client.py`, or `e2e_harness_eval.py`?
   - Verify `--arch legacy` 52-key `cfg_sig` backward compatibility and `git status` anomalies (e.g., why `AGENTS.md` shows deleted in `TAB-3D-Grounding-Project`, untracked artifacts that must NOT be committed).
2. **Experimental & Statistical Integrity**:
   - Spot-check the actual JSONL files and manifests: are the reported numbers, deltas vs `TAB-Official`/`TAB-Base`/`E2E-v6.3`, token/speed telemetry, and `Split-V` unseen-scene claims completely accurate? Any hidden flaws (e.g., `run_id` mismatch between M3 and M4 manifests! Look closely at `run_id=2747a4fd45226a04` in both M3 and M4 — why did M3 and M4 share the exact same `run_id`?!)?
3. **True Root Cause of the `multiple` Gap (`27.85%` vs `E2E-v6.3 37.34%`)**:
   - Inspect `sparf_factor_graph.py`, `sparf_canonical_view.py`, `sparf_pipeline.py`, and failure cases in `results_sparf3d_v2_full250_dev.jsonl` vs `results_e2e_full250_v63.jsonl`.
   - Did we miss any **code-level bug or structural flaw** causing `multiple` to lose `-9.5pp` to `E2E-v6.3` despite higher `Ora@0.5` (`54.8%` vs `52.8%`) and higher `Top-5 Rec` (`89.8%` vs `84.8%`)? (Check e.g.: how Pass-2 selects `runner_up`, whether Pass-2 is flipping *correct* Pass-1 picks to *wrong* picks, whether `wide_rgb` / `rgb_strip` projection or `canon_bev` orientation has bugs, whether `client.py` `thinking_budget=1024` vs `max_tokens=1536` causes truncation, or whether `anchors_meta` / `explicit_anchors` normalization differs from `v6.3`!)
4. **Critique of the Proposed Next-Phase Route (Explicit Verdict: APPROVE / APPROVE WITH REVISIONS / REJECT)**:
   - Critically evaluate Step 2 (**Offline Pool Dump**): does `_dump_sparf_pool` in `sparf_pipeline.py` currently save what is needed to iterate on **online RGB renders** (`wide_rgb`, `rgb_strip`, `pair_rgb`, `multiExt` RGB overlays) locally on CPU where ScanNet RGB-D frames do NOT exist?! If not, what exact schema extension (e.g., saving per-candidate selected raw RGB frames + depth / crops / projection metadata inside the pool) is required BEFORE running a 35-min GPU dump?
   - Evaluate the 3 proposed backend upgrades (`Top-7 + 3-way Pass-2`, `directional counterfactual`, `Pass-2 dual-extent overlay`): which have genuine high ROI vs which risk adding noise/overfitting on Dev-250? Remember we must NOT overfit Dev-250!
5. **Actionable Revision Roadmap & Pre-Commit / Pre-GPU Gates**:
   - Provide a prioritized, concrete next-step execution order (what to fix first, what to test locally on existing logs/data before spending 1 minute of GPU, and clear Go/No-Go acceptance criteria before touching `Split-V` again or unsealing `Holdout-250`).
