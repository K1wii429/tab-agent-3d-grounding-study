# PLAN: Unified Single-Pipeline Architecture E2E-v7 (Route C -> Route B Synthesis)

- **Task ID**: `e2e_v7_unified`
- **Date**: 2026-12-27
- **Author**: Antigravity (Coordinator) -> Submitted to Codex for Rigorous Read-Only Plan Review
- **Upstream Verdict Basis**: `CODEX_REVIEW_post_e2_route_selection.md` (Route C -> Route B, with D0–D3 completed and passed!)
- **Goal**: Build ONE clean, publishable, non-ensemble training-free 3D Visual Grounding pipeline (`E2E-v7`) on top of `tab_cloud/e2e_harness_eval.py` that:
  1. Lifts Dev-250 `kept_oracle@0.5` from `132/250 (52.80%)` to **`>= 147/250 (58.80%+)`** (clearing Codex's exact mathematical feasibility threshold for beating `TAB-Official 46.4%` = `117/250` at `~80%` conversion), verified **FIRST** via a ~25-minute `--oracle_only` GPU check (`0` API calls) before spending VLM tokens.
  2. Preserves `E2E-v6.3`'s proven **`~80%` holistic camera-aligned dual-view VLM backend** (`105/132 = 79.55%` pre-refine, `+7/-0 p=0.0156` from `dual_view_verify`, `+2/-0` from `core_refinement`), just independently re-validated on `sparf_pool_v2_dev250` in D3 (`+8/-0, exact McNemar p=0.0078` DualView; `+10/-1, p=0.0117` SingleView; `10/10` control retention).
  3. Transfers with frozen hyperparameters to `Split-V (Locked-Val-300)`, `Suite-B (Holdout-250, 0 scene overlap with Dev-250)`, and `Suite-C (Nr3D-250)` under a transparent split-exposure ledger and audited VLM token/call budget.

---

## 1. Completed D0–D3 Evidence Summary (Verified Locally at 0 GPU)

1. **D0 (Pool-Prediction Reconciliation)**:
   - `anno_250_with_gt == frozen_pool_dev250 == sparf_pool_v2_dev250` on `250/250` scenes.
   - Contingency table (`atomic >= 0.50`): `both=108 | frozen_only=24 | sparf_only=29 | neither=89` (`Union=161/250 = 64.40%`).
   - `E2E-v6.3` (`106/250 = 42.40%`): `105` hits from `frozen_pool` (`105/132 = 79.55%`), `1` hit (`idx=1`, `0.406 -> 0.516`) lifted from outside the 132 pool by `core_refinement`.
   - From `results_e2e_full250_v63.jsonl`: **`raw_oracle@0.5 = 138/250 (55.20%)` -> `kept_oracle@0.5 = 132/250 (52.80%)`**. `rank_clusters_monotonic_augment` (`base_keep=10, max_clusters=14`) directly dropped **`6` dense-room `multiple` hits** (`idx=68, 72, 122, 126, 158, 195`, all `n_raw=27..43`, `raw_oracle=0.50..0.91`)!
   - `Low-count misses (n_raw <= 5 & raw_ora < 0.50) = 32` queries, while `zero_cluster == 1` — meaning `e2e_harness_eval.py`'s `thresh=0.30` fallback (`if not raw_clusters:` line 1831) only fired on `1/250` queries!
2. **D1 (Code-Level Attribution)**:
   - **`frozen_only (24)`**: Only `3/24` were zero-recall in SPARF; `21/24` came from `sparf_superpoints.py` (`stride=4` 4cm coarse superpoints + `seed_thresh=0.42` + voxel-level mask trimming lines 1152–1197 causing `11` shrunk/partial boxes + `8` superpoint wall/table bleed or extent inversions). **Conclusion**: Keep `e2e_harness_eval.py`'s full-pixel view-consensus 3D clustering (`view_consensus.py`, `erode_mask_px=0`, `bbox_q=[0,100]`); do **NOT** replace it with 4cm superpoints!
   - **`sparf_only (29)`**: `syn=0` and `resc=0` on `29/29`, `f_cls == s_cls` on `29/29`! The real causes were:
     - `10/29`: Dense rooms (`nF=14`, `nS=17..55`) where `E2E-v6.3`'s `base_keep=10, max_clusters=14` truncated GT before VLM (`6` already in `raw_clusters`, `4` from lower threshold/clustering).
     - `9/29`: Low-contrast / occluded objects missed at `thresh=0.45` (`end table`, `door`, `pillow`, `cabinet`, `cart`, `footrest`) recovered by `soft_thresh=0.22` + anchor zoom (`3` with `zoom=1`).
     - `10/29`: Clustering boundary differences (3 over-merged, 7 under-segmented in `frozen_pool`).
3. **D2 (Top-K & Split-Exposure Ledger)**:
   - Expanding SPARF ranking limit `K=6 -> K=12` lifts `Ora@0.5_in_fin` from `125/137 (91.24%)` to `133/137 (97.08%, multiple 78/82 = 95.12%, avg_M=7.81)`.
   - Split-exposure ledger established: `Dev-250` (115 scenes), `Split-V Locked-Val-300` (300 q, 134 scenes, 113 overlap; ran M4 once), `Suite-B Holdout-250` (250 q, 26 scenes, **0 scene overlap**; ran E2E-v6.3 once, never tuned), `Suite-C Nr3D-250` (250 q, 99 scenes, 81 overlap; ran E2E-v6.3 once, never tuned).
4. **D3 (Zero-GPU Backend Transplant Diagnostic — PASSED)**:
   - On 40 hard queries of `sparf_pool_v2_dev250` (`12 Finalist_drop + 12 v6.3-win VLM_miss + 6 other VLM_miss + 10 controls`, where `SPARF-E2 v3.1` scored `10/40 = 25.00%`):
     - `D3 DualView`: **`18/40 = 45.00%` (`+8/-0`, exact McNemar `p=0.0078`, `10/10` controls preserved!)**
     - `D3 SingleView`: **`19/40 = 47.50%` (`+10/-1`, exact McNemar `p=0.0117`)**

---

## 2. Exact Proposed E2E-v7 Modifications (Minimal, Modular, Feature-Flagged, Zero Regression by Construction)

All changes live cleanly inside existing modules (`tab_cloud/e2e_harness_eval.py`, `TAB-Agent/agent/tools/view_consensus.py`, plus a small helper module `TAB-Agent/agent/tools/v7_frontend.py` if cleaner) behind explicit CLI flags so `E2E-v6.3` behavior remains **100% bit-for-bit reproducible** when flags are off.

### Module V7-1: Single-Pass Two-Tier Soft-Threshold Rescue (Zero Extra Base-Frame SAM3 Pass!)
- **Problem**: `e2e_harness_eval.py` runs SAM3 at `thresh=0.45` (`scan_class_clusters`, line 1819) and only tries `thresh=0.30` if `len(raw_clusters) == 0` (`1/250` queries!), leaving `32` low-count misses (`n_raw <= 5`) unrescued.
- **Design** (`--soft_tier_thresh 0.25 --soft_tier_min_frames 2 --soft_tier_min_score 0.35 --soft_tier_max_add 4`):
  1. Inside `scan_class_clusters` (when `soft_tier_thresh > 0` and `soft_tier_thresh < thresh`), invoke `segment_mask(..., thresh=soft_tier_thresh)` **ONCE** per frame (same SAM3 forward pass cost!).
  2. Partition returned masks per frame strictly into:
     - **Primary masks**: `score >= thresh` (`0.45`) -> clustered via the **exact unchanged** `cluster_masks_view_consensus` pipeline to produce `primary_clusters` (bit-for-bit identical to `E2E-v6.3`, guaranteeing **zero perturbation** of existing high-confidence clusters!).
     - **Soft-tier masks**: `score >= soft_tier_thresh` (`0.25`) -> clustered independently ONLY when `len(primary_clusters) <= soft_tier_trigger_max_base` (default `8`) OR unconditionally for dense rooms if capped? **Question for Codex**: Should soft-tier clustering run whenever `len(primary_clusters) <= 8` (avoiding noise in 30-chair rooms!) or on all queries? Our default proposal: trigger soft-tier clustering when `len(primary_clusters) <= 8` (targets `unique` + sparse `multiple` misses without adding false positives in 40-chair rooms!).
  3. Filter soft-tier clusters strictly:
     - Reject any soft cluster overlapping an existing primary cluster (`3D IoU >= 0.35`, or center inside primary AABB).
     - Require `n_frames >= soft_tier_min_frames` (`2`) OR `mean_score >= soft_tier_min_score` (`0.35`).
     - Tag with `is_soft_tier=True`, keep top `soft_tier_max_add` (`4`), and append strictly **monotonically** in unused slots (never evicting primary clusters!).
- **Also enable existing `--subtype_broad_union`** (already implemented at `e2e_harness_eval.py:1872-1893`, disabled in `run_e2e_v63.sh` — directly covers `end table -> table` on `idx=155, 246` and `bookshelf -> shelf`!).

### Module V7-2: Anchor-Frustum Guided Expansion (Replaces Blind Pose Expansion When Explicit Anchors Exist)
- **Problem**: `e2e_harness_eval.py` M2 expansion (`expand_extra_frames=12`, lines 1916–1963) only triggers when `len(base_clusters) <= m2_trigger_max_base` (`5`), and picks expansion frames purely by global pose diversity (`select_complementary_expansion_frames`), ignoring where the query's anchor actually sits!
- **Design** (`--v7_anchor_zoom_frames 8 --v7_anchor_zoom_radius 2.5`):
  1. Scan `anchor_clusters_by_cls` **BEFORE** M2 expansion (moving block `#4` at line 2033 above M2 expansion at line 1916 — zero extra GPU cost, identical anchor scan!).
  2. When `explicit_anchors` were found in `anchor_clusters_by_cls` AND M2 gate triggers (`len(base_clusters) <= m2_trigger_max_base`, raised cleanly from `5` -> `6` or kept at `6`), select up to `v7_anchor_zoom_frames` (`8`) unvisited frames whose camera frustum intersects the 3D sphere around the grounded explicit anchor(s) (reusing pure-CPU `<5ms` `select_anchor_frustum_zoom_frames` from `TAB-Agent/agent/tools/sparf_frustum.py`), falling back to `select_complementary_expansion_frames` for any remaining frame quota up to `expand_extra_frames` (`12`).
  3. Keep `m2_novel_clusters` strictly monotonic (`select_monotonic_with_m2`) so zero primary clusters are ever displaced.

### Module V7-3: Query-Aware Spatial Factor-Graph Top-14 Selector (Fixes Dense-Room `max_clusters=14` Drops!)
- **Problem**: On `E2E-v6.3`, `raw_oracle@0.5 = 138/250 (55.20%)` dropped to `132/250 (52.80%)` because `rank_clusters_monotonic_augment` locked `base_keep=10` slots purely by `_rob_key = (n_frames, mean_score, n_pts)`, leaving only `4` slots for anchor/spatial candidates in 27–43 chair rooms (`idx=68, 72, 122, 126, 158, 195` ALL dropped!).
- **Design** (`--v7_fg_ranker --v7_fg_base_keep 4 --max_clusters 14`):
  1. Only activates when `len(base_clusters) > max_clusters` (`14`)! For every query with `<= 14` clusters (~88% of Dev-250!), ALL clusters are kept unchanged (**zero risk of regression on sparse/medium rooms!**).
  2. When `len(base_clusters) > max_clusters` (`14`):
     - Lock top `v7_fg_base_keep` (`4`) clusters by `_rob_key` (high-confidence multi-view safety floor).
     - Score ALL remaining raw clusters using `TAB-Agent/agent/tools/sparf_factor_graph.py` (`parse_spatial_cues` + `build_canonical_reference_frame` + `score_candidates_factor_graph`: explicit anchor surface proximity + directional/ordinal/between cues + multi-view confidence!) plus mild spatial-diversity MMR (`mmr_lambda=0.10`) for the last `2` slots so opposite ends of 35-chair rooms are always represented.
     - Keep top `max_clusters` (`14`) total — exact same VLM candidate cap as `E2E-v6.3`!
  3. **0-GPU Offline Unit & Real-Data Check**: We can verify V7-3's ranking recovery on `sparf_pool_v2_dev250`'s dense rooms (`n_loci > 14`) BEFORE renting any GPU!

### Module V7-4: Proven E2E-v6.3 Backend + Conservative Multi-Anchor Table + Budget Telemetry
- Keep `E2E-v6.3`'s proven backend unchanged by default (`direct_finalist_max_n=4`, `shortlist_max_k=3`, `shortlist_pad_min=2`, `no_tiebreak=True`, `dual_view_verify=True`, `dual_view_min_clusters=5`, `core_max_orig_frames=2`, `no_floor_ground=True`).
- Add optional `--v7_thinking_budget` (default `0` for `v6.3` parity, or `2048` if needed for predictable cost/latency) and mandatory per-call `TAB_USAGE_LOG` + `run_id` manifest hashing all new V7 flags (`B1` parity!).
- **Do NOT** change `gt_b4_harness.py`'s proven prompts blindly before checking if `v7` frontend + `v6.3` backend already hits `46.5%–50%`! Keep V7-4's backend pure `v6.3` in the first GPU run so the ablation ladder is **100% clean**:
  - `E2E-v6.3` (`42.40%`) -> `E2E-v7 (V7-1 + V7-2 + V7-3 frontend + exact v6.3 backend)`!
  - Optional post-pool 0-GPU backend ablation (`v7` pool dumped via `--dump_pool_dir` during the GPU run!) can then test multi-anchor table / dual-view threshold tuning at **0 GPU cost**!

---

## 3. Staged Verification & GPU Execution Protocol (Minimizing GPU Spend)

1. **Stage 0 (Local CPU, 0 GPU)**:
   - Codex reviews this plan (`CODEX_REVIEW_e2e_v7_unified.md`).
   - Antigravity resolves any blocking flaws and issues `CODEX_TASK_e2e_v7_unified.md`.
   - Codex implements V7-1/V7-2/V7-3/V7-4 + comprehensive CPU unit tests (`tab_cloud/tests/test_e2e_v7_unified.py`) + launch scripts (`run_e2e_v7_oracle250.sh`, `run_e2e_v7_dev250.sh`) with pure LF line endings.
   - Antigravity runs full `unittest` suite in `tabenv` + dry-run CLI check + verifies zero behavioral change when V7 flags are off (exact backward compatibility with `v6.3`).
2. **Stage 1 (AutoDL GPU — Oracle-Only Gate, ~25 min, $0 VLM API cost!)**:
   - Run `E2E-v7` with `--oracle_only --cached_parse cached_parse_dev250_v2.jsonl --dump_pool_dir e2e_results/v7_pool_dev250` on Dev-250 (`0` VLM API calls!).
   - **Hard Go/No-Go Gate**:
     - Inspect `raw_oracle@0.5`, `kept_oracle@0.5`, per-module attribution (`primary` vs `soft_tier` vs `subtype_union` vs `anchor_zoom` vs `fg_ranker`), and mean `n_clusters`.
     - **GO to full Dev-250 VLM** ONLY IF `kept_oracle@0.5 >= 145/250 (58.00%)` (target `>= 147/250 = 58.80%`) with `avg_n_clusters <= 10.0` (no candidate explosion!).
3. **Stage 2 (Dev-250 Full E2E-v7 Run + Mandatory Audit)**:
   - Run full `E2E-v7` on Dev-250 (or directly on the dumped `v7_pool_dev250` + GPU `core_refinement` / online `run_e2e_v7_dev250.sh`).
   - Report full `float64` metrics + scene-clustered 95% CI + exact paired McNemar vs `E2E-v6.3 (42.40%)` and `TAB-Base (41.20%)` + mandatory deltas vs `TAB-Official (45.20% released / 46.4% paper)` + exact token/call budget comparison!
4. **Stage 3 (Frozen Confirmatory Multi-Split Evaluation)**:
   - Freeze ALL hyperparameters from Stage 2 (ZERO tuning on confirmatory splits!).
   - Run `E2E-v7` on:
     - `Suite-B (Holdout-250, 26 scenes, 0 overlap with Dev-250)` — true unseen-scene generalization!
     - `Split-V (Locked-Val-300)` — larger ScanRefer val verification!
     - `Suite-C (Nr3D-250)` — cross-dataset language generalization!

---

## 4. Specific Questions for Codex Review (`CODEX_REVIEW_e2e_v7_unified.md`)

Please inspect `tab_cloud/e2e_harness_eval.py`, `TAB-Agent/agent/tools/view_consensus.py`, `TAB-Agent/agent/tools/sparf_frustum.py`, and `TAB-Agent/agent/tools/sparf_factor_graph.py` directly (do NOT touch `e2e_results/frozen_pool_dev250` or `sparf_pool_v2_dev250` directories since your read-only sandbox ACL blocks those data dirs!) and review:

1. **V7-1 Two-Tier Soft-Threshold Clustering (`scan_class_clusters`)**:
   - Check `scan_class_clusters` (`e2e_harness_eval.py:1227`) and `cls_cache` caching keys! If `scan_class_clusters` caches results by `(scene, cls, thresh, ...)`, could running `soft_tier_thresh=0.25` corrupt or invalidate `cls_cache` or change `anchor_clusters` scans? What exact cache-key & mask-filtering contract prevents any regression on primary (`>= 0.45`) clusters?
   - Is clustering soft-tier masks (`0.25..0.45`) separately better, OR clustering ALL `>= 0.25` masks and keeping only clusters that don't overlap primary clusters (`IoU < 0.35`)? (Think carefully: an object detected at `0.48` in Frame 1 and `0.32` in Frame 2 might ONLY reach `n_frames >= 2` if `0.48` and `0.32` can form a cluster together — whereas separating them strictly could leave `0.32` as a 1-frame orphan!)
2. **V7-2 Anchor-Before-M2 Reordering & `select_anchor_frustum_zoom_frames`**:
   - Check lines `1916–2055` of `e2e_harness_eval.py`: moving anchor scanning (`block #4`) before M2 expansion (`1916`) — what happens when `raw_clusters` is empty (`return` at line 1970)? And how does `select_anchor_frustum_zoom_frames` (`sparf_frustum.py`) handle `anchor_clusters_by_cls` format vs `anchors_meta` format?
3. **V7-3 Spatial Factor-Graph Top-14 Selector**:
   - Check `sparf_factor_graph.py` inputs (`clusters`, `anchors_meta`, `pts_scene`, `cues`, `ref_frame`): does `e2e_harness_eval.py` have `pts_scene` fused BEFORE `select_monotonic_with_m2`, or is `pts_scene` fused later? Verify exact execution order and any schema mismatch!
   - Also check whether `v7_fg_base_keep=4` risks dropping any of `E2E-v6.3`'s existing hits in the `~25` dense queries (`n_raw > 14`) vs `v7_fg_base_keep=6`!
4. **Stage 1 `--oracle_only` + `--dump_pool_dir` Compatibility**:
   - Check if `e2e_harness_eval.py` supports `--oracle_only` AND `--dump_pool_dir` together cleanly (look at lines 2080–2100: `if oracle_only: return ...` currently returns BEFORE `_dump_candidate_pool` at line 2190!!). Flag exact control-flow ordering needed so Stage 1 can simultaneously audit `kept_oracle@0.5` AND dump the lossless `v7` pool if desired!
5. **Scientific Rigor & Budget Parity**:
   - Are there any hidden Dev-250 overfitting risks, unintended compute blowups (e.g., SAM3 runtime per query), or missing unit tests we must include in `CODEX_TASK_e2e_v7_unified.md`?
