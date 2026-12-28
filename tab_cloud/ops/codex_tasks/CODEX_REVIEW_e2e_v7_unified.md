# CODEX_REVIEW_e2e_v7_unified (Independent Read-Only Adversarial Review)

- **Reviewer**: Independent Read-Only Adversarial Code Reviewer Subagent (`ddddebeb-692a-40ee-82c7-7003362eaa64`, substituting for local Codex CLI which hit its 5-hour quota until 04:06 AM, per user standing directive)
- **Date**: 2026-12-27
- **Target Plan**: `tab_cloud/ops/codex_tasks/PLAN_e2e_v7_unified.md`
- **Verdict**: **REVISE BEFORE BUILD — 7 Blocking Flaws (`B1–B7`) Identified & Resolved**

## Blocking Flaws Required to Fix in Build

1. **B1 (`--oracle_only` + `--dump_pool_dir` control-flow & anchor-stripping bug)**:
   - `e2e_harness_eval.py:2035` strips `anchor_classes` to `explicit_anchors` when `oracle_only=True`; fix to `explicit_anchors if (oracle_only and not dump_pool_dir) else anchor_classes` (and keep `'door'` for `ROOM_ENTRY` when `v7_fg_ranker=True`).
   - `e2e_harness_eval.py:2080` returns before `_dump_candidate_pool` (`2129`, `2187`); gate early exit to `if oracle_only and not dump_pool_dir: return ...`, and after `_dump_candidate_pool` return `status='oracle_only'` (with full oracle/attribution fields) when `oracle_only=True`, else `status='pool_dumped'` when `dump_pool_only=True`.
   - Extend `_dump_candidate_pool` (`1620–1632`) additively with optional `landmark_score`, `source_tier`, `is_soft_tier`, `fg_score`.

2. **B2 (Two-Tier Soft-Threshold `label_map` Isolation, `cls_cache` Namespacing, & `O(M^3)` Guard)**:
   - Keep `primary_frames_meta['label_map']` 100% isolated from `[soft_tier_thresh, thresh)` masks so `primary_clusters` are bit-for-bit identical to `E2E-v6.3`.
   - Gate soft-tier back-projection & unified `>= soft_tier_thresh` clustering AFTER primary clustering (`len(primary_clusters) <= soft_tier_trigger_max_base`, default `8`, `soft_max_masks_per_frame=12` cap).
   - Use unified `>= soft_tier_thresh` clustering (`tau_vc=min(tau_vc, 0.50)`, `min_covis=1`, `apply_mv_filter=False`) so cross-frame `0.48 + 0.32` straddlers form 2-frame clusters, then filter strictly by `iou_3d < 0.35` vs `primary_clusters` (NO `center inside primary AABB` rejection!), requiring `(n_frames >= 2 and mean_score >= 0.28)` OR `(mean_score >= 0.38)`, capped at `soft_tier_max_add=3`.
   - Namespace soft-tier cache key separately (`('v7_soft', cache_key, ...)`), leave all other `scan_class_clusters` call sites (including anchors) at `soft_tier_thresh=0.0`, and return `soft_novel_clusters` separately so it never suppresses `subtype_broad_union` or `m2_gate_ok` or evicts primary clusters.

3. **B3 (Anchor-Frustum Zoom Multi-Anchor Bridge & Early-Return Parity)**:
   - `select_anchor_frustum_zoom_frames` (`sparf_frustum.py:390`) expects a single 3D point `search_center`, NOT `anchor_clusters_by_cls`. Implement `select_v7_m2_expansion_frames` round-robin over up to 3 explicit anchor centers with disjoint `exclude_indices` + `select_complementary_expansion_frames` fallback, and fix `sparf_frustum.py:410` (`len(c2d) == 16` -> `np.asarray(c2d).size == 16`).
   - Only scan `explicit_anchors` before M2 when `v7_anchor_zoom_frames > 0 and expand_extra_frames > 0 and m2_gate_ok` (computed BEFORE `subtype_broad_union` appends), preserving exact `v6.3` control flow when V7 is off.

4. **B4 (Exact `sparf_factor_graph.py` API, Schema Adapter, `ROOM_ENTRY` Door Preservation, & Appearance-Only Guard)**:
   - Actual imports: `extract_spatial_cues`, `build_reference_frame`, `score_candidates_factor_graph`.
   - Flatten full `anchor_clusters_by_cls` (not just `explicit_anchors`) into `anchors_meta` (`{'label': acls, 'bbox': ac['bbox']}`) and `anchors_pts` so `'door'` works for `ROOM_ENTRY`.
   - If `len(base_clusters) <= max_clusters`, keep all unchanged; if `> max_clusters` and `not has_spatial_signal` (pure appearance query), fall back cleanly to `_rob_key` Top-`max_clusters` (zero reshuffling vs `v6.3`!).
   - When `has_spatial_signal`: lock top `v7_fg_base_keep` (default `6`, ablated `{4, 6}` on local dense rooms) by `_rob_key`, fill next slots by FG score (preferring NMS `iou < 0.45`), and final `mmr_slots=2` by bounded `fg_score + mmr_lambda * min(1.0, min_xy_dist / 3.0)` preferring `n_frames >= 2`. Attach `landmark_score`, `fg_score`, `fg_rank`, `robust_score` on shallow copies without mutating cached dicts.

5. **B5 (Strict 52-Key Legacy `cfg_sig` Backward Compatibility + Full V7 Manifest Hashing)**:
   - Compute `v7_enabled = any([args.soft_tier_thresh > 0.0, args.v7_anchor_zoom_frames > 0, args.v7_fg_ranker, args.v7_thinking_budget > 0])`.
   - When `not v7_enabled` and `args.arch == 'legacy'`, NEVER touch the 52-key `cfg_sig` (`test_01_legacy_52_key_cfg_sig_preserved` stays 100% green).
   - When `v7_enabled`, hash all V7 flags, `v7_code_sha256`, `cached_parse_sha256`, and `env_*` into `cfg_sig`, wire `--v7_thinking_budget` to `TAB_THINKING_BUDGET`, and auto-enable `TAB_USAGE_LOG` when non-zero-API.

6. **B6 (Sparse-Query `N=4 -> N=5` Cliff Guard & Stage-1 Telemetry)**:
   - Cap `--soft_tier_max_add 3`, deduplicate `m2_novel_clusters` against `base_clusters + soft_novel_clusters` (`iou_3d >= 0.35`), and log `primary_oracle_iou`, `pre_m2_oracle_iou`, `raw_oracle_iou`, `oracle_iou`, `best_oracle_source`, and `n_primary_clusters` so Stage 1 audits `avg_n_clusters <= 10.0` and `n_pushed_over_4` cleanly.

7. **B7 (Skip Redundant `0.30` 24-Frame Fallback When Soft-Tier Active)**:
   - Skip `e2e_harness_eval.py:1831` `thresh=0.30` re-scan when `0 < soft_tier_thresh <= 0.30`.
