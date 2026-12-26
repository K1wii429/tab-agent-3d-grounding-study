# CODEX_TASK_sparf_b1b5_pool_v2: Fix B1–B5 Blocking Flaws & Implement Faithful `sparf_pool_v2` CPU Replay

## 1. Objective

Implement **Stage B (Reproducibility & Logging Corrections)** and **Stage C (Faithful CPU-Only `sparf_pool_v2` Replay Contract)** directly addressing every blocking flaw (B1–B5) and high-priority engineering risk identified in `tab_cloud/ops/codex_tasks/CODEX_REVIEW_sparf_overnight_audit.md`.

Do **NOT** implement new backend reasoning heuristics (`Top-7`, 3-way Pass-2, counterfactual prompting, dual-extent VLM selector) in this task — this task is strictly **foundational engineering hardening + faithful `sparf_pool_v2` replay + full regression tests** so all subsequent CPU ablations are 100% reproducible and zero-bug.

## 2. File Boundaries (Strict Whitelist)

### Allowed to Create / Modify
- `TAB-Agent/agent/client.py`
- `TAB-Agent/agent/tools/sparf_frustum.py`
- `TAB-Agent/agent/tools/sparf_superpoints.py`
- `TAB-Agent/agent/tools/sparf_factor_graph.py`
- `TAB-Agent/agent/tools/sparf_canonical_view.py`
- `TAB-Agent/agent/tools/sparf_pipeline.py`
- `TAB-Agent/agent/tools/sparf_pool_v2.py` (NEW)
- `tab_cloud/e2e_harness_eval.py`
- `tab_cloud/build_locked_val_split.py`
- `tab_cloud/eval_sparf_pool_v2.py` (NEW)
- `tab_cloud/run_sparf_pool_v2_pilot16.sh` (NEW, pure LF)
- `tab_cloud/run_sparf_pool_v2_dev250.sh` (NEW, pure LF)
- `tab_cloud/run_sparf3d_full250_dev.sh` (log label & failure-safe shutdown fix only, pure LF)
- `tab_cloud/run_sparf3d_locked_val_300.sh` (log label & failure-safe shutdown fix only, pure LF)
- `tab_cloud/tests/test_sparf_b1b5_pool_v2.py` (NEW)

### Strictly Forbidden
- NEVER modify any frozen results or datasets (`tab_cloud/results/*`, `tab_cloud/e2e_results/*`, `tab_cloud/anno_250_with_gt.json`, `tab_cloud/holdout_data/scanrefer_holdout_250.json`, `tab_cloud/holdout_data/scanrefer_locked_val_300.json`, `tab_cloud/holdout_data/scanrefer_locked_val_300_with_gt.json`, `tab_cloud/data_nr3d/*`).
- NEVER mutate the 52-key default `--arch legacy` `cfg_sig` or legacy `planned_sig` in `tab_cloud/e2e_harness_eval.py`.
- NEVER run `git commit` or `git push`, NEVER access AutoDL / SSH / `/root/relay_key`, NEVER invoke `C:\Users\K1wii\Work\tabenv\Scripts\python.exe` (Antigravity runs `tabenv` verification in Stage 5).
- Keep ALL created/modified `.py` and `.sh` files UTF-8 with strictly LF (`\n`) line endings.

## 3. Detailed Technical Specifications

### 3.1 Fix B1: Versioned SPARF Experiment Signature (`tab_cloud/e2e_harness_eval.py`)
1. Keep `--arch legacy` `planned_sig` and 52-key default `cfg_sig` **100% byte-identical** to HEAD.
2. When `args.arch != 'legacy'`:
   - Include `scene_id` in `planned_sig`: `[[int(a['idx']), str(a['scene_id']), sha256(description)], ...]`.
   - Compute a deterministic `sparf_code_sha256` over the canonical SPARF tool files (`sparf_frustum.py`, `sparf_superpoints.py`, `sparf_factor_graph.py`, `sparf_canonical_view.py`, `sparf_pipeline.py`, `sparf_pool_v2.py`) and add to `cfg_sig`.
   - Add ALL effective SPARF inference parameters to `cfg_sig`:
     - `sparf_schema_rev`: `'sparf3d_v2.1'`
     - `sparf_code_sha256`
     - `sparf_nms_iou` (default `0.45`), `sparf_ext_min_gain` (default `0.035`), `sparf_pass2_mode` (default `'binary_v1'`), `sparf_winner_zoom` (default `False`)
     - `env_thinking`: `os.environ.get('TAB_THINKING', '')`
     - `env_thinking_budget`: `os.environ.get('TAB_THINKING_BUDGET', '')`
     - `env_max_tokens`: `os.environ.get('TAB_API_MAX_TOKENS', '')`
     - `env_img_max_side`: `os.environ.get('TAB_IMG_MAX_SIDE', '')`
     - `env_temperature`: `os.environ.get('TAB_GEN_TEMPERATURE', '')`
     - `cached_parse_sha256`: SHA-256 of `--cached_parse` file contents if provided, else `''`
     - `dump_pool_schema`: `'sparf_pool_v2'` if `args.dump_pool_dir` else `''`
     - `rescue_policy`: `'frozen_pre_vlm'` if `args.dump_pool_only` else `'live_falsification'`
   - Harden resume reconciliation: detect and raise on duplicate `idx` in existing output JSONL, unexpected `idx` outside `planned_ids`, or mismatched `run_id` (unless `--allow_legacy_resume`).
   - Add `--require_zero_api` flag (when set, refuse to instantiate a live API `Client` and fail fast if `--cached_parse` is missing or incomplete!).

### 3.2 Fix B2: Faithful CPU-Only `sparf_pool_v2` Writer, Reader & Replay (`sparf_pool_v2.py`, `sparf_pipeline.py`, `eval_sparf_pool_v2.py`)
Create `TAB-Agent/agent/tools/sparf_pool_v2.py` implementing schema `sparf_pool_v2`:
1. **Scene-Level Deduplicated RGB-D Asset Store (`<pool_dir>/scenes/<scene_id>/`)**:
   - `scene_meta.json`: `schema_version='sparf_pool_v2'`, `scene_id`, `info` (JSON-safe), `axis` (4x4 float64), `frames` map keyed by `str(frame_idx)` -> `{rgb_file, depth_file, depth_scale_mm: 1000.0, rgb_size: [W, H], depth_size: [Wd, Hd], T_d2w: 4x4 float64, rgb_sha256, depth_sha256}`.
   - `frames/f<frame_idx:06d>.jpg`: exact raw RGB bytes copied from source RGB frame (zero re-encoding drift!).
   - `frames/f<frame_idx:06d>_depth.png`: lossless `uint16` PNG depth in millimeters (copied verbatim from source `.png` if available, else lossless PNG encode of `depth_m * 1000`).
   - Deduplicate: if a frame already exists in `scene_meta.json` with valid files on disk, reuse without overwriting.
2. **Per-Query Record (`<pool_dir>/queries/pool_q<idx:03d>.json` + `pool_q<idx:03d>.npz`)**:
   - `.npz` stores **exact inference arrays (NO 80k scene truncation!)**:
     - `pts_scene` (exact float32 up to 120k), `cols_scene` (exact uint8), `axis` (float64 4x4),
     - `c_<k>_pts` (exact float32 candidate points, NO 2k lossy cap!),
     - `a_<ai>_pts` (exact float32 anchor points, NO 2k lossy cap!).
   - `.json` stores:
     - `schema_version: 'sparf_pool_v2'`, `run_id`, `sparf_code_sha256`, `rescue_policy`,
     - `idx`, `scene_id`, `description`, `description_sha256`,
     - `sanitized_parse` (`target_cls`, `alt_target_class`, `anchors`, `explicit_anchors`), `lex`, `cues`,
     - `base_frame_indices`, `zoom_frame_indices`, `active_frame_indices` (exact ordered list matching `active_triples`!),
     - `clusters_meta` (list of `{cand_id, bbox, n_frames, mean_score, seg_prompt, extents}` preserving exact `atomic`, `complete`, `selected`, `tightness`),
     - `anchors_meta`, `ref_frame` (JSON-safe), `fg` (`n_candidates`, `ranked_ids`, `nms_suppressed_ids`, `finalist_ids`, `margin_top1_top2`, `per_candidate`),
     - `zoom_triggered`, `zoom_reason`, `synonym_fallback_used`,
     - Optional `rescue_branch`: `None` in `frozen_pre_vlm` dump-only mode, or populated with post-falsification `active_frame_indices`, `clusters_meta`, `ref_frame`, `fg` (+ `r_c_<k>_pts` in `.npz`) if live falsification replaced the pool,
     - `npz_file`, `npz_sha256`, `complete: True`.
3. **Reader & Faithful CPU Replay (`load_sparf_pool_v2_query`, `reconstruct_active_triples`, `tab_cloud/eval_sparf_pool_v2.py`)**:
   - `reconstruct_active_triples(pool_dir, query_meta)` reconstructs `(local_rgb_path, local_depth_path, T_d2w)` strictly from `<pool_dir>/scenes/<scene_id>/` — ZERO reference to external ScanNet paths! Fails fast if any referenced asset or digest is missing/corrupted.
   - `tab_cloud/eval_sparf_pool_v2.py`:
     - Supports `--mode geometry_audit` (0 GPU, 0 API): verifies pool integrity, recomputes exact `fg` ranking, and reports `pool_oracle@0.5`, `top5_oracle@0.5`, `top7_oracle@0.5`, `multi_extent_oracle@0.5`, `mean_ora_iou`, `fg_top5_rec`, `fg_top7_rec` against GT JSON (GT strictly isolated in outer audit layer!).
     - Supports `--mode replay_render_check`: re-renders `canon_bev`, `wide_rgb`, `rgb_strip`, `pair_bev`, `pair_rgb` purely on CPU from `sparf_pool_v2` and verifies exact image dimensions & non-blank panels.
     - Supports `--mode vlm_eval`: runs 100% faithful online-equivalent M4 VLM adjudication (Pass-1 + conditional Pass-2) purely on CPU from `sparf_pool_v2` with full P1/P2 audit logging!
4. Wire `sparf_pipeline.py` to write `sparf_pool_v2` when `dump_pool_dir` is provided (and write `pool_manifest.json` with `schema_version`, `run_id`, `planned_ids`, `rescue_policy`). Move live-mode dump write AFTER falsification check so if live falsification ran, `rescue_branch` is also captured; in `--dump_pool_only` mode, dump cleanly right after Factor Graph with `rescue_policy='frozen_pre_vlm'`.

### 3.3 Fix B3: Cached Parse Semantics & Strict Sanitization (`sparf_pipeline.py`, `e2e_harness_eval.py`)
1. In `sparf_pipeline.py`:
   - NEVER use `parsed_override.get('explicit_anchors') or anchor_classes`!
   - Instead:
     ```python
     if 'explicit_anchors' in parsed_override and parsed_override['explicit_anchors'] is not None:
         explicit_anchors = [str(x).strip().lower() for x in parsed_override['explicit_anchors'] if str(x).strip()]
     else:
         explicit_anchors = list(anchor_classes)
     ```
   - Sanitize `parsed_override` in `e2e_harness_eval.py` via a strict allowlist helper `_sanitize_parsed_override(rec)` returning ONLY `{'target_cls', 'alt_target_class', 'anchors', 'explicit_anchors', 'description_sha256', 'scene_id'}` — NEVER forwarding `gt_bbox`, `pred_iou`, `oracle_iou`, `object_id`, or `type` into `run_single_query_sparf3d`!
2. In `e2e_harness_eval.py` `--cached_parse` loader:
   - Reject duplicate `idx` lines in `--cached_parse`.
   - Validate `scene_id` match (when present in cache) AND `description_sha256` match (require `description_sha256` when `args.arch == 'sparf3d'`).
   - Also validate complete coverage BEFORE loading SAM 3 weights onto GPU (already before SAM 3 load — keep it there!).
3. Ensure `run_single_query_sparf3d` returns `'alt_target_class': alt_cls` in its output record so future parse caches never lose `alt_target_class`.

### 3.4 Fix B4: Threshold-Aware Query-Order-Invariant SAM 3 Cache (`sparf_pipeline.py`, `sparf_frustum.py`)
1. In `sparf_pipeline.py` `_scan_prompts_cached`:
   - Define `CACHE_BASE_THRESH = 0.20` (always `<=` target `0.22`, winner zoom `0.32`, and anchor `0.35`).
   - When `(int(f_idx), prompt)` is not in `prompt_cache`, run SAM 3 at `min(float(soft_thresh), CACHE_BASE_THRESH)` and store raw detections with their raw `score` + a metadata tag `{raw_thresh, shared_vision_used, shared_vision_fallback}`.
   - On EVERY read (cache miss OR cache hit!), deterministically filter `float(it['score']) >= float(soft_thresh)` before applying `weight` and `eff_score`!
   - Separate telemetry flags: `shared_vision_used` (any fresh call used shared vision), `shared_vision_cache_hits` (int count of cached prompt lookups), `shared_vision_fallbacks` (int count of fallback calls).
2. Fix the `synonym_fallback` bug in `sparf_pipeline.py`: if synonym fallback succeeded (`used_synonym_fallback == True`), update `frame_obs = syn_obs` so downstream `active_frame_obs` retains the synonym observations instead of discarding them during zoom!
3. In `sparf_frustum.py`: guard the `all_frames` early return in `select_submodular_frustum_frames` so non-finite poses are STILL filtered out even when `n_all <= k`.

### 3.5 Fix B5: Complete P1/P2 Audit Logging, Strict Parser, Factor-Graph Telemetry & API Hardening
1. **`sparf_factor_graph.py`**:
   - Return `'nms_suppressed_ids': skipped_ids` alongside `'finalist_ids'` and `'ranked_ids'` in `score_candidates_factor_graph`.
   - Keep `format_canonical_metric_table` backward-compatible; also expose global rank (`global_lr_rank` across all `N` candidates) in `per_candidate[cid]` for upcoming ablations.
   - Check `front_to_back` / `back_to_front` ordinal sign consistency and add explicit unit test coverage.
2. **`sparf_canonical_view.py`**:
   - Harden `parse_canonical_response`:
     - Explicitly reject `bool` (`isinstance(raw_p, bool)` is False -> invalid! Same for `runner_up`).
     - If a valid JSON object containing `"pick"` was parsed, NEVER fall through to regex `#ID` guessing when `"pick"` is invalid/out-of-range!
     - Return `runner_up` strictly validated against `valid_set - {pick_val}`.
   - In `render_online_rgb_finalist_strip` / `render_pairwise_verification_strip`: track `rendered_ids` (which finalists actually rendered non-blank pixels!). In `render_pairwise_verification_strip`, return `None` if EITHER of the 2 finalists failed to render (never silently send a blank panel to Pass-2!).
3. **`sparf_pipeline.py` & `tab_cloud/e2e_harness_eval.py`**:
   - Record complete, separate `p1_record` and `p2_record` in the output dict:
     - `p1_record`: `{pick, runner_up, runner_up_source, confidence, attr_verdict, rel_verdict, parse_mode, reason, valid, pred_bbox}`
     - `p2_record`: `None` if Pass-2 did not run, else `{pair_ids: [cand_a, cand_b], pick, attr_verdict, rel_verdict, parse_mode, reason, valid, flipped: bool, pred_bbox}`
   - Do NOT mix P2's `reason` with stale P1 `attr_verdict`/`rel_verdict`: update top-level `attr_verdict`, `rel_verdict`, `parse_mode` from `p2_record` whenever `p2_record` is valid and applied (while keeping full P1 fields preserved inside `p1_record`!).
   - In `_run_sparf3d_query_wrapper` (outer GT-aware layer ONLY): pop `p1_pred_bbox` / `p2_pred_bbox` and `ranked_candidate_bboxes` (or map via `ranked_ids` over `cand_boxes`) to compute post-hoc `p1_pick_iou`, `p2_pick_iou`, `p2_flip_class`, `top5_oracle_iou`, `top7_oracle_iou`, `winner_atomic_iou`, `winner_complete_iou`!
4. **`TAB-Agent/agent/client.py`**:
   - Persist stripped unsupported parameters (`disabled_params = set()`) across all retries inside `_response_api` so rebuilding `body` for video fallback never reintroduces a rejected `thinking_budget` / `enable_thinking` / `top_k`!
   - Record `finish_reason`, `truncated: (finish == 'length')`, `effective_thinking`, `effective_thinking_budget`, `stripped_params` in `_record_usage` / `TAB_USAGE_LOG`!
   - Keep full backward compatibility with all existing `ClientTests` (`test_t10`, `test_t11`, `test_t12`) in `tab_cloud/test_r1_gpu_scripts.py`!
5. **`tab_cloud/build_locked_val_split.py`**:
   - In `attach_gt_bboxes_object_disjoint`, preserve the original unfiltered-val `row['type']` and write mesh-derived type to `rec['mesh_type']` instead of silently overwriting `rec['type']`! (Check `test_sparf_m1.py` `test_01_split_v_unfiltered_type_and_object_disjoint_attach` to make sure it stays 100% green!)
6. **Shell Scripts (Pure LF)**:
   - Fix stale `arch=sparf3d_m3` log echo in `tab_cloud/run_sparf3d_full250_dev.sh` and `tab_cloud/run_sparf3d_locked_val_300.sh`, and add `set +e` / `trap` cleanup so `AUTO_SHUTDOWN=1` doesn't silently skip shutdown on unexpected error (when `AUTO_SHUTDOWN=1`).
   - Create `tab_cloud/run_sparf_pool_v2_pilot16.sh` (16 stratified Dev queries: `0,1,7,9,10,11,26,32,42,68,70,94,137,161,176,240`, `--arch sparf3d --dump_pool_only --require_zero_api --cached_parse ...`, pure LF).
   - Create `tab_cloud/run_sparf_pool_v2_dev250.sh` (full Dev-250 `--arch sparf3d --dump_pool_only --require_zero_api --cached_parse ...`, pure LF).

### 3.6 Comprehensive Regression Test Suite (`tab_cloud/tests/test_sparf_b1b5_pool_v2.py`)
Write deterministic, zero-GPU, zero-network unit tests covering:
- T01: Default `--arch legacy` 52-key `cfg_sig` exact fixture check.
- T02: SPARF `run_id` changes when `TAB_THINKING_BUDGET`, `TAB_IMG_MAX_SIDE`, `sparf_pass2_mode`, or `cached_parse` changes.
- T03: Incompatible resume (`run_id` mismatch or duplicate `idx`) raises `RuntimeError`.
- T04: Empty `explicit_anchors: []` in `parsed_override` stays `[]` (NOT replaced by `anchors`), AND GT fields in override are stripped by sanitizer.
- T05: `--cached_parse` validation rejects duplicate `idx`, wrong `scene_id`, or mismatched `description_sha256`.
- T06: Threshold-aware SAM 3 cache produces identical detections under `(anchor 0.35 -> target 0.22)` vs `(target 0.22 -> anchor 0.35)` query permutations.
- T07: GT isolation (mutating `gt_bbox` / `object_id` / `type` does not change `run_single_query_sparf3d` outputs).
- T08: Pass-2 destructive flip logging (`p1_record`, `p2_record`, `p2_flip_class='harmful'`, updated top-level `attr_verdict`/`rel_verdict`).
- T09: Runner-up provenance (`'vlm'` vs `'fg_fallback'`, invalid/identical/null runner-up handling).
- T10: Strict `parse_canonical_response` (rejects `True`/`False`, rejects invalid explicit JSON `pick` even when `#1` appears in prose).
- T11: Pairwise strip returns `None` when one of the two finalists fails to render (no silent blank panel).
- T12: `sparf_pool_v2` synthetic RGB-D online-to-offline round trip: verifies scene-deduplicated RGB/depth storage, exact candidate/anchor arrays, exact `reconstruct_active_triples` without external paths, exact FG ranking & rendered BEV/wide-RGB/strip parity, and optional `rescue_branch` round trip.
- T13: `client.py` retry keeps stripped `thinking_budget`/`enable_thinking` removed across video-fallback body rebuild and logs `finish_reason` / `truncated` to `TAB_USAGE_LOG`.
- T14: `build_locked_val_split.py` preserves original `type` and writes `mesh_type` separately.
- T15: All new/edited `.sh` scripts have zero `\r\n` bytes and correct labels.

## 4. Acceptance Criteria & Report Format

Remember: do NOT run `tabenv` Python inside your sandbox (Antigravity will run the full 55+ unit test suite and syntax/LF checks in Stage 5). You may inspect files and double-check all imports, type annotations, syntax, and edge cases carefully.

Return a structured Markdown report in `CODEX_REPORT_sparf_b1b5_pool_v2.md` with:
1. `Status` (`DONE` / `BLOCKED` / `FAILED`)
2. `Files Changed` (exact list with brief summary per file)
3. `B1–B5 & Pool v2 Checklist Mapping` (showing exact file:line for every fix)
4. `Risks / Deviations / Open Items`
