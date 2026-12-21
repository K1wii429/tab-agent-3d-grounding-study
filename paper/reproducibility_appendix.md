# Reproducibility appendix

This appendix distinguishes archived inference, offline reanalysis and pending experiments. The numerical source for the revision tables is `tab_cloud/e2e_results/audit_r1_revision.json` (schema 1.0, 15 top-level keys). The independently recomputed controls are now included as `r1_confound_and_profiler` and `r7_frontend_ablation`. Only R2 awaits 80 GB cloud execution. The audit's readable companion is `tab_cloud/e2e_results/audit_r1_revision.txt`. The exploratory frame and privileged-instance diagnostics in §3, historical latency quantiles (excluding R1), the historical VLM arbitration in §5.7 and Figure 5 examples come from the prior manuscript and figures. The revision audit does not recompute them. The R1 GPU specification and the reported 104 dual-view triggers for Frozen Dev also come from outside the JSON. The 104 in `refinement.dev_v63.ALL.hit_pre` counts pre-refine hits. It cannot be used to recover the trigger count. Relative paths start at the repository root unless specified otherwise.

## A. Complete 52-Key Frozen Manifest Configuration Table

The union of the three `cfg` objects has 52 keys. All 51 common keys have identical values. Dev omits `dual_view_always`, whereas Holdout and Nr3D explicitly set it to false. Its command-line default is false. Absence differs from a stored null. The audit checks each manifest's planned indices and run identifier against its prediction rows.

**Table A1: Frozen manifest values by split.** “Same” requires presence and equality across all three manifests.

| Configuration key | Dev (v6.3) | Holdout | Nr3D | Same |
|---|---|---|---|---|
| `anchor_frames` | `16` | `16` | `16` | Yes |
| `base_keep` | `10` | `10` | `10` | Yes |
| `bbox_q_high` | `100.0` | `100.0` | `100.0` | Yes |
| `bbox_q_low` | `0.0` | `0.0` | `0.0` | Yes |
| `bbox_tail_jump` | `0.0` | `0.0` | `0.0` | Yes |
| `clean_mode` | `strict` | `strict` | `strict` | Yes |
| `coarse_frames` | `0` | `0` | `0` | Yes |
| `core_max_orig_frames` | `2` | `2` | `2` | Yes |
| `core_max_vol_ratio` | `2.5` | `2.5` | `2.5` | Yes |
| `core_max_xy_ratio` | `2.2` | `2.2` | `2.2` | Yes |
| `core_min_vol_ratio` | `0.9` | `0.9` | `0.9` | Yes |
| `core_preserve_orig` | `false` | `false` | `false` | Yes |
| `core_views` | `32` | `32` | `32` | Yes |
| `dedup_iou` | `0.0` | `0.0` | `0.0` | Yes |
| `direct_finalist_max_n` | `4` | `4` | `4` | Yes |
| `dual_view_always` | absent | `false` | `false` | No |
| `dual_view_min_clusters` | `5` | `5` | `5` | Yes |
| `dual_view_verify` | `true` | `true` | `true` | Yes |
| `enable_verifier_rescue` | `false` | `false` | `false` | Yes |
| `erode_mask_px` | `0` | `0` | `0` | Yes |
| `expand_alias` | `false` | `false` | `false` | Yes |
| `expand_extra_frames` | `12` | `12` | `12` | Yes |
| `fallback_coarse_frames` | `64` | `64` | `64` | Yes |
| `joint_expand_frames` | `0` | `0` | `0` | Yes |
| `k_frames` | `24` | `24` | `24` | Yes |
| `landmark_weight` | `0.75` | `0.75` | `0.75` | Yes |
| `m2_max_add` | `3` | `3` | `3` | Yes |
| `m2_min_score` | `0.5` | `0.5` | `0.5` | Yes |
| `m2_require_no_multiview` | `false` | `false` | `false` | Yes |
| `m2_trigger_max_base` | `5` | `5` | `5` | Yes |
| `max_clusters` | `14` | `14` | `14` | Yes |
| `model` | `api:qwen3.5-35b-a3b` | `api:qwen3.5-35b-a3b` | `api:qwen3.5-35b-a3b` | Yes |
| `no_active_rescue` | `false` | `false` | `false` | Yes |
| `no_core_complete` | `false` | `false` | `false` | Yes |
| `no_floor_ground` | `true` | `true` | `true` | Yes |
| `no_gallery` | `false` | `false` | `false` | Yes |
| `no_landmark_rank` | `false` | `false` | `false` | Yes |
| `no_target_refine` | `false` | `false` | `false` | Yes |
| `no_tiebreak` | `true` | `true` | `true` | Yes |
| `no_two_pass` | `false` | `false` | `false` | Yes |
| `oracle_only` | `false` | `false` | `false` | Yes |
| `preserve_single_frame` | `false` | `false` | `false` | Yes |
| `refine_max_orig_frames` | `4` | `4` | `4` | Yes |
| `refine_thresh` | `0.45` | `0.45` | `0.45` | Yes |
| `refine_views` | `12` | `12` | `12` | Yes |
| `shortlist_max_k` | `3` | `3` | `3` | Yes |
| `shortlist_pad_min` | `2` | `2` | `2` | Yes |
| `subtype_broad_union` | `false` | `false` | `false` | Yes |
| `tau_vc` | `0.55` | `0.55` | `0.55` | Yes |
| `thresh` | `0.45` | `0.45` | `0.45` | Yes |
| `vc_linkage` | `average` | `average` | `average` | Yes |
| `vc_strict_depth` | `false` | `false` | `false` | Yes |

The clustering function's legacy argument `max_center_gap` denotes `max_surface_gap = 0.45 m`, the Euclidean norm of nonnegative per-axis box separations. It is a function default outside the 52-key union. Other base defaults include `contain_thresh=0.45`, `min_covis=2` and `z_tol=0.18` m. Core projection uses 0.25 m. The frozen path disables strict two-sided filtering and projected-pixel deduplication. With `no_active_rescue=false`, failed search may trigger active rescue. The separate flag `enable_verifier_rescue=false` disables the independent match verifier. Archived trigger/success counts are 1/0 on Dev, 1/0 on Holdout and 4/3 on Nr3D. No matched predictions with active rescue disabled were archived.

## B. Environment Variable & Local Override Diff (`TAB-Base`, `E2E-Frozen` and R1)

**Table B1: Explicit launcher exports.** “Unset here” means the launcher supplies no export for that name. A parent process may still supply a value. The last column records the completed R1 control (manifest `run_id = c2b5d4311c9d7e7f`, `profile_stages=true`).

| Variable | TAB-Base, `run_full250.sh` | E2E-Frozen, `run_e2e_v63.sh` | R1 (completed) |
|---|---:|---:|---:|
| `TAB_THINKING` | 0 | 1 | 0 |
| `TAB_IMG_MAX_SIDE` | 640 | 1024 | 640 |
| `TAB_API_MAX_TOKENS` | 1024 | 4096 | 1024 |
| `TAB_GEN_TEMPERATURE` | Unset here | 0 | 0 |
| `TAB_FORCE_MULTI_IMAGE` | 1 | Unset here | 1 |

For TAB-Base and E2E-Frozen the first three rows come from `configuration_diff.exports` and the last two from the launchers under `tab_cloud/`. The R1 column comes from `r1_confound_and_profiler.config_overrides`. Without an override the API client has visual/text temperature defaults of 0.7/1.0 and defaults forced multi-image mode to off. The baseline launcher alone cannot establish the effective temperature. R1 aligns thinking, image size, token limit and forced multi-image mode to TAB-Base while explicitly fixing temperature at zero. Main Tables 3 and 4 report the aligned results. Tables 6 and 7 report usage and the exclusive profile.

Query parsing (`e2e_harness_eval.py`, `parse_query_targets`) temporarily sets `TAB_THINKING=0` and `TAB_API_MAX_TOKENS=256`. The single-cluster check (`gt_b4_harness.py`, `ask_single_cluster_verify`) specifies 0/128. Both restore prior values or remove newly set variables in `finally`. The latter routine requires verifier rescue to be enabled. A singleton normally selects ID 1 directly in this frozen configuration.

## C. VLM Prompt Structure & API Policy

### C.1 Query parsing and shortlist

1. **Parse.** A text-only system message with examples and the referring expression requests JSON fields `target_class`, `alt_target_class` and `anchors`. Preserve the grammatical head and compound subtype, remove color, material and size modifiers, and return up to three distinct segmentable landmarks. Reject generic targets and exclude structural anchor terms. The parser keeps explicit anchors separately. With an empty cleaned list it supplies table and door, excluding the target. One corrective prompt is allowed. The final fallback is `object` with table and door and no explicit anchors.
2. **Pass 1.** For five or more candidates, present numbered first-person RGB, a heading-up BEV, an unmasked gallery when available, a spatial table and the description. Request `top_candidates`, `pick`, `confidence` and a short `reason` in JSON. Use unique in-range IDs, move a valid pick to the front, retain at most three, and pad to two if required using landmark score when available, proximity and frame support. The prompt reserves `high` for an unmistakable target and otherwise favors `medium`. The parser defaults to `medium` and accepts `low`. After two unsuccessful responses it returns the fallback list [1], pick 0 and `low`.
3. **Routing.** One candidate bypasses shortlisting, and two to four candidates enter Pass 2 together. `direct_2`, `direct_3` and `direct_4` encode the latter routes. `none` is the initialization value for skipped screening. Frozen Dev records 91 high, 90 medium, 20 direct_2, 18 direct_3, 10 direct_4 and 21 none. R1 records 34 high and 147 medium, with unchanged direct and skipped counts. No confidence fields are missing.

### C.2 Pass 2 verification and dual-view adjudication

The judge sees wide, true-color two-view crops, a focused BEV with other candidates muted, the primary camera view, global ranks, pairwise geometry and shared landmark distances. It must check ordinals, attributes and adjacency, prefer the more complete box when two IDs fragment one object, and return only `pick` and `reason`. IDs are checked against the finalist set. A second invalid answer falls back to the first finalist. The optional binary verifier instead requests `match_quality` (strong or mismatch) and `reason`, defaulting to strong on parse failure.

The ordinary Pass 1 versus Pass 2 tiebreak is disabled. Dual-view screening remains active at five or more clusters unless a valid first decision agrees with a high-confidence Pass 1 pick. If a second frame is available, rebuild its camera-relative evidence and screen again. Distinct valid winners alone enter a two-ID adjudication with the complementary camera view as image four. An empty pool may trigger a separate contact-sheet and mask search. For a recovered seed, this path calls completion with segmentation threshold 0.35, minimum acceptance fraction 0.25 and maximum volume ratio 8.0. The stricter §4.2 bounds apply to winners from the ordinary pool. Unresolved `no_clusters` is a miss.

### C.3 Transport and archive boundaries

The archived model identifier is `api:qwen3.5-35b-a3b`. `TAB-Agent/agent/client.py` implements a DashScope-compatible API interface. The model name and interface alone cannot authenticate the serving provider, endpoint revision or exact model snapshot. The client sets a 600 s request timeout. HTTP 429, 500, 502, 503 and 504 and URL/network errors allow up to five retries with delays starting at 5 s, doubling to a 60 s cap. An empty response on attempts one through three incurs a wait of twice the attempt number in seconds. These transport rules are separate from corrective JSON prompts.

**Table C1: Run bounds as logged and retry messages.** The archive does not establish a timezone. Counts of timeout or exception lines do not identify billable retries.

| Run | Start | Successful exit | Retry lines |
|---|---|---|---:|
| TAB-Base Dev | — | — | — |
| R1 Dev (completed, `c2b5d4311c9d7e7f`) | — | — | 0 |
| Frozen Dev | 2026-12-10 20:22:08 | 2026-12-11 03:01:22 | 3 |
| Frozen Holdout | 2026-12-18 23:43:29 | 2026-12-19 04:32:30 | 4 |
| Frozen Nr3D | 2026-12-13 02:47:53 | 2026-12-13 09:15:48 | 3 |

R1 recorded 890 `[usage]` calls and zero retry lines. The log lacks a dated start and successful exit pair, so `wall_clock_h = null`. The measured `compute_sum_h` (1.4319 h) sums `query_total_s`. The audit stores `stage_timings` and `peak_vram_mb` for R1. Both fields remain unavailable for historical TAB-Base and E2E-Frozen runs.

The Dev baseline usage file spans three counter segments. Include all recorded calls across resets. Its usage rows lack query IDs. E2E totals come from logged usage and final counters. Exact per-request timestamps, per-retry token charges, failed-call token totals, separate reasoning tokens and actual invoices are unavailable in the audit. Do not infer zeros or attribute the wall-clock residual to retries. Repeating API inference can change outputs even with fixed decoding settings.

## D. Software, hardware and control runs

The harness uses Python, PyTorch, Transformers `Sam3Processor` and `Sam3Model` (fp16, evaluation mode on `cuda:0`), NumPy, OpenCV, Pillow and Open3D. Open3D performs voxel downsampling, outlier removal and DBSCAN. The instance cleaner falls back to coordinate-wise percentile trimming on exceptions. The audit uses NumPy float64 for box metrics. For the historical E2E-Frozen runs, the audit does not establish exact package builds, GPU model or capacity, CPU model, host RAM or measured peak memory. A rerun should record these alongside driver, CUDA and model revisions.

**Table D1: Artifact responsibilities.** Paths in the right column describe the audited and prepared code.

| Component | Source and role |
|---|---|
| Consensus | `TAB-Agent/agent/tools/view_consensus.py` handles projection, label maps, mutex linkage, cleaning, ranking, fusion and core reconstruction. |
| Orchestration | `tab_cloud/e2e_harness_eval.py` parses queries, selects frames, runs segmentation and rescue, routes decisions and applies bounded completion. |
| Spatial judge | `tab_cloud/gt_b4_harness.py` builds camera coordinates, BEV, spatial tables, prompts and parsers. |
| Scoring | `tab_cloud/audit_validation_suites.py` provides box validation, exact IoU and `match_nr3d_id`. `TAB-Agent/datasets/nr3d.py` loads aligned evaluation boxes. |
| Replay | `tab_cloud/offline_eval_audit.py` supports earlier offline checks. `tab_cloud/audit_r1_revision.py` produces this revision's numerical audit. `tab_cloud/test_audit_r1_revision.py` tests the audit logic. |

**R1 completed.** `tab_cloud/run_r1_confound_check.sh` ran on Dev-250 with manifest `run_id=c2b5d4311c9d7e7f` and an RTX 3090 (24 GB). Exclusive mean times per query were 10.800 s for SAM 3, 3.949 s for the reasoning API, 3.026 s unattributed, 1.148 s for fusion/BEV, 0.705 s for the parse API, 0.660 s for clustering and 0.330 s for CoreRefine. The sum of the seven unrounded means is 20.6186676 s/q. Exclude `query_total_s` from the stage sum to avoid counting each query twice. Per-query `peak_vram_mb` averaged 2,063.9 MB and reached 3,057.7 MB (main Table 7 and Figure 6a, which divides MB by 1024 for GB).

**R7 completed.** `tab_cloud/run_r7_frontend_ablation.sh` and `tab_cloud/run_r7_frontend_ablation.py` used cached parses and base scans without fallback or extra frames. Read the two modes separately (main Tables 9 and 10, Figure 6b–c).

- **Components** used `run_id=789eeeadea7d3ad3` at 24 frames. The same masks feed `aabb_union`, `vc_containment`, `vc_no_depth`, `vc_no_mutex` and `vc_full`. Evaluate ranked prefixes of 5, 10 and 14, then equalize to the per-query minimum available count under the cap (`eq_min`). Eight queries have `n_masks=0` (`idx=2`, `idx=57`, `idx=66`, `idx=83`, `idx=85`, `idx=155`, `idx=179`, `idx=246`). Keep them in the denominator. Full E2E inference can extend the scan on an empty pool.
- **Frame scaling** (`k_scale`) compares `vc_full` and `aabb_union` using `k=12` (`run_id=a67f32b96f09e926`), `k=24` (`run_id=17216287f1f42305`), `k=48` (`run_id=9b6a1d3f976827ea`). The 24-frame sweep is a distinct run from the component ablation. VC-Full top-14 Oracle@0.5 is 46.80% in the sweep and 50.00% in components.

**R2 is prepared and pending 80 GB cloud execution.** `tab_cloud/run_r2_qwen3vl32b.sh` specifies local `Qwen/Qwen3-VL-32B-Instruct` via vLLM with `dev250` and `nr3d250` split options. No R2 measurements are available.

## E. Anonymized Artifact Release Plan & Quarantine Record

The planned anonymous repository is `[anonymous-repository-url]`. Release code, prompt templates, split identifiers, sanitized manifests, permitted predictions and source checksums under applicable licenses. Provide reconstruction instructions for restricted scans. Exclude credentials, private endpoints, personally identifying logs and unlicensed RGB. Preserve the archive layout and document any sanitization that changes source hashes.

**Split and scoring controls.** Use the recorded ScanRefer Holdout-250 split (`seed = 2026`) and Nr3D-250 split (`seed = 42`). Verify disjoint Dev/Holdout scene IDs and retain original indices. The Nr3D comparison joins scene ID, integer object ID and trimmed description, taking the last exact match or the first lowercased whitespace-normalized fallback. There are two duplicate official keys. With evaluation meshes, use the first maximum positive IoU, otherwise the first nearest center, as in §5.1. Without scene boxes the suite code can fall back to a released match field or IoU threshold. Such fallbacks cannot reproduce the mesh-ID metric. The revision audit reads archived mesh totals and uniquely recoverable subgroup counts and recomputes box IoUs separately.

**Read-only numerical replay.** In a complete archive copy, start in `tab_cloud/` with the dependencies above. These commands run audit tests and compare an in-memory recomputation to the stored JSON without invoking the report-writing entry point.

```powershell
python -B -m unittest -v test_audit_r1_revision
python -B -c "import json, pathlib, audit_r1_revision as a; saved=json.loads(pathlib.Path('e2e_results/audit_r1_revision.json').read_text(encoding='utf-8')); fresh=json.loads(json.dumps(a.audit(), allow_nan=False)); print('audit matches' if fresh == saved else 'audit mismatch'); raise SystemExit(fresh != saved)"
```

Use 10,000 resamples and seed 42. Check the `sources` hashes first if replay differs. Changes to harness files after the audit can change provenance even when predictions are unchanged. Compare coverage, paired results, scene diagnostics, history, Suite A, refinement, usage, overlap policies, Nr3D, configuration, R1 profiling and paired results, and both R7 modes separately before interpreting differences. Running the audit module as a script writes both report files. Keep frozen originals read-only.

**Quarantine.** An early Nr3D TAB-Base launch used the wrong working directory, preventing `SKILL.md` from loading. Its agent behavior is not a valid baseline. Keep those outputs isolated from aggregates, significance tests and cost comparisons. The released TAB-Official predictions remain the Nr3D reference. A valid paired TAB-Base run is still missing.
