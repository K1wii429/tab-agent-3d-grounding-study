# CODEX_REVIEW_sparf_overnight_audit

**Review scope:** SPARF-3D M2–M4, Dev-250, Locked-Val-300, E2E-v6.3 and released TAB predictions  
**Review mode:** Read-only, independent source inspection and numerical replay  
**Verdict:** **APPROVE WITH REVISIONS — REVISE BEFORE GPU EXECUTION**

## 1. Summary Verdict

The overnight experiments establish a promising frontend and a substantial inference-speed improvement. The principal accuracy numbers are reproducible. However, several conclusions in `OVERNIGHT_REPORT_sparf3d.md` overstate what the experimental evidence establishes.

**I recommend retaining the SPARF-3D architecture, fixing reproducibility and evidence capture first, and postponing the proposed full-pool GPU dump until those fixes pass local verification.**

| Proposed action | Verdict |
|---|---|
| Keep Holdout-250 and Nr3D-250 sealed | **APPROVE** |
| Run the existing `_dump_sparf_pool` over Dev-250 | **REJECT** |
| Extend the pool schema and implement faithful CPU replay | **APPROVE** |
| Adaptive Top-7 finalist selection | **APPROVE WITH REVISIONS** |
| Three-way Pass-2 verification | **APPROVE WITH REVISIONS** |
| Reference-frame counterfactual verification | **HIGH PRIORITY** |
| Pass-2-only dual-extent selection | **REVISE** |
| Commit the current working tree as-is | **REJECT** |
| Claim that scene memorization has been ruled out | **REJECT** |

The most important finding is that the reported `multiple` deficit has **three separate causes**. Candidate availability, shortlist construction and final reasoning all contribute. Increasing the number of finalists alone cannot reliably close the gap.

---

## 2. Blocking Flaws

### B1. M3 and M4 are experimentally indistinguishable under the current run signature

**Severity — Critical**

**Source:** `tab_cloud/e2e_harness_eval.py:2813–2891`

I independently reconstructed the run signatures using the annotation descriptions, sorted query order and manifest configurations.

| Experiment | Recomputed `run_id` | Manifest matched |
|---|---|---|
| M3 Dev-250 | `2747a4fd45226a04` | Yes |
| M4 Dev-250 | `2747a4fd45226a04` | Yes |
| M4 Locked-Val-300 | `fd0b644f3753c7c6` | Yes |
| E2E-v6.3 | `bb8f60004c0ca834` | Yes |

The two Dev manifests are **byte-for-byte identical**, including their SHA-256 digest beginning `1135A6EF1B968CA3`.

The reason is straightforward. The signature hashes the following inputs.

```python
{
    "planned": [[idx, sha256(description)], ...],
    "cfg": cfg_sig
}
```

The two experiments have identical values for all 61 configuration keys recorded in their manifests.

The signature omits several experiment-defining parameters.

- Algorithm revision and source-code digest.
- Thinking budget and maximum completion tokens.
- Image resolution and generation temperature.
- Pass-2 enablement and verification policy.
- Diversity NMS threshold.
- Extent-selection thresholds.
- Prompt and parser revisions.
- Cached-parse identity and content digest.
- Scene identity in `planned_sig`.

The current Dev and Locked-Val scripts also still print `arch=sparf3d_m3` despite configuring M4 inference.

#### Did M3 and M4 accidentally reuse the same results?

**There is no evidence of that in the available artifacts.**

Both logs show zero previously completed queries at startup. Both result files contain 250 distinct records in their manifest order. Their prediction fields, token totals and observed decisions differ substantially.

However, the current resume guard would accept incompatible M3 and M4 records if they shared an output path. That is a serious reproducibility defect.

#### Required correction

Introduce a versioned SPARF-specific experiment signature containing all effective inference parameters and immutable source/prompt identities. Preserve the existing legacy signature separately.

Reject incompatible resumes, duplicate IDs, incomplete pool entries and previously failed queries unless an explicit recovery operation handles them.

Do not retroactively rewrite the historical M3/M4 manifests. Preserve them as evidence of the original runs and supplement them with an audit record.

---

### B2. The existing pool dump cannot reproduce online M4 inference

**Severity — Critical, GPU spending blocker**

**Source:**

- `TAB-Agent/agent/tools/sparf_pipeline.py:130–208`
- `sparf_pipeline.py:424–429,462–478,558–620`
- `sparf_canonical_view.py:551–708,743–898`
- `tab_cloud/eval_sparf_m1_pool.py:87–110,454–491`

The current dump stores the following information.

| Data | Currently saved |
|---|---|
| Selected candidate bounding boxes | Yes |
| Atomic and complete bounding boxes | Yes |
| Candidate point clouds | Yes, capped at 2,000 points |
| Anchor point clouds | Yes, capped at 2,000 points |
| Scene point cloud | Yes, capped at 80,000 points |
| Scene colors, alignment, camera information | Yes |
| A single `T_best` pose | Yes |
| Original RGB frames | **No** |
| Depth images | **No** |
| Per-frame camera poses | **No** |
| Active frame IDs and ordering | **No** |
| Candidate-specific projection and visibility data | **No** |
| Online wide RGB context | **No** |
| Online RGB finalist grid | **No** |
| Pass-2 RGB pair | **No** |
| Post-falsification replacement pool | **No** |

Both RGB renderers require the ordered `scan_triples`, existing RGB files, depth observations and per-frame poses.

Of particular importance, wide RGB selection optimizes **joint co-visibility across the current finalist set**. Saving only the best individual crop for each candidate cannot reproduce that selection when the finalist set changes.

The existing offline evaluator renders the older 3D strip/gallery workflow. It does not reproduce the current online RGB and conditional Pass-2 pipeline.

#### A second problem — the dump happens too early

The dump occurs before the first VLM adjudication. Post-VLM falsification can subsequently replace the candidate pool and rerank it.

I counted these replacements in the actual results.

| Run | Post-VLM falsification replacements |
|---|---:|
| M3 Dev-250 | 14 |
| M4 Dev-250 | 4 |
| M4 Locked-Val-300 | 25 |

The four affected M4 Dev indices are `32, 215, 68, 113`.

Consequently, a dump-only execution cannot exactly reproduce the original M4 pipeline even after RGB frames are added, unless the rescue branch is addressed.

#### A third problem — geometric replay is currently lossy

Online inference uses scene clouds of up to 120,000 points. The dump reduces them to 80,000. Candidate and anchor points undergo additional subsampling.

The factor graph subsequently derives room bounds, anchor centers, nearest-surface distances and directional scores from those arrays.

The extra sampling can change rankings and selected RGB frames.

**Decision:** Do not authorize the proposed full GPU dump with the current implementation.

---

### B3. Cached parsing silently changes the inference semantics

**Severity — High, directly affects the proposed zero-API dump**

**Source:** `sparf_pipeline.py:287–299`

The problematic expression is:

```python
parsed_override.get('explicit_anchors') or anchor_classes
```

An intentionally empty explicit-anchor list is a valid parsing result. Python treats that empty list as false and substitutes the fallback anchor classes.

I found **58 of 250 M4 Dev queries** where `explicit_anchors` is empty while `anchors` is nonempty. Fifty contain the fallback `["table", "door"]`.

Replaying these records through the current override path would promote inferred fallback landmarks into explicit linguistic anchors. This can change:

- Spatial cue extraction.
- Anchor segmentation.
- Reference-frame selection.
- Factor-graph scores.
- Zoom center selection.
- RGB frame selection.

Additionally, the existing `parsed_cache_250_v52.jsonl` differs from M4 on four target classes and 23 explicit-anchor lists. It cannot be treated as an exact M4 parse cache.

The M4 result rows also omit the original `alt_target_class`, preventing guaranteed reconstruction of the lexical hierarchy.

#### Required correction

Preserve the distinction between missing and intentionally empty fields.

```python
if 'explicit_anchors' in parsed_override:
    explicit_anchors = parsed_override['explicit_anchors']
else:
    explicit_anchors = recompute_explicit_anchors(...)
```

Create a complete, versioned parse cache containing the original normalized target class, alternative class, ordinary anchors, explicit anchors and description digest.

Require complete coverage and validate scene identity, duplicate indices and description hashes before loading SAM3.

**The advertised zero-API dump depends on this correction.** Without a valid cached parse, `--dump_pool_only` still invokes the parsing API.

---

### B4. SAM3 caching is query-order dependent

**Severity — High**

**Source:** `sparf_pipeline.py:70–108,302–305,346–350,717–720`

The prompt cache is keyed by:

```python
(frame_idx, prompt)
```

Segmentation can be requested at different thresholds.

| Usage | Threshold |
|---|---:|
| Target detection | 0.22 |
| Anchor detection | 0.35 |
| Winner zoom | 0.32 |

A prompt first processed as an anchor at 0.35 can later be reused as a target at 0.22. Detections between those thresholds have already been discarded.

Conversely, a lower-threshold cache entry can supply detections that a higher-threshold request would have excluded.

The implementation recalibrates confidence weights on reuse, but it does not restore or consistently refilter the thresholded instance set.

Because the harness processes queries grouped by scene, this can produce different candidate pools when:

- Query ordering changes.
- A targeted smoke test is extracted.
- An interrupted run resumes.
- A full split is compared with a partial split.

This is particularly relevant to the discrepancy at `idx=232`. The targeted M4 smoke succeeded, while full M4 failed. Both rows retained the same finalist IDs, Pass-1 selection and verification pair. The final Pass-2 decision differed. The available evidence cannot isolate the exact cause, but the cache behavior must be fixed before interpreting repeatability.

#### Required correction

Either cache the lowest supported raw threshold and apply deterministic request-specific filtering, or include the effective segmentation threshold in the cache key.

Add an explicit test proving that cold-cache, warm-cache and permuted-query runs produce identical candidate outputs.

---

### B5. Pass-2 can overturn correct decisions, and the logs cannot quantify its net benefit

**Severity — High**

**Source:** `sparf_pipeline.py:632–696,731–760`

The actual M4 Dev execution behaved as follows.

| Pass-2 diagnostic | Count |
|---|---:|
| Queries with at least two finalists | 237 |
| Pass-2 executed | 204 |
| Pass-2 changed the selected ID | 48 |
| Changed decisions ending in a correct prediction | 7 |
| Changed decisions ending in a wrong prediction despite an available Top-5 oracle | 10 |
| Changed decisions with no Top-5 oracle | 31 |

All 28 reported `VLM_wrong_pick` failures went through Pass-2.

The current implementation accepts any valid second-pass selection unconditionally. It does not require stronger evidence, calibrated confidence, or consistency with the first-pass visual and relational verdicts.

#### Confirmed destructive flip at `idx=42`

The query describes the left of two carts.

| Field | Recorded value |
|---|---|
| Candidate count | 2 |
| Finalists | `[1, 2]` |
| Pass-1 | 1 |
| Pass-2 | 2 |
| Final IoU | 0.0246 |
| Oracle IoU | 0.7305 |

With exactly two candidates, the correct candidate must have been ID 1.

**Pass-2 changed a correct Pass-1 selection into a failure.**

Other suspicious flips include `9, 248, 228, 75, 102, 134, 217, 186, 241`. Their Pass-1 correctness cannot be determined from the existing outputs because the unselected boxes were discarded.

Conversely, seven changed decisions ended in successful predictions. Their original Pass-1 correctness is also unavailable.

From the logged candidate availability alone, the net Pass-2 effect on Dev-250 is bounded between **−10 and +6 hits**. A tighter estimate requires the original candidate boxes.

#### Additional logging inconsistency

After Pass-2, the pipeline overwrites `parsed['reason']` but retains Pass-1's:

- `attr_verdict`
- `rel_verdict`
- `parse_mode`

The final record therefore combines evidence from different decisions.

#### Required correction

Persist separate P1 and P2 records, including candidate IDs, candidate boxes, confidence, runner-up origin, verdicts, parsing mode and verification decision.

Compute Pass-1 and Pass-2 IoUs only in the outer GT-aware evaluation layer.

---

## 3. Experimental and Statistical Integrity

### 3.1 Independent Dev-250 replay

I recomputed 3D IoUs from the actual prediction boxes against `anno_250_with_gt.json`, including the released predictions in `TAB-Agent/results/scanref_results.json` and TAB-Base in `tab_cloud/results_full250/results.jsonl`.

Empty predictions were scored as zero.

| Model | Acc@0.5 | Acc@0.25 | mIoU | Unique | Multiple |
|---|---:|---:|---:|---:|---:|
| TAB-Official released | 113/250 | 178/250 | 0.421338 | 52/92 | 61/158 |
| TAB-Base | 103/250 | 163/250 | 0.397686 | 53/92 | 50/158 |
| E2E-v6.3 | 106/250 | 145/250 | 0.354698 | 47/92 | 59/158 |
| SPARF M3 | 85/250 | 129/250 | 0.315022 | 47/92 | 38/158 |
| SPARF M4 | 95/250 | 133/250 | 0.341509 | 51/92 | 44/158 |

**All five primary result rows are confirmed.**

The released official predictions match the stored `paper_iou` values. I verified the released 45.20% result locally. The separate 46.4% paper-text claim remains unverified in this repository-only review.

The three SPARF full-split result files contain exactly the expected numbers of distinct IDs. Their order and run IDs match their manifests.

No prediction threshold flips were found when recomputing the logged Dev IoUs at full precision.

Candidate-level oracle values can only be audited from the stored scalar fields because the corresponding candidate boxes were removed by the harness.

### 3.2 Corrected M4 deltas

| Metric | vs Official | vs TAB-Base | vs v6.3 |
|---|---:|---:|---:|
| Acc@0.5 | −7.20 pp | −3.20 pp | −4.40 pp |
| Acc@0.25 | −18.00 pp | −12.00 pp | −4.80 pp |
| mIoU | −0.079829 | −0.056177 | −0.013190 |
| Unique | −1.09 pp | −2.17 pp | +4.35 pp |
| Multiple | −10.76 pp | −3.80 pp | −9.49 pp |

Small differences from the overnight report arise from subtracting already rounded percentages.

### 3.3 Statistical significance

I independently calculated exact paired McNemar tests and performed 50,000 scene-cluster bootstrap resamples.

| Comparison | Improvements / regressions | Acc@0.5 delta | Exact p | Approx. scene 95% CI |
|---|---:|---:|---:|---:|
| M4 vs v6.3, all | 24 / 35 | −4.40 pp | 0.1925 | [−10.37, +1.98] |
| M4 vs v6.3, multiple | 13 / 28 | −9.49 pp | 0.0275 | [−17.26, −1.28] |
| M4 vs v6.3, unique | 11 / 7 | +4.35 pp | 0.4807 | [−3.85, +13.25] |
| M4 vs M3, all | 19 / 9 | +4.00 pp | 0.0872 | [+0.39, +7.86] |

The independently sampled overall confidence interval is consistent with the report.

The `multiple` deficit deserves priority. The apparent `unique` improvement is encouraging but remains uncertain. The M3-to-M4 improvement also requires controlled ablations and repeatability checks.

### 3.4 The Top-5 comparison is misleading

**Source:** `e2e_harness_eval.py:2226–2303,2347–2416,2540–2552`

The overnight report compares:

- M4 — 123/137, or 89.8%.
- v6.3 — 112/132, or 84.8%.

These ratios are correctly calculated from their logged fields. Their selection mechanisms differ materially.

M4 generates a geometric Top-5 shortlist. v6.3 uses a VLM shortlist capped at three for larger pools, a direct-finalist route for smaller pools, and an independent second-view shortlist.

The actual v6.3 shortlist distribution is:

| Logged finalist count | Queries |
|---|---:|
| 0, including single-candidate paths | 21 |
| 2 | 141 |
| 3 | 78 |
| 4 | 10 |
| 5 | 0 |

When both v6.3 views are considered, its oracle availability rises to **119/132 = 90.15%**.

The appropriate comparison is therefore:

| Metric | v6.3 | M4 |
|---|---:|---:|
| Pool oracle | 132 | 137 |
| Primary shortlist oracle | 112 | 123 |
| Oracle in complete verification candidate set | 119 | 123 |
| Conditional complete-set recall | 90.15% | 89.78% |

The claimed five-point shortlist advantage largely disappears under the broader comparison.

Equally, v6.3 has no recorded dual-extent oracle. Reporting its ordinary candidate oracle as an equivalent measured `multiExt` result should be avoided.

### 3.5 Telemetry and runtime

The usage logs reconcile exactly. Their cumulative counters agree with the individual usage rows.

| Metric | M3 Dev | M4 Dev | M4 Split-V |
|---|---:|---:|---:|
| Logged API responses | 515 | 711 | 867 |
| Responses/query | 2.060 | 2.844 | 2.890 |
| Input tokens/query | 2,610.05 | 4,166.62 | 4,314.13 |
| Output tokens/query | 655.00 | 1,979.32 | 2,071.18 |
| Mean recorded `elapsed_s` | 17.59 | 25.36 | 27.33 |
| Mean profiled time | 17.63 | 25.40 | 29.42 |
| Mean peak CUDA allocation, MiB | 2,003.94 | 2,001.35 | 2,020.66 |

The stage telemetry also reconciles with the report.

#### Truncation

- M4 Dev maximum recorded completion length was 1,166 tokens.
- Locked-Val maximum was 1,164 tokens.
- Neither M4 log contains a `finish_reason=length` warning.
- M3 contains one confirmed truncation at `idx=8`, usage call 434.

There is **no supporting evidence that M4's 1,536-token limit caused the `multiple` deficit**.

The client still needs structured logging of the effective thinking budget and completion finish reason. The current implementation can remove unsupported thinking parameters during retries without recording that change in the experiment manifest.

#### Runtime qualification

Locked-Val contains a real timeout.

```text
[e2e] idx=273 第1次异常: The read operation timed out
```

That query reports `elapsed_s=14.98` while its profiler records `630.521` seconds.

The difference arises because the profiler spans the outer retries, while the successful inner execution has its own elapsed timer.

The v6.3 log similarly contains three recovered timeouts.

The M4 speed improvement is genuine. The quoted 3.47× ratio is a comparison of recorded per-query timers. It should not be described as a rigorously controlled wall-clock speedup.

Peak VRAM is measured using PyTorch `max_memory_allocated()`. It excludes other device allocations and the remote VLM infrastructure. The reported M4 maximum corresponds to approximately **3.67 GiB of PyTorch allocation**.

#### Shutdown and billing

The final Locked-Val log shows completion at 08:44:32 and entry into the 600-second shutdown delay. It does not establish the actual power state or billing cessation at 08:47.

I did not access AutoDL. The billing claim remains outside the independently verified evidence.

### 3.6 Locked-Val-300 integrity

I verified all 300 prediction-to-annotation joins, the GT-free input file, its canonical manifest SHA-256, object disjointness against Dev-250 and actual scene membership.

| Subset | Queries | Scenes | Acc@0.5 | Acc@0.25 | mIoU |
|---|---:|---:|---:|---:|---:|
| All | 300 | 134 | 32.33% | 52.67% | 0.310045 |
| Scene-disjoint | 114 | 21 | 31.58% | 51.75% | 0.304711 |
| Dev-scene, object-disjoint | 186 | 113 | 32.80% | 53.23% | 0.313314 |
| Unique | 98 | 70 | 44.90% | 69.39% | 0.424457 |
| Multiple | 202 | 125 | 26.24% | 44.55% | 0.254538 |

All reported point estimates are confirmed.

Additional findings:

- The inference annotation contains zero `gt_bbox` fields.
- All 300 SPARF prediction rows have null GT-dependent IoU metrics.
- All 300 scene/object pairs are distinct.
- Zero overlap was found with Dev scene/object pairs.
- All 21 claimed unseen scenes are absent from Dev-250.
- The manifest configuration matches M4 Dev.

However, the scene-disjoint minus seen-scene difference of −1.22 pp has an independently estimated scene-bootstrap 95% interval of approximately **[−14.12, +12.89] pp**.

This sample supports a finding of *no clearly detected scene-disjoint degradation*. It cannot establish zero memorization or statistical equivalence.

The two strata also have different unique/multiple compositions and were constructed with different sampling priorities.

#### Split-V type inconsistency

Six annotated rows contain different `type` and `mesh_type` values.

```text
11, 54, 147, 171, 201, 284
```

All six are labeled `unique` in the primary type field and `multiple` in the mesh-derived field.

Using mesh-derived types would change the conditional results to:

- Unique — 44/92 = 47.83%.
- Multiple — 53/208 = 25.48%.

Furthermore, `build_locked_val_split.py:362–364` currently overwrites `type` during GT attachment, whereas the pulled artifact preserves `type` and adds `mesh_type`.

The generating workflow and repository implementation need reconciliation.

#### Sealed-split qualification

`build_locked_val_split.py:392–424` reads Holdout annotations for exclusion and can read the Nr3D annotation file for scene membership.

That is compatible with metadata-only split construction when properly authorized. It means the report's assertion that the sealed files were literally untouched cannot be established.

I did not open either sealed dataset. No independent claim about their historical access or evaluation is made here.

---

## 4. True Root Cause of the `multiple` Gap

### 4.1 The overall geometric advantage does not extend to `multiple`

This is the central research finding.

| Metric on `multiple`, n=158 | v6.3 | M3 | M4 |
|---|---:|---:|---:|
| Pool oracle hits | 84 | 82 | 82 |
| Pool oracle accuracy | 53.16% | 51.90% | 51.90% |
| Primary shortlist oracle hits | 64 | 69 | 69 |
| Complete shortlist oracle hits | 71 | 69 | 69 |
| Final hits | 59 | 38 | 44 |
| Final accuracy | 37.34% | 24.05% | 27.85% |

M4's overall oracle advantage comes from `unique`, where its pool contains 55 hits compared with v6.3's 48.

On `multiple`, M4 has two fewer oracle hits and two fewer oracle hits available across the complete verification shortlist.

The remaining gap comes largely from converting available candidates into correct selections.

### 4.2 Exact paired failure decomposition

There are 28 `multiple` queries where v6.3 succeeded and M4 failed.

| M4 failure mechanism | Count | Share of 28 losses |
|---|---:|---:|
| Pool oracle below 0.25 | 2 | 7.1% |
| Pool oracle between 0.25 and 0.50 | 11 | 39.3% |
| Correct candidate dropped before Top-5 | 6 | 21.4% |
| Correct candidate available, wrong final selection | 9 | 32.1% |

M4 also wins 13 `multiple` queries that v6.3 loses, producing the net loss of 15.

**Thirteen of the 28 paired losses cannot be recovered by ordinary backend reranking of the existing selected boxes.**

A backend-only route remains reasonable for fast iteration. The frontend and extent failures must remain active research tracks.

### 4.3 v6.3's complementary view has demonstrated value

The v6.3 logs retain both `pred_iou_single_view` and `pred_iou_pre_refine`.

For `multiple`:

| Stage | Correct predictions |
|---|---:|
| Single-view decision | 51 |
| After complementary-view arbitration | 58 |
| Final prediction | 59 |

Seven recorded recoveries are associated with complementary-view arbitration.

```text
88, 90, 93, 133, 143, 146, 211
```

This is much stronger empirical justification for complementary visual evidence than for increasing the finalist count arbitrarily.

Five of those seven descriptions do not contain the literal directional terms `left`, `right`, `front` or `behind`.

**Recommendation:** Trigger complementary-view verification based on ambiguity, visibility and relational evidence as well as directional language.

### 4.4 Structural weakness in M4's pairwise verification

**Source:** `sparf_canonical_view.py:688–740`

Pass-2 receives:

- A new BEV containing only two highlighted candidates.
- Two separately optimized RGB crops.
- Pairwise offsets, size, anchor distances and factor scores.

It loses several useful signals available to Pass-1.

- The wide co-visible RGB context.
- The complete finalist ordering.
- Other neighboring candidate identities.
- Explicit global ordinal ranks.
- The original P1 visual and relational rationale.

This is especially problematic for queries such as `idx=9`.

> “the office chair is black and is pushed out from the desk. the chair is the second from the right.”

The M4 Pass-2 rationale selects the rightmost chair. A binary comparison cannot reliably establish second-from-right among eleven detected candidates when the other candidates' global ordering is absent.

The verification prompt should retain global rank, relevant neighboring instances and the evidence needed to evaluate the original relation.

### 4.5 Runner-up selection

**Source:** `sparf_pipeline.py:635–646`

The implementation uses the parsed VLM runner-up when valid. Otherwise it chooses the highest-ranked factor-graph finalist other than the selected ID.

That fallback is deterministic and technically valid.

The problem is that the fallback's provenance is not logged, and the parser requests no complete P1 ranking. Consequently, the repository has no evidence that a recoverable target ranked third in Pass-1.

The proposed three-way verifier is a reasonable hypothesis. Its recoverable-hit estimate is currently unknown.

### 4.6 Reference-frame and anchor analysis

The core BEV coordinate transform is internally consistent.

- `sparf_factor_graph.py:514–550` uses the expected right-vector convention in a Z-up world.
- `sparf_canonical_view.py:173–196` maps positive forward toward the top of the rendered image.
- `sparf_superpoints.py:457–547` separates depth and color projection.
- The existing M1 tests check the principal sign conventions.

I found no evidence of a universal left/right mirroring bug.

There are, however, several more subtle structural defects.

| Finding | Source | Consequence |
|---|---|---|
| `T_best` is simply the first active pose | `sparf_pipeline.py:422` | The fallback heading need not represent the query's viewing direction |
| Compass and room-position phrases can activate `ROOM_ENTRY` | `sparf_factor_graph.py:32–38` | A cardinal direction can be interpreted through an unrelated door-facing convention |
| Multiple-anchor directional scores may use candidate-local anchor frames | `sparf_factor_graph.py:752–765` | The score and the globally displayed BEV can describe different coordinate frames |
| The metric table computes L/R rank among shortlisted candidates | `sparf_factor_graph.py:896–915` | Global ordinal relations can become misleading |
| Pairwise prompt asserts directional relationships even in proximity-only modes | `sparf_canonical_view.py:720–736` | Arbitrary frame directions can sound authoritative |
| Pairwise comparisons operate on rounded offsets | `sparf_factor_graph.py:826–827` | Equal or nearly equal positions can be presented as exact directional relationships |

The front-to-back ordinal sign logic at `sparf_factor_graph.py:684–687` also requires explicit semantic tests. Its ordering is opposite the corresponding signed `front` predicate if rank one is intended to mean maximum frontward displacement.

#### Anchor normalization comparison

Live M4 and v6.3 share `parse_query_targets`.

In the actual Dev records:

- All 250 target classes agree between M4 and v6.3.
- Explicit-anchor lists differ in only 13 queries.
- Only one of the 28 paired `multiple` losses has a different explicit-anchor list.

Parser differences alone are therefore unlikely to explain the gap.

The implementations still differ materially downstream. v6.3 scans ordinary anchor classes and uses explicit anchors for landmark ranking. M4 scans explicit anchors plus selected architectural cues, with different frame counts and clustering thresholds.

These differences should be evaluated on matched cached parses.

---

## 5. Edge Cases & Risks

### 5.1 Pillar I — Frustum and shared vision

**Files:** `sparf_frustum.py`, `sparf_pipeline.py`

- All 250 M4 Dev records report `submodular_frustum`. The fallback path is not implicated in the observed full-split failures.
- The early `all_frames` return occurs before the normal pose-validity filter.
- Shared-vision failures can silently fall back on several broad exception classes.
- `shared_vision_used=False` can mean a complete cache hit or actual fallback. Those cases require separate telemetry.
- A successfully recovered synonym pool does not replace `active_frame_obs` with its synonym observations. Later zoom reconstruction may discard the evidence that produced the successful pool.

The synonym issue is latent in these runs. No successful synonym fallback was recorded in M4 Dev.

### 5.2 Pillar II — Candidate construction and extent selection

**Source:** `sparf_superpoints.py:1586–1596,1614–1623,1643–1669,1788–1825`

Important risks include:

1. Dense-scene single-view filtering can discard genuine small objects before factor-graph scoring.
2. Splitting a cluster copies its original node membership into both child clusters, allowing both to inherit mask evidence from the unsplit object.
3. Fragment completion can merge nearby disjoint-frame clusters without sufficiently strong semantic evidence.
4. The fitted complete box is not guaranteed to geometrically contain the atomic box because both are robustly refitted.
5. The tightness gate favors the three frames with greatest extension gain, which can overrepresent favorable views.

Only five M4 final predictions selected `complete`. The current extent gate is highly conservative.

The disabled winner-zoom refinement should remain disabled until it is evaluated separately. The M3 smoke logs confirm a mean IoU reduction from approximately 0.2627 to 0.2219. The individual rows show mixed effects, including some improvements and many unchanged zero-IoU cases.

### 5.3 Pillar III — RGB renderers

The RGB projection logic is broadly plausible, but current tests do not establish end-to-end pixel correctness.

- The RGB crop renderer can produce blank candidate panels while returning a successful image because another panel rendered.
- Independent candidate crops may show incompatible camera headings.
- Missing depth causes projection to fall back to in-front-of-camera visibility.
- BEV percentile clipping can exclude peripheral candidate corners or anchors.
- The five-color palette is reused modulo five. Top-7 immediately creates repeated candidate colors.
- Three 540-pixel panels exceed the configured 1,280-pixel longest side and would be downscaled by the API client.

Top-7 and three-way verification require a corresponding visual-layout revision.

### 5.4 Parser and API reliability

**Source:** `sparf_canonical_view.py:945–1027`, `client.py:293–305,336–404`

The parser's fallback expressions allow several invalid inputs to become accepted predictions.

- Python booleans are instances of `int`.
- A malformed numeric selection can match an integer prefix.
- An invalid JSON `pick` can potentially be superseded by a hash-number match elsewhere in the response.

Additionally, rebuilding the API body for another compatibility fallback can reintroduce previously rejected thinking parameters.

Recommended behavior:

- Require exact integer IDs and reject booleans.
- Treat structurally valid JSON with an invalid explicit `pick` as invalid.
- Record truncation and unsupported-parameter fallback per request.
- Preserve removed-parameter state across retries.
- Avoid process-global environment mutations if parallel inference is introduced.

### 5.5 GT isolation and development-set contamination

The main inference function does not receive `gt_bbox`, `object_id` or `type` as direct parameters. The wrapper computes IoU after inference. This separation is sound in the normal live path.

Two qualifications remain.

**Cached overrides:** The harness passes the entire cached JSON record to the inference function. A cache created from result rows could contain GT-derived metrics. Use a strict allowlist and construct a sanitized parse object.

**Dev prompt exposure:** `e2e_harness_eval.py:350–354` contains exact Dev descriptions from indices `108` and `199`, plus a close variant of `248`.

These examples do not disclose GT boxes, but they constitute development-query exposure. Document them and replace them with independently authored examples before claiming clean evaluation on unseen language.

### 5.6 Git hygiene and legacy compatibility

#### Legacy signature

I compared the current 52-key default `cfg_sig` block against the pre-modification version in Git. The block is identical.

The new SPARF fields are guarded by `args.arch != 'legacy'`.

**The default legacy signature is preserved.**

Two qualifications:

- Optional profiling and dump-only flags add their existing conditional fields.
- The historical v6.3 manifest contains 51 keys and lacks `dual_view_always`. It is therefore not a 52-key compatibility fixture.

The default legacy behavior should also be regression-tested with cached dump-only operation because the client-construction condition changed outside the architecture branch.

#### Working tree

`AGENTS.md` is tracked, absent from the working tree, and shown as an unstaged deletion. Its tracked Git blob exists. The available metadata does not identify who deleted it or why.

Git also reports substantial historical artifact deletions and access errors. Some paths produced `Permission denied` during inspection. Those must not be assumed to be intentional removals.

The working tree includes untracked SPARF source modules, tests, scripts, experimental results, logs and temporary directories.

**Pre-commit requirement:** Review and stage an explicit source allowlist. Avoid blanket staging or cleanup operations. Resolve the missing `AGENTS.md` separately after establishing the intended repository state.

---

## 6. Concrete Revision Recommendations

### Priority P0 — Establish a reproducible CPU replay contract

Implement a new versioned schema, for example `sparf_pool_v2`.

| Component | Required contents |
|---|---|
| Experiment identity | Schema version, source digest, effective configuration, parser/prompt revision, model identity |
| Query identity | `idx`, scene, description digest, sanitized full parse, lexical hierarchy |
| Scene geometry | Exact inference scene points/colors, alignment matrix, camera calibration |
| RGB-D assets | Original RGB bytes, lossless depth, actual dimensions, depth scale and per-frame poses |
| Frame selection | Ordered base frame IDs, zoom frame IDs, active frame sequence |
| Candidate geometry | Stable IDs, exact selected points, atomic and complete boxes, selected extent, tightness evidence |
| Anchor geometry | Stable anchor IDs, labels, exact points, boxes and provenance |
| Reference frame | Requested mode, effective mode, directional validity, origin, axes, primary anchor |
| Factor graph | Complete ranked list, per-candidate factors, NMS decisions and finalist IDs |
| Replay evidence | Selected RGB frames, visibility, projected rectangles, crop transforms, render parameters |
| Rescue branches | Initial pool, optional replacement pool, eligibility and trigger metadata |
| Integrity | Per-file digest, completion marker and schema validation |

Deduplicate scene frames across queries using content-addressed storage. The query-level records should reference the shared assets.

For full flexibility, preserve every active inference RGB-D frame rather than only the selected best crop. The M4 records average approximately 25 active frames per query, and repeated scene use should make deduplication worthwhile.

If storage constraints prohibit raw-frame preservation, implement a restricted replay mode with precomputed projection evidence and unannotated image assets. Clearly document which alternative layouts and view-selection policies it can support.

#### Required rescue policy

Choose one explicitly:

1. Freeze the pre-VLM candidate pool and disable post-VLM rescue for every backend ablation.
2. Precompute and store the eligible rescue branches.
3. Record original live rescue branches and permit exact historical replay only.

Option 1 is the cleanest initial research comparison. Option 2 offers the greatest flexibility at additional GPU cost.

Do not silently equate a frozen pre-VLM pool with the original M4 end-to-end system.

### Priority P1 — Fix evidence capture before increasing finalist counts

Record:

- Complete factor-graph ranking and suppression history.
- Structured Pass-1 ranking, preferably at least three IDs.
- Pass-1 selected bounding box.
- Runner-up and its origin.
- Pass-2 participants, selected box and verdicts.
- Frame selection and visual coverage per candidate.
- Both available extent boxes for every candidate.
- Effective API settings and retry outcomes.

After inference, derive the following diagnostic quantities in the evaluation layer.

```text
pool_oracle
top5_oracle
top7_oracle
p1_top2_oracle
p1_top3_oracle
p1_pick_iou
p2_pick_iou
winner_atomic_iou
winner_complete_iou
final_iou
```

This provides the evidence needed to distinguish ranking failures, evidence failures, verification regressions and extent failures.

### Priority P2 — Restore complementary evidence and global ordinal reasoning

**Highest expected backend ROI.**

The current M4 failures support the following changes.

- Preserve a shared wide RGB view during verification when available.
- Supply a genuinely complementary view selected for visibility and angular diversity.
- Retain global rank, not only finalist-relative rank.
- Show neighboring relevant instances in neutral colors.
- Bind each directional relation to an explicit anchor instance.
- Avoid unsupported directional assertions when the reference frame is uncertain.
- Require a reasoned correction when Pass-2 overturns a confident Pass-1 prediction.

Among the 28 available-oracle wrong selections, 16 contain literal directional terms and use `ANCHOR_FACING` or `ROOM_ENTRY`. This supports targeted directional verification.

It does not justify restricting the improvement to that subset.

### Priority P3 — Evaluate Top-7 and three-way verification separately

All 14 M4 Top-5 drops occur in pools with at least ten candidates. This is genuine evidence supporting a dense-pool strategy.

However, the current artifacts do not establish how many of those 14 are recoverable at rank six or seven.

| Proposed change | Evidence | Recommendation |
|---|---|---|
| Dense Top-7 | All 14 drops occur in dense pools | Measure offline Top-7 oracle first |
| Three-way Pass-2 | 18 of 28 wrong selections have at least eight candidates | Measure P1 Top-3 coverage first |
| Always increase context | Additional image and reasoning cost | Avoid until controlled evidence supports it |

A perfect recovery of all 14 Top-5 drops would add only **5.6 pp**, before accounting for regressions. It cannot independently reach 45%.

I recommend the following ablation order.

1. Frozen M4 reference.
2. Top-7 only.
3. Improved binary verification with preserved global context.
4. Three-way verification only.
5. Complementary view only.
6. Best predeclared combination.

Do not introduce all changes simultaneously.

### Priority P4 — Redesign dual-extent selection

The nine additional multi-extent oracle hits are real.

| Query | Selected-box oracle | Multi-extent oracle | Pass-2 used |
|---|---:|---:|---|
| 70 | 0.4268 | 0.5268 | Yes |
| 178 | 0.3856 | 0.5040 | Yes |
| 245 | 0.4009 | 0.6400 | Yes |
| 163 | 0.4688 | 0.5904 | No |
| 214 | 0.4688 | 0.5904 | No |
| 161 | 0.3409 | 0.6093 | No |
| 223 | 0.4839 | 0.5333 | Yes |
| 5 | 0.4472 | 0.5222 | No |
| 176 | 0.4963 | 0.5634 | Yes |

The proposed Pass-2-only extent overlay would miss four of the nine opportunities under the currently observed routing.

Among the five that did enter Pass-2, four have near-zero final IoU. They likely also require identity correction. The current artifacts cannot establish whether their chosen candidate possesses the successful alternate extent.

Furthermore, `163` and `214` describe the same physical object in the same scene. These nine query-level opportunities represent eight distinct scene/object pairs.

**The defensible theoretical upper bound is +3.6 pp across the entire pool.** The proposed existing Pass-2 route exposes at most five opportunities, equivalent to +2.0 pp before identity errors, gating and regressions.

The recommended design is to separate identity selection from extent selection logically while allowing a shared API request where appropriate.

Use the existing tightness evidence as a default, then expose alternative extents only when their projection is informative and reliable. Include a route for confident single-pass winners.

Measure the winner-specific dual-extent oracle before building an elaborate visual selector.

---

## 7. Missing Tests / Verification Checks

The four named test files contain 40 test methods in total.

| Test file | Methods |
|---|---:|
| `test_sparf_m1.py` | 11 |
| `test_sparf_m2.py` | 11 |
| `test_sparf_m3.py` | 4 |
| `test_r1_gpu_scripts.py` | 14 |

Some tests conditionally skip when frozen-pool assets are unavailable.

The existing tests cover useful synthetic geometry, shared-vision fallback, prompt structure, basic reference-frame signs and legacy configuration behavior. They do not sufficiently cover M4's new execution paths.

I inspected these tests without executing them. The claimed 40/40 passing status remains subject to Stage 5 verification.

### Mandatory new tests

| ID | Test | Acceptance criterion |
|---|---|---|
| T01 | Legacy signature fixture | Default legacy configuration retains exactly 52 keys and the pre-change signature |
| T02 | SPARF signature differentiation | Changing budget, prompt, source revision or verification policy changes `run_id` |
| T03 | Incompatible resume | M3/M4 output mixing is rejected |
| T04 | Empty explicit-anchor replay | An empty list remains empty |
| T05 | Parse-cache validation | Reject duplicate IDs, wrong scenes, missing hashes and mismatched descriptions |
| T06 | Threshold-sensitive SAM cache | Query permutation and cold/warm cache produce equivalent detections |
| T07 | GT isolation | Changing GT boxes, labels or object IDs cannot affect inference |
| T08 | Pass-2 destructive flip | Preserve both decisions and correctly classify the flip |
| T09 | Runner-up validation | Handle null, identical, invalid and missing runner-up IDs |
| T10 | Strict response parser | Reject booleans, fractional IDs, ambiguous prose and invalid JSON picks |
| T11 | Reference-frame semantics | Verify front/back ordinal direction, multiple anchors, missing doors and cardinal language |
| T12 | RGB projection | Validate nonidentity alignment, unequal intrinsics, camera transforms, occlusion and resized images |
| T13 | Top-7 visualization | Seven distinguishable candidates and readable final API image |
| T14 | Pairwise blank panel | Missing visual evidence cannot silently become an ordinary verification pair |
| T15 | Pool round trip | Reproduce candidate geometry, factors, ranking, frame selection and rendered inputs |
| T16 | Rescue branch replay | Preserve candidate identity and the selected branch |
| T17 | Dual-extent selection | Exercise correct expansions, harmful expansions and skipped-P2 winners |
| T18 | Client fallback | Verify effective budget, unsupported parameters, retries and length termination |
| T19 | Split-V attachment | Preserve original type, write separate mesh type and retain an immutable GT-free input |
| T20 | Output reconciliation | Reject unexpected IDs, duplicate rows, incomplete assets and unhandled runtime errors |

The current `test_sparf_m3.py:146–151` primarily checks source-string ordering for the legacy guard. Retain the stronger executed-manifest test in `test_r1_gpu_scripts.py:122–153` and extend it with fixed signature fixtures.

---

## 8. Prioritized Execution Roadmap and Gates

The numerical thresholds below are recommended engineering acceptance criteria. They are proposed safeguards for the next cycle.

### Stage A — Existing-artifact audit

**GPU cost: zero. API cost: zero.**

1. Preserve historical M3/M4 outputs and their current manifests.
2. Correct the misleading Top-5 comparison.
3. Produce the paired `multiple` failure taxonomy.
4. Document Split-V type discrepancies.
5. Establish corrected timing and API accounting.
6. Document the historical 20-query stress-set selection.

**Gate:** All 250/250/300 primary result rows reconcile exactly, with no unexplained metric discrepancies.

The principal numerical portion of this gate has been independently verified in this review.

### Stage B — Reproducibility corrections

**GPU cost: zero. API cost: zero.**

Fix, in order:

1. SPARF configuration signatures.
2. Cached explicit-anchor handling and complete parse schema.
3. SAM3 threshold-aware caching.
4. P1/P2 decision logging.
5. Strict parsing and API telemetry.
6. Split-V annotation attachment behavior.
7. M4 script version labeling and failure-safe shutdown handling.

**Gate:** All applicable existing tests and new deterministic regression tests pass in Stage 5, with skips explicitly listed.

### Stage C — CPU-only replay implementation

**GPU cost: zero. API cost: zero.**

Build the new writer and reader against synthetic RGB-D scenes and mocked model outputs.

Require:

- No external ScanNet frame paths during replay.
- No implicit API request in dump-only mode.
- Exact candidate IDs and finalist ordering.
- Matching frame selection and visibility.
- Equivalent rendered inputs under pinned rendering dependencies.
- Fail-fast behavior for missing or corrupted assets.

**Gate:** Complete synthetic online-to-offline parity, including a three-candidate verification scene, a seven-candidate room and a rescue branch.

### Stage D — Small real-GPU pilot

Run a small Dev-only pilot before the full dump. Include dense scenes, repeated prompts, an empty explicit-anchor case, a directional query, a dual-extent case and a rescue case.

Measure actual:

- GPU runtime.
- CPU processing time.
- Compressed artifact size.
- Transfer volume.
- Online/offline rendering agreement.
- Candidate and ranking agreement.

**Gate:** Zero unexpected API calls, complete assets, deterministic replay and explicit approval of the measured full-run estimate.

The proposed 35-minute estimate is optimistic. M4's measured SAM3 and VC/cluster stages alone sum to approximately **41.5 minutes for 250 queries**. Serialization and frame preservation add overhead, although disabling rescue and other optimizations could reduce some costs.

### Stage E — Full Dev-only dump and backend iteration

After pilot success, run the full Dev pool export.

Offline geometric evaluation and cached-response replay can run locally without GPU or API expenditure. New VLM prompts and changed image inputs still incur API cost unless a local model or exact response cache is used.

Establish scene-grouped development and internal validation subsets. Freeze the comparison protocol before evaluating combinations. Avoid selecting thresholds through repeated inspection of individual failure cases.

**Recommended promotion gates:**

- Demonstrate additional oracle coverage before promoting Top-7.
- Demonstrate positive net accuracy contribution from verification.
- Demonstrate that dual-extent decisions recover more hits than they destroy.
- Improve `multiple` without a material `unique` regression.
- Report accuracy, latency, tokens and scene-cluster uncertainty together.

### Stage F — Gate before another Split-V execution

Require one frozen, fully specified configuration that achieves:

| Criterion | Recommended gate |
|---|---:|
| Dev Acc@0.5 | At least 113/250, or 45.2% |
| Dev multiple Acc@0.5 | At least 59/158, or 37.34% |
| Dev unique Acc@0.5 | At least 47/92, or 51.09% |
| Dev mIoU | At least 0.3547 |
| Inference integrity | No unresolved cache, signature or replay discrepancies |
| Budget | Explicitly recorded and approved |
| Reproducibility | Confirmed repeatability on a predetermined subset |

A 45%–48% Dev target requires **18–25 additional net hits** over M4. That is a substantial improvement, and it remains a research objective.

Split-V has already been observed. Treat its next execution as a predefined validation comparison, not a fresh untouched blind benchmark.

### Stage G — Gate before unsealing Holdout-250 or Nr3D-250

Keep both sealed until:

1. The final architecture and all hyperparameters are frozen.
2. The Dev improvement is reproducible and supported by paired analysis.
3. The single predefined Split-V confirmation shows acceptable generalization.
4. The evaluation protocol, expected sample counts and failure handling are fixed.
5. The user explicitly authorizes the sealed evaluation.

---

## Final Assessment

**SPARF-3D deserves continued development. The current overnight evidence supports a revised next phase.**

The highest-value immediate work is:

1. **Fix experiment identity, cache determinism and decision logging.**
2. **Build a faithful RGB-D offline replay system.**
3. **Restore complementary-view evidence and global ordinal reasoning.**
4. **Measure Top-7, three-way verification and dual-extent headroom independently.**
5. **Run the full GPU dump only after replay parity is demonstrated.**

The strongest research opportunity is improving the conversion of geometrically available `multiple` candidates while preserving the frontend's efficiency.

**Current GPU gate: NO-GO.**  
**Current engineering gate: GO WITH REVISIONS.**  
**Sealed evaluation gate: NO-GO.**

---

*Read-only compliance: No repository files were created, modified or deleted. No Python environment was invoked, no elevation was requested, no Git commit or push was performed, and no AutoDL or SSH access was attempted. The review is returned inline rather than written to `CODEX_REVIEW_sparf_overnight_audit.md`, in accordance with the explicit read-only boundary.*