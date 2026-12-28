# CODEX_REVIEW_post_e2_route_selection

## 1. Summary Verdict

**Preliminary verdict — Conditional GO for Route C → Route B, with Route A as a diagnostic experiment.**

**Review status — BLOCKED by filesystem permissions.** I stopped inspection after two directory-access failures, as required by operational boundary 5. No files were modified, no Python environment was invoked, and no remote connections were made.

The evidence inspected before stopping already reveals several material problems with the proposed plan. The following is a partial review, with unverified conclusions explicitly identified.

### Exact inspection errors

The requested source file was missing.

```text
Select-String : 找不到路径“D:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\TAB-Agent\agent\tools\sparf_3d_lift.py”，因为该路径不存在。
CategoryInfo          : ObjectNotFound
FullyQualifiedErrorId : PathNotFound,Microsoft.PowerShell.Commands.SelectStringCommand
```

The following two directory inspections failed with access-denied errors.

```text
Get-ChildItem : 对路径“D:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\tab_cloud\e2e_results\frozen_pool_dev250”的访问被拒绝。
CategoryInfo          : PermissionDenied
FullyQualifiedErrorId : DirUnauthorizedAccessError,Microsoft.PowerShell.Commands.GetChildItemCommand
```

```text
Get-ChildItem : 对路径“D:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\tab_cloud\e2e_results\sparf_pool_v2_dev250”的访问被拒绝。
CategoryInfo          : PermissionDenied
FullyQualifiedErrorId : DirUnauthorizedAccessError,Microsoft.PowerShell.Commands.GetChildItemCommand
```

The actual tools directory contains `sparf_superpoints.py`, `sparf_frustum.py`, and `sparf_pool_v2.py`. The plan’s reference to `sparf_3d_lift.py` needs correction.

---

## 2. Blocking Flaws

### B1. The SPARF frontend configuration is materially mischaracterized

**Severity — Critical**

The plan repeatedly attributes SPARF’s geometric deficiencies to 16-frame sampling and mask erosion.

The actual production export script, `tab_cloud/run_sparf_pool_v2_dev250.sh`, lines 47–57, specifies the following configuration.

| Parameter | Actual configuration |
|---|---:|
| `k_frames` | 24 |
| `anchor_frames` | 12 |
| `sparf_k_zoom` | 8 |
| `sparf_soft_thresh` | 0.22 |
| `sparf_seed_thresh` | 0.42 |
| `sparf_support_thresh` | 0.22 |
| `sparf_tau_fine` | 0.55 |
| `sparf_nms_iou` | 0.45 |

The corresponding `pool_v2_dev250_meta.jsonl.manifest.json` also records `k_frames=24` and `erode_mask_px=0`.

Whether the SPARF implementation internally overrides or ignores these parameters remains unverified.

**Required revision:** Remove the asserted 16-frame/erosion diagnosis until the actual sampling and lifting execution paths have been traced. Distinguish configured frame counts from effective frame counts.

### B2. The claimed VLM conversion advantage mixes multiple mechanisms

**Severity — Critical**

An existing repository artifact provides particularly important evidence overlooked by the plan.

`tab_cloud/e2e_results/summary_suite_a_full250.txt` reports the following matched-pool results.

| E2E-v6.3 configuration | Hits | Acc@0.5 |
|---|---:|---:|
| Single-view, pre-refinement | 97 | 38.80% |
| Dual-view, pre-refinement | 104 | 41.60% |
| Dual-view with core refinement | 106 | 42.40% |

The recorded incremental contributions are:

- Dual-view verification gained **7 hits**, with zero losses and McNemar `p=0.0156`.
- Core refinement gained **2 hits**, with zero losses and McNemar `p=0.5000`.

Consequently, describing `106/132` as the performance of a pure VLM selection backend is misleading. It includes downstream geometric processing.

Assuming the stated oracle denominator applies to these rows, the approximate decomposition is:

| Stage | Nominal conversion |
|---|---:|
| Single-view | 73.48% |
| Dual-view | 78.79% |
| Dual-view + refinement | 80.30% |

These ratios still require per-query verification because refinement may introduce hits outside the original oracle set.

**Required revision:** Report candidate availability, candidate selection and geometric refinement separately.

### B3. The claimed sealed evaluation splits require immediate provenance reconciliation

**Severity — Critical**

The plan describes Holdout-250 and Nr3D-250 as completely sealed.

The repository inventory already contains:

```text
e2e_results/suite_b_holdout/results_e2e_holdout.jsonl
e2e_results/suite_b_holdout/run_suite_b_audit.log
e2e_results/suite_c_nr3d/results_e2e_nr3d.jsonl
e2e_results/suite_c_nr3d/run_suite_c_audit.log
```

It also contains `RUN_REPORT_SUITE_B.md` and `RUN_REPORT_SUITE_C.md`.

Their existence establishes prior evaluation artifacts. It does not independently establish that their results influenced architecture development.

The plan must distinguish:

- Previously evaluated by a baseline.
- Previously inspected during development.
- Previously used for model selection.
- Completely untouched.

Split-V has also already been evaluated according to the supplied plan.

**Required revision:** Establish a split-exposure ledger before describing any split as sealed or untouched.

### B4. The union oracle is being interpreted too optimistically

**Severity — High**

The supplied counts imply the following contingency table.

| Oracle availability | Queries |
|---|---:|
| Both pools | 108 |
| Frozen only | 24 |
| SPARF only | 29 |
| Neither | 89 |
| Total | 250 |

The union oracle of 161 demonstrates complementary coverage. It does not establish that a single pipeline can retain that coverage under the same compute budget.

Starting from SPARF’s 137 oracle hits:

- Reaching 60% requires 13 additional net hits.
- Reaching 64% requires 23 additional net hits.
- The latter requires recovering almost every frozen-exclusive query while preserving SPARF’s existing hits.

That is an ambitious research hypothesis.

### B5. The proposed 78.6% extent-selector threshold is mathematically unsupported

**Severity — High**

The reported counts of 33 atomic-only and 9 complete-only cases establish the disadvantage of always replacing atomic boxes with complete boxes.

They do not establish a universal minimum selector accuracy.

Let:

- \(r\) denote the fraction of nine recoverable complete-only cases correctly switched.
- \(f\) denote the fraction of 33 atomic-only cases incorrectly switched.

Under the simplified oracle-level assumptions, the expected net gain is

\[
\Delta H=9r-33f.
\]

Positive gain requires

\[
r>\frac{33}{9}f.
\]

A conservative selector can be beneficial with low recall if its destructive-switch rate is sufficiently small.

Furthermore, pool-level extent availability does not establish availability on the particular candidate selected by the VLM.

**Required revision:** Classify unconditional extent replacement as unsuccessful. Treat selective geometric correction as unresolved.

---

## 3. Edge Cases & Risks

### 3.1 Existing experiments already constrain the architecture choice

The inspected `summary_suite_a_full250.txt` contains a useful matched-pool backend ablation.

| Backend | Acc@0.5 |
|---|---:|
| World coordinates, no table | 30.80% |
| Heading-aligned BEV, no table | 33.60% |
| World coordinates + table | 35.60% |
| Heading-aligned BEV + table | 38.40% |

The metric table gained 4.8 percentage points in each orientation. Heading alignment gained 2.8 points in each table condition.

The reported interaction was 0.00 percentage points, with a scene-bootstrap interval of `[-5.11, +5.04]` points.

This supports retaining metric information as a serious candidate component. It provides weaker evidence for a specific orientation mechanism.

The same report records a frontend improvement from AABB union to view-consensus clustering:

| Clustering | Oracle@0.5 |
|---|---:|
| AABB union | 39.20% |
| View consensus | 50.40% |

The difference was +11.20 points, with 39 gains and 11 losses.

This makes view-consensus clustering an important architectural control for any proposed frontend replacement.

### 3.2 The 56 near-misses are a GT-conditioned diagnostic subset

Running scene-point-cloud snapping exclusively on these 56 cases would create a biased estimate of deployable improvement.

A geometry intervention must also be tested against:

- Existing correct boxes.
- Incorrect-instance selections.
- Adjacent instances of the same category.
- Objects touching walls, floors and tabletops.
- Thin and partially observed objects.
- Cases where the existing box already overestimates extent.

The reported median volume ratio of 0.881 does not distinguish localization error, fragmentation, under-segmentation and incorrect candidate identity.

The actual point-cloud schema and claimed 120,000-point availability remain unverified because both pool directories were inaccessible.

### 3.3 Equal VLM model identity does not establish equal budget

The v6.3 launch script explicitly enables thinking and sets a maximum of 4096 tokens.

A fair comparison must account for:

- Query parsing.
- Shortlisting and verification.
- Rescue calls.
- Input imagery and image resolution.
- Thinking and generated tokens.
- Retries and invalid responses.
- SAM3 frame-prompt evaluations.
- Adaptive zoom and refinement.

The offline SPARF export explicitly uses cached parsing and requires zero API calls during export. That does not eliminate parsing cost from an end-to-end system comparison.

### 3.4 The target improvement is statistically demanding

On 250 queries, each additional hit contributes 0.4 percentage points.

| Target | Required hits | Gain over v6.3 |
|---|---:|---:|
| Exceed released 45.20% | 114 | +8 |
| Exceed reported 46.40% | 117 | +11 |
| Reach 48.00% | 120 | +14 |
| Reach 50.00% | 125 | +19 |

A point estimate exceeding the official number does not establish decisive superiority. Paired predictions and scene-level uncertainty are needed.

---

## 4. Concrete Revision Recommendations

### 4.1 Recommended route

| Route | Preliminary verdict | Role |
|---|---|---|
| A | Conditional GO | Backend diagnostic |
| B | Conditional GO | Longer-term architecture objective |
| C | **Preferred starting point** | Primary development backbone |
| Direct two-pool ensemble | NO-GO for the main method | Oracle diagnostic only |

Preserve v6.3 as the operational reference. Evaluate SPARF components individually against this reference before introducing them into a unified implementation.

The existing matched-pool report already provides evidence for dual-view verification, metric information and view-consensus clustering. These components deserve priority over unverified explanations for complementary oracle coverage.

### 4.2 Minimum offline experiment matrix

The following is a proposed sequence, pending verification of the pool schemas.

| ID | Experiment | Decisive observable |
|---|---|---|
| D0 | Reconcile both pools against prediction records | Query-level oracle and prediction consistency |
| D1 | Cross-pool candidate attribution | Causes of the 24 and 29 exclusive successes |
| D2 | SPARF ranking with candidate limits 6 and 14 | Recoverable pruning losses and candidate count |
| D3 | Existing SPARF backend versus holistic backend on the same SPARF pool | Paired selection gain |
| D4 | Same backend comparison on the frozen pool | Transferability of backend improvement |
| D5 | Single-view versus dual-view with identical finalists | Independent verification contribution |
| D6 | Conservative scene-point geometry correction across all 250 queries | Recovered hits minus destroyed hits |
| D7 | Combined-pool diagnostic under a fixed candidate and VLM budget | Whether complementary proposals survive selection |

D0–D2 and the geometric portion of D6 should be CPU-only if the required data are stored.

D3–D5 and D7 may require paid VLM calls even without a local GPU.

### 4.3 Go/No-Go criteria

I recommend separating mathematical feasibility from experimental funding decisions.

For a target of at least 117 hits, the required upstream oracle coverage depends on achieved conversion.

| Measured conversion | Minimum oracle hits | Minimum oracle rate |
|---|---:|---:|
| 70% | 168 | 67.20% |
| 75% | 156 | 62.40% |
| 80% | 147 | 58.80% |
| 85% | 138 | 55.20% |

These are feasibility calculations, not performance forecasts.

**Proposed GPU investment gates**

- **Backend:** The replacement produces positive paired gains under matched candidate inputs and an audited inference budget.
- **Geometry:** The correction produces positive net gains across the complete development set using a GT-independent trigger.
- **Frontend:** Exclusive successes can be attributed to reproducible mechanisms that can coexist in one inference pipeline.
- **Combined feasibility:** The measured backend conversion and credible frontend coverage support at least 117 expected hits without relying on GT-conditioned selection.

Failure of the backend transplant should end Route A as a deployment candidate. Failure of geometric correction should end that specific intervention, while leaving other frontend improvements available.

### 4.4 Paper identity and novelty

A provisional scientific identity would be:

> We formulate training-free 3D visual grounding as a problem of preserving instance hypotheses across geometric reconstruction and language-conditioned disambiguation. The method constructs view-consistent object proposals, retains competing spatial interpretations through a shared candidate representation, and adaptively acquires complementary visual evidence when the initial observation is ambiguous. Geometry and semantic selection are evaluated independently to identify where proposal coverage translates into correct grounding.

Three claims would need direct empirical support.

1. **Geometric proposal preservation.** View-consistent reconstruction improves oracle coverage under matched segmentation and frame budgets.
2. **Language-conditioned hypothesis preservation.** Delaying irreversible candidate elimination improves multiple-instance grounding under matched proposal pools.
3. **Complementary-view disambiguation.** Adaptive verification improves paired grounding accuracy under an equal inference budget and transfers across evaluation splits.

Publication-level novelty remains unverified. The repository evidence supports an experimental direction, while a defensible novelty claim requires comparison against relevant prior work.

---

## 5. Missing Tests/Verification Checks

### P0 — Required before architecture selection

- [ ] Locate the actual SPARF lifting implementation and trace effective frame sampling, erosion, filtering and box construction.
- [ ] Verify both candidate-pool schemas and local asset availability.
- [ ] Recompute the 108/24/29/89 oracle contingency table from matched query identifiers.
- [ ] Establish whether the frozen pool corresponds exactly to the v6.3 prediction run.
- [ ] Verify whether geometric refinement creates hits outside the original oracle population.
- [ ] Establish whether Top-6 actually describes every Stage E-2 finalist set, given the presence of `select_finalists_adaptive_mmr`.
- [ ] Inspect `adjudicate_sparf_v3_from_state`, `build_v3_pass1_prompt`, `should_trigger_pass2_gated`, and the v6.3 adjudication branches.
- [ ] Audit split exposure and scene overlap.

### P1 — Required before GPU investment

- [ ] Replay candidate availability at each pruning stage.
- [ ] Record candidate-count distributions and gallery visibility.
- [ ] Separate camera-frame alignment errors from semantic selection errors.
- [ ] Measure geometry gains and regressions separately.
- [ ] Validate candidate identifiers after ranking, rendering and shortlisting.
- [ ] Audit cached parsing equivalence and total VLM expenditure.

### P2 — Required before publication claims

- [ ] Freeze architecture and hyperparameters before confirmatory evaluation.
- [ ] Report paired comparisons with scene-clustered uncertainty.
- [ ] Report unique/multiple performance alongside overall performance.
- [ ] Include comparable end-to-end inference costs.
- [ ] Establish the provenance of the released and paper-reported TAB-Official scores.
- [ ] Verify scientific novelty against prior literature.

---

**Final disposition — HOLD GPU expenditure pending completion of the source and pool audit.**

The strongest current recommendation is to retain v6.3 as the reference backbone, test SPARF contributions independently, and pursue a unified frontend only where controlled evidence supports the change.

The exact implementation-level explanation for the 24/29 exclusive oracle successes and the backend conversion gap remains unresolved because the mandatory inspection-stop condition was reached. No review file was created, in accordance with the read-only restriction.