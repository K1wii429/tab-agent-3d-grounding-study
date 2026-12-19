# Devil's Advocate Review Report (Seat 5 — DA)

## Manuscript Information
- **Title:** Decoupling Active Exploration and Global 3D Spatial Consensus: A Pareto-Optimal Diagnosis and Training-Free Framework for Multi-Instance 3D Visual Grounding
- **File Audited (Read-Only):** `d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\paper\draft_main_conference.md` (with raw claim verification against `tab_cloud\e2e_results\` and `tab_cloud\run_full250.sh`, `RUN_REPORT_v63.md`, `RUN_REPORT_v64.md`, `summary_suite_a_full250.txt`, `audit_full250_cpu_replay.txt`, `summary_suite_b_holdout.txt`, `summary_suite_c_nr3d.txt`, `TOP_VENUE_VALIDATION_PLAN.md`)
- **Seat / Mode:** Seat 5 — Fixed Devil's Advocate (`DA`), blind to peer outputs, read-only
- **Target Venues:** ACL Main / EMNLP Main / CoRL
- **Criteria Binding Status:** `criteria_binding_unavailable` (no author-confirmed `ReviewCriteriaBindingManifest` supplied; this report makes no formal venue-alignment claim and separates scientific validity from submission readiness)

---

## Strongest Counter-Argument

Strip away the Pareto framing and ask what this paper actually establishes on controlled evidence. Its central headline—that decoupling global 3D consensus (`E2E-Frozen`) outperforms active exploration (`TAB-Base`) on ScanRefer—rests on a **non-significant +1.20pp `Acc@0.5` difference** (`p = 0.8043`, scene-clustered 95% CI `[-5.91, +8.16]pp`) and a **non-significant +5.70pp `multiple@0.5` difference** (`p = 0.2327`, CI `[-3.27, +14.10]pp`), while simultaneously suffering **statistically significant regressions** in `Acc@0.25` (`-7.20pp`, `p = 0.0300` vs. `TAB-Base`; `-13.20pp` vs. `TAB-Official`) and `mIoU` (`-0.0430`, CI `[-0.0825, -0.0054]` vs. `TAB-Base`; `-0.0666` vs. `TAB-Official`). Worse, the comparison is **not matched**: repository scripts prove `TAB-Base` ran with `TAB_THINKING=0` and `TAB_IMG_MAX_SIDE=640`, whereas `E2E-Frozen` ran with `TAB_THINKING=1`, `TAB_IMG_MAX_SIDE=1024` (2.56× pixel area), and **2.22× more output/thinking tokens** (`2.93M` vs. `1.32M`). Meanwhile, `E2E-Frozen` is the peak of an undisclosed iteration sweep (`v2.1 → v6.3`, omitting `v3.1`, `v6.0`, `v6.1`, `v6.2`, and `v6.4` from Table 3) on the same 250 Dev queries; on the only scene-disjoint holdout (Suite B), accuracy drops `-4.00pp` to `38.40%` (`-2.80pp` below Dev `TAB-Base`), crashes to **26.47%** on the 8 truly unseen non-Nr3D scenes, lacks any paired `TAB-Base`, and supports "zero overfitting" only with an underpowered `p = 0.3621` and a 22.56pp-wide CI (`[-14.77, +7.79]pp`). Without running `E2E-Frozen` on `Qwen3-VL-32B-Instruct`, even the `-2.80pp` to `-9.60pp` deficits against `TAB-Official` cannot be blamed on the backbone. Reject: underpowered, confounded, over-iterated on `n = 250`, and framed as a "clean paradigm law" unsupported by its own numbers. *(258 words)*

---

## Issue List

### CRITICAL

#### DA-C1 — Confounded "Matched-Backbone" Comparison (`TAB_THINKING`, Image Resolution, and Output Tokens)
- **Dimension:** Experimental Validity / Causal Attribution
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L7` ("Evaluated strictly on the identical ScanRefer 250 split and VLM backbone (`qwen3.5-35b-a3b`), `E2E-Frozen` achieves 42.40% Acc@0.5"); `manuscript-text: draft_main_conference.md:L126` ("`TAB_THINKING=1` for E2E reasoning; `TAB_THINKING=0` for query parsing and `TAB-Base` tool calls"); `manuscript-table: draft_main_conference.md:L82` ("`TAB_IMG_MAX_SIDE=1024`, `TAB_THINKING=1`"); `code-script: tab_cloud/run_full250.sh:L6-L8` ("`export TAB_THINKING=0` / `export TAB_IMG_MAX_SIDE=640` / `export TAB_API_MAX_TOKENS=1024`"); `log-report: tab_cloud/ops/RUN_REPORT_v63.md:L74` ("`in=1923839` / `out=2925265` tokens").
- **Challenge:** The manuscript never discloses `TAB_IMG_MAX_SIDE=640` in the paper text (zero hits for `640`) while granting `E2E-Frozen` `1024 px` (**2.56× pixel area**), chain-of-thought reasoning (`TAB_THINKING=1` vs. `0`), and `4×` output token cap (`4096` vs. `1024` per `TOP_VENUE_VALIDATION_PLAN.md:L12`). Consequently, `E2E-Frozen` emits **2.22× more output/thinking tokens** (`2.93M` vs. `1.32M` implied by `104.34M - 103.02M`). Comparing input tokens alone (`53.6× fewer input tokens`) hides that the two systems do not share inference resolution, reasoning mode, or output budget.
- **Why It Threatens Core Claim:** Every "matched-backbone" superiority claim (`+1.20pp` `@0.5`, `+5.70pp` `multiple@0.5`) and headline efficiency ratio (`53.6×`) conflates architectural decoupling with higher visual resolution and enabled chain-of-thought thinking.
- **Minimum Resolution Test:** Re-run `E2E-Frozen` with `TAB_THINKING=0` and `TAB_IMG_MAX_SIDE=640` (or re-run `TAB-Base` with `TAB_THINKING=1` and `TAB_IMG_MAX_SIDE=1024`) on the full Dev-250 split and report paired `@0.5`, `@0.25`, `mIoU`, total input+output tokens, and dollar-equivalent API cost.
- **Confidence:** `5/5` — verified directly across `draft_main_conference.md`, `run_full250.sh`, and `RUN_REPORT_v63.md`.

#### DA-C2 — Null Headline `@0.5` Delta Paired with Statistically Significant `@0.25` and `mIoU` Regressions
- **Dimension:** Statistical Inference / Claim-Evidence Alignment
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L143` ("`E2E-Frozen` achieves +1.20pp overall `@0.5` (`+34/-31`, McNemar p = 0.8043, scene-clustered 95% CI `[-5.91, +8.16]pp`)"); `audit-log: tab_cloud/e2e_results/audit_full250_cpu_replay.txt:L25-L26` ("`E2E-v6.3 vs TAB-Base: ... mIoU diff=-0.0430 CI=[-0.0825, -0.0054]`"); `direct-compute: results_full250/results.jsonl vs results_e2e_full250_v63.jsonl` (`@0.25`: `+22/-40`, `-7.20pp`, exact McNemar `p = 0.0300`; `multiple@0.5`: `+27/-18`, exact McNemar `p = 0.2327`).
- **Challenge:** Neither the Abstract nor §5.2 reports that the headline `+5.70pp` `multiple@0.5` gain is statistically non-significant (`p = 0.2327`, CI `[-3.27, +14.10]pp`), that `Acc@0.25` drops **significantly** by `-7.20pp` vs. `TAB-Base` (`p = 0.0300`) and `-13.20pp` vs. `TAB-Official`, or that `mIoU` drops **significantly** by `-0.0430` vs. `TAB-Base` (CI `[-0.0825, -0.0054]`, excludes zero) and `-0.0666` vs. `TAB-Official` (CI `[-0.1028, -0.0316]`). The `unique@0.5` split also drops `-6.52pp` (`47/92` vs. `53/92`).
- **Why It Threatens Core Claim:** Saying `E2E-Frozen` "outperforms" `TAB-Base` and "dominates multi-instance relational reasoning" contradicts standard inferential thresholds: on the only metrics whose CIs exclude zero against `TAB-Base`, `E2E-Frozen` is **worse** (`@0.25` and `mIoU`).
- **Minimum Resolution Test:** Reframe all primary claims as non-inferiority/speed-accuracy trade-offs (with explicit pre-specified non-inferiority margin), publish exact McNemar p-values and scene-clustered CIs for `@0.25`, `mIoU`, `unique@0.5`, and `multiple@0.5` in Table 3 and Abstract, or achieve statistically significant positive `@0.5`/`multiple@0.5` on a fresh test split without regressing `mIoU`.
- **Confidence:** `5/5` — verified directly from `audit_full250_cpu_replay.txt` and raw JSONL recomputation.

#### DA-C3 — Underpowered & Unpaired Suite B Holdout-250 With Severe Drop on Truly Unseen Scenes
- **Dimension:** Out-of-Sample Generalization / Statistical Power
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L7` ("strictly scene-disjoint ScanRefer holdout (`n = 250`, 26 unseen scenes, 0 overlap with Dev-115) confirms zero overfitting: `E2E-Frozen` reaches 38.40% Acc@0.5 (`p = 0.3621` vs. Dev-250)"); `manuscript-text: draft_main_conference.md:L197` ("scene-clustered 95% CI `[-14.77, +7.79]pp`"); `manuscript-text: draft_main_conference.md:L199` ("18 scenes overlapping Nr3D (182 queries) score 42.86% ... whereas the 8 scenes absent from both Dev-115 and Nr3D (68 queries) score 26.47%").
- **Challenge:** Failing to reject `H0` (`p = 0.3621`) when the scene-clustered 95% CI spans **22.56pp** (`-14.77pp` to `+7.79pp`) is a textbook absence-of-evidence fallacy, not proof of "zero overfitting." Worse, the 8 completely unseen non-Nr3D scenes crash by **`-16.39pp`** (`26.47%`, `18/68`; `mIoU = 0.2574`, `@0.25 = 44.12%`) relative to the 18 Nr3D-overlap scenes (`42.86%`, `78/182`). Because no paired `TAB-Base` was run on Holdout-250, comparing Holdout `E2E-Frozen` (`38.40%`, `unique = 45.45%`) against Dev `TAB-Base` (`41.20%`, `unique = 57.61%`) mixes split difficulty with method effect. Additionally, Holdout `DualView` (`+3/-1`, `p = 0.6250`) and `CoreRefine` (`+1/-0`, `p = 1.0000`) are non-significant.
- **Why It Threatens Core Claim:** The holdout neither rules out a substantial `-14.77pp` generalization drop nor demonstrates competitiveness with active exploration on unseen scenes (where `E2E-Frozen` already sits `-2.80pp` below Dev `TAB-Base` and `-6.80pp`/`-8.00pp` below Dev `TAB-Official`).
- **Minimum Resolution Test:** Run paired `TAB-Base` on Holdout-250 (or expand Holdout to `>= 60` truly unseen non-Nr3D scenes, `n >= 500`), report paired scene-clustered CIs for `E2E-Frozen - TAB-Base`, and replace "confirms zero overfitting" with an honest power/equivalence statement.
- **Confidence:** `5/5` — exact figures quoted directly from manuscript and `summary_suite_b_holdout.txt`.

#### DA-C4 — Missing Matched `Qwen3-VL-32B-Instruct` Run Invalidates Backbone-Gap Attribution
- **Dimension:** Baseline Fairness / Confound Control
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L144` ("reflecting both the `-4.00pp` VLM backbone offset observed on `TAB-Base` and the coarse spatial tightness of 24-frame uniform sampling"); `manuscript-text: draft_main_conference.md:L231` ("Evaluating `E2E-Frozen` directly on local `Qwen3-VL-32B-Instruct` via vLLM is low-cost (~900 calls) and will cleanly remove the remaining backbone offset").
- **Challenge:** The authors explicitly admit running `E2E-Frozen` on `Qwen3-VL-32B-Instruct` is cheap (~900 calls), yet leave it undone. Meanwhile, `TAB-Base` vs. `TAB-Official` (`-4.00pp`, `p = 0.1539`, CI `[-8.89, +1.23]pp` per `audit_full250_cpu_replay.txt:L40`) is itself non-significant and confounded by `TAB_THINKING=0` and `640 px` (DA-C1). On Nr3D-250, `E2E-Frozen` loses **statistically significantly** to `TAB-Official` on OfficialMatch (`-9.60pp`, `p = 0.0088`, CI `[-17.00, -2.31]pp`), 3D IoU@0.5 (`-8.40pp`, `p = 0.0125`), and `hard` queries (`-21.1pp`).
- **Why It Threatens Core Claim:** Without a `Qwen3-VL-32B-Instruct` run of `E2E-Frozen`, the paper cannot separate backbone capacity from architectural ceiling; a hostile AC will conclude the method simply underperforms TAB-Agent in absolute quality across both benchmarks (`-2.80pp`/`-4.00pp` ScanRefer `@0.5`, `-13.20pp` `@0.25`, `-9.60pp` Nr3D).
- **Minimum Resolution Test:** Run frozen `E2E-Frozen` on local `Qwen3-VL-32B-Instruct` (vLLM) on ScanRefer Dev-250, Holdout-250, and Nr3D-250 and report direct paired tests against `TAB-Official`'s released predictions.
- **Confidence:** `5/5` — authors concede the missing experiment is ~900 calls and leave all Official gaps confounded.

#### DA-C5 — Unreported Iteration Sweep & Winner's-Curse Risk (`v2.1 → v6.3` Plus Omitted Versions)
- **Dimension:** Multiple Comparisons / Cherry-Picking / Overfitting to Dev-250
- **Typed Evidence Anchor:** `manuscript-table: draft_main_conference.md:L134-L137` (reports only monotonic subset `v2.1: 33.20%`, `v4.3: 38.80%`, `v5.2: 39.20%`, `v6.3: 42.40%`); `audit-log: tab_cloud/e2e_results/audit_full250_cpu_replay.txt:L14-L21` ("`E2E-v6.0: 38.00%`", "`E2E-v6.1: 40.00%`", "`E2E-v6.2: 37.20%`", "`E2E-v6.3: 42.40%`"); `audit-log: audit_full250_cpu_replay.txt:L30` ("`E2E-v6.2 vs TAB-Official: diff=-8.00pp ... McNemar exact p=0.0225`"); `file-evidence: tab_cloud/e2e_results/results_e2e_full250_v31.jsonl` & `tab_cloud/ops/RUN_REPORT_v64.md:L62` (16-query smoke `7/16 = 43.75%` despite `100%` oracle).
- **Challenge:** Table 3 presents a curated monotonic progression (`33.20% → 38.80% → 39.20% → 42.40%`) while omitting `v3.1` (partial 151-row file at `23.84%`), `v6.0` (`38.00%`), `v6.1` (`40.00%`), `v6.2` (`37.20%`, significantly *worse* than `TAB-Official` at `p = 0.0225`), and the `v6.4` smoke run. Tuning >15 coupled thresholds (`tau_vc`, `z_tol`, `max_center_gap`, `base_keep`, `max_clusters`, `m2_*`, `landmark_weight`, `shortlist_*`, `dual_view_min_clusters`, `core_*`) across ≥7 full-250 evaluations on the same Dev-250 split induces classic **winner's-curse selection bias**. Tellingly, when frozen at `v6.3`, Holdout-250 immediately falls `-4.00pp` (`38.40%`), right into the middle of the pre-peak Dev band (`v4.3–v6.0`: `38.00%–38.80%`).
- **Why It Threatens Core Claim:** The reported `v6.3` advantage over `TAB-Base` (`+1.20pp`, i.e., **just 3 queries out of 250**) easily falls inside the selection variance of picking the best of 7 full-250 versions (`v6.2 → v6.3` alone jumped `+5.20pp`, 13 queries, `p = 0.0044`).
- **Minimum Resolution Test:** Disclose the complete chronological version log (`v2.1` through `v6.4`, including failed variants and exact diff table) in the main paper/appendix, explain the selection rule without peeking at Dev-250 test outcomes, and apply multiplicity adjustment or evaluate on a fresh untouched split with pre-registered hyperparameters.
- **Confidence:** `5/5` — verified directly from archived `e2e_results/` JSONL/manifest files and `audit_full250_cpu_replay.txt`.

---

### MAJOR

#### DA-M1 — Post-Hoc Dual-Paradigm Geometric Refinement (`0.30/0.50`): Unvalidated Out-of-Sample, Negligible `mIoU` Gain, and Contradicts Paradigm Story
- **Dimension:** Methodological Rigor / Internal Consistency
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L109-L111` ("`B_e2e` if `IoU >= 0.50`, `(B_tab+B_e2e)/2` if `0.30 <= IoU < 0.50`, `B_tab` otherwise"); `manuscript-table: draft_main_conference.md:L138-L139` ("`TAB-Base + VC Geo-Refine (v6.3)`: `46.80%`, `mIoU 0.3994`, `unique 64.13%`, `multiple 36.71%`"); `direct-compute: Dev-250 Geo-Refine breakdown` (`unique`: `53 → 59`, `+7/-1`, `e2e_branch=59`; `multiple`: `50 → 58`, `+10/-2`, `e2e_branch=64`; `mIoU diff = +0.0017` vs. `TAB-Base`).
- **Challenge:** First, the `0.30/0.50` thresholds are evaluated only on Dev-250 (never on Holdout-250 or Nr3D, lacking paired `TAB-Base`) and are effectively an unverified post-hoc ensemble costing `~651 s/q` and `104.94M` input tokens (`7.4×` slower than `E2E-Frozen`). Second, `mIoU` moves by a trivial **`+0.0017`** (`0.3977 → 0.3994`, *lower* than `v2.1` Geo-Refine's `0.4000`), showing the rule mainly nudges borderline boxes across the binary `0.50` threshold. Third, its **largest relative gain is on `unique` (`57.61% → 64.13%`, `+6.52pp`)** — even when composed with weak `v2.1` (`unique = 47.83%`) — because replacing `B_tab` with `B_e2e` when both agree (`IoU >= 0.50`) yields tighter `unique` boxes, directly undercutting the manuscript's claim that active zoom-in wins tightness while 24-frame VC is coarse. Meanwhile, `multiple@0.5` (`36.71%`) is actually *worse* than standalone `E2E-Frozen` (`37.34%`).
- **Why It Threatens Core Claim:** The headline `45.60%–46.80%` Pareto anchor in the Abstract cannot be treated as a validated, generalizable method result, and its internal behavior contradicts the neat paradigm division.
- **Minimum Resolution Test:** Evaluate the frozen `0.30/0.50` rule on Holdout-250 (with paired `TAB-Base`) alongside sensitivity sweeps across `(0.20, 0.40)..(0.40, 0.60)`, report `mIoU` and `Acc@0.5` paired CIs, and explain why `B_e2e` improves `unique` tightness over `B_tab` on agreeing boxes.
- **Confidence:** `4/5` — verified on Dev-250 raw JSONL; Holdout behavior remains untested.

#### DA-M2 — Suite A Causal Ablation Weaknesses: Uncontrolled Cluster Budget (`A2`), Non-Significant `Heading-Up BEV` Main Effects (`A1`), and Overclaimed Orthogonality
- **Dimension:** Experimental Design / Causal Inference
- **Typed Evidence Anchor:** `audit-log: tab_cloud/e2e_results/summary_suite_a_full250.txt:L16,L18,L21` ("`hbev_notbl vs world_notbl: ... p=0.1892`", "`hbev_tbl vs world_tbl: ... p=0.2100`", "`2x2 Interaction ... = +0.00pp | scene-boot 95% CI=[-5.11, +5.04]pp`"); `audit-log: summary_suite_a_full250.txt:L24-L25` ("`AABB-Union: Oracle@0.5=39.20% | mean_clusters=5.96`" vs. "`View-Consensus: Oracle@0.5=50.40% | mean_clusters=6.60`"); `manuscript-text: draft_main_conference.md:L166` ("proving clean orthogonal complementarity").
- **Challenge:** (a) In `A2`, `View-Consensus` outputs **`+10.7%` more candidate clusters** (`6.60` vs. `5.96`) than `AABB-Union`, inflating `Oracle@0.5` recall mechanically without controlling cluster budget, and compares against a strawman `AABB IoU >= 0.25` rule rather than a real clustering baseline (e.g., MaskClustering or tuned distance/IoU thresholds). Moreover, `A2` reports Oracle recall, not end-to-end grounded accuracy (more clusters also worsen backend disambiguation clutter!). (b) In `A1`, `Heading-Up BEV` alone is **non-significant both without (`p = 0.1892`) and with (`p = 0.2100`) the table**, and `+3D Table` given `hbev` is borderline (`p = 0.0501`). (c) Calling an interaction point estimate of `+0.00pp` with a **10.15pp-wide CI `[-5.11, +5.04]pp`** "proving clean orthogonal complementarity" mistakes statistical noise for exact zero interaction.
- **Why It Threatens Core Claim:** The core mechanistic claims (View-Consensus causal gain, Heading-Up BEV visual gain, and exact orthogonality) are overstated relative to Suite A's controls and statistical precision.
- **Minimum Resolution Test:** Re-run `A2` at matched cluster budgets (top-k equalized) and with at least one stronger clustering baseline, measuring end-to-end `Acc@0.5` in addition to Oracle; temper "proving orthogonal" to "no statistically detectable interaction within `[-5.11, +5.04]pp`."
- **Confidence:** `5/5` — exact figures verified in `summary_suite_a_full250.txt`.

#### DA-M3 — Confirmation / Collider Bias in the `n = 52` Failure-Conditioned Diagnostic
- **Dimension:** Diagnostic Validity / Selection Bias
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L68` ("for the 54 failure queries (`n = 52` valid after 2 unrendered outliers) ... single-view first-person disambiguation achieves 32.7% (`17/52`) ... does not imply universal chance-level VLM behavior").
- **Challenge:** Conditioning a diagnostic exclusively on queries where `TAB-Base` scored `IoU = 0` selects the extreme tail of ambiguity, occlusion, annotation noise, and extreme clutter (collider/selection bias). Worse, the authors **never run their proposed fix** (Heading-Up BEV + spatial table) on the **exact same `n = 52` GT-projected instances** to prove it lifts `32.7%` substantially above chance. Without that paired counterfactual, the `32.7%` chance-level result cannot distinguish "single-view 2D geometry is fundamentally broken" from "these 52 ScanRefer failure queries are inherently ambiguous or mislabeled."
- **Why It Threatens Core Claim:** The entire Dual-Bottleneck motivating story (§3.3) lacks its closing counterfactual test.
- **Minimum Resolution Test:** Evaluate both single-view and Heading-Up BEV + spatial table on (i) the `n = 52` failure set AND (ii) the `n = 49` successful `multiple` controls (or a stratified random `multiple` sample) using GT 3D instances, reporting paired McNemar delta.
- **Confidence:** `4/5` — authors partially caveat the subset in L68, yet still treat it as establishing the backend bottleneck in Abstract/Intro.

#### DA-M4 — Sparse 7-Paper Bibliography Omits Core Tools and Direct Literature
- **Dimension:** Literature Coverage / Scholarship
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L243-L251` (exact count: **7 references total**: Achlioptas 2020, Chen 2020, Li 2025, Wang 2026, Xu 2024, Yan 2024, Yuan 2024).
- **Challenge:** A main-conference ACL/EMNLP/CoRL submission with only 7 references omits the primary models the pipeline itself runs on (`SAM 3` / `SAM`, `Qwen3-VL` / `Qwen3.5`, `Open3D`), foundational zero-shot/open-vocabulary 3D scene-graph & clustering methods (`OpenScene`, `OpenMask3D`, `ConceptGraphs`, `BB3D`/`Mask3D`), recent LLM/VLM 3D-VG competitors (`Chat-Scene`, `Grounded 3D-LLM`, `LLM-Grounder`, `3D-VisTA`, `ViewRefer`/`Multi3DRefer`), and prior work on egocentric/BEV spatial grounding for VLMs. No table compares numeric ScanRefer/Nr3D accuracy against published zero-shot baselines (`VLM-Grounder`, `SeeGround`, `ZSVG3D`) even with a footnote on mesh assumptions.
- **Why It Threatens Core Claim:** Reviewers cannot verify novelty (how much differs from `MaskClustering` + `ConceptGraphs` + standard egocentric BEV prompting) or situate the Pareto trade-off against the broader 3D-VG literature.
- **Minimum Resolution Test:** Expand the bibliography to cover core 2D/3D foundation tools, open-vocab 3D clustering, LLM/VLM 3D-VG agents, and BEV/spatial-table prompting, and add a clearly separated context table reporting published zero-shot benchmarks (marking GT-mesh assumptions explicitly).
- **Confidence:** `5/5` — verified by reading the entire References section.

#### DA-M5 — Unstated Cost & Safety Premise: Asymmetric Token Billing, API-Relay Latency, and Deployment Harm (#1098)
- **Dimension:** Stakeholder Impact / Cost-Benefit Framing (#1098)
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L7` ("cutting mean latency by 6.40× (`88.0` vs. `563.1 s/q`), VLM calls by 81.7× (`834` vs. `68,143`), and input tokens by 53.6× (`1.92M` vs. `103.02M`)"); `manuscript-text: draft_main_conference.md:L13` ("underpins embodied instruction following and robotic manipulation"); `manuscript-text: draft_main_conference.md:L200` ("`mean = 59.0 s/q` ... `4` transient API read timeouts"); `code-script: tab_cloud/run_full250.sh:L3` ("`tokendance.space/gateway/v1`"); `log-report: tab_cloud/ops/RUN_REPORT_v64.md:L38-L39` ("`idx=143` ...停滞约 12 分钟").
- **Challenge:** Two unstated premises distort *who benefits* and *who bears the cost*:
  1. **Billing/latency asymmetry:** Headline savings emphasize `53.6×` *input* tokens, benefiting operators billed primarily on uncached prompt tokens, while **omitting** that `E2E-Frozen` generates **`2.22×` more *output/thinking* tokens** (`2.93M` vs. `1.32M`)—which are typically **3×–10× more expensive per token** than input tokens (and even more skewed when multi-turn agent loops leverage prompt caching!). Likewise, wall-clock latency measured over a third-party gateway (`tokendance.space`) shows a `33%` swing between Dev-250 (`88.0 s/q`) and Holdout-250 (`59.0 s/q`), `p95 = 223.8 s/q`, `max = 616.6 s/q`, and 12-minute timeout stalls — not hardware-normalized GPU/FLOP latency.
  2. **Safety/utility cost to embodied users:** Downstream robotic manipulation and assistive navigation users bear the real cost of a **`-7.20pp` (`-13.20pp` vs. Official) `@0.25` drop** and **`-0.0430` (`-0.0666` vs. Official) `mIoU` drop**, translating into more wrong-object grasps, collisions, and mis-localized hazards—especially for users in cluttered or tabletop-heavy homes (Holdout `scene0015_00: 0/6`, `scene0684_00: 2/11`, Nr3D `hard: 42.1%`).
- **Why It Threatens Core Claim:** "Pareto-optimal" efficiency and "embodied relevance" depend on ignoring output-token pricing, prompt caching, latency tails, and real-world localization failure costs.
- **Minimum Resolution Test:** Report standardized dollar cost under both cached-input and standard output-weighted pricing (e.g., 1:3 to 1:8 input:output ratios), separate local GPU/SAM3 time from API wait time, report full tail latency/timeout rates, and explicitly state deployment failure risks where `@0.25`/`mIoU` regress (e.g., unsuited for safety-critical manipulation without local geometric verification).
- **Confidence:** `5/5` — verified from `run_full250.sh`, `RUN_REPORT_v63.md`, `RUN_REPORT_v64.md`, and `draft_main_conference.md`.

#### DA-M6 — Unstated Input-Assumption & Exclusion Boundary: Poses, `axisAlignment`, Static Rooms, and Absent Objects (#1098)
- **Dimension:** External Validity / Stakeholder & Scenario Exclusion (#1098)
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L74` ("using only posed RGB-D frames, camera intrinsics/extrinsics, and scene `axisAlignment`"); `manuscript-text: draft_main_conference.md:L199` ("flat-tabletop rooms where uniform views capture only tabletop planes (`scene0015_00`: `0/6`) and wall-mounted flat windows (`scene0684_00`: `2/11`)"); `log-report: tab_cloud/ops/RUN_REPORT_v63.md:L69` ("`no_clusters` 1 条（`idx=57`，`cls=hairdryer`）").
- **Challenge:** The claim of eliminating 3D reconstruction dependencies leaves out **who is excluded** by the remaining assumptions: offline ScanNet SLAM camera poses, exact `color-to-depth` calibration, Manhattan-world `axisAlignment` (without which `Heading-Up BEV` and floor-relative `z_min/z_max` break!), static non-dynamic scenes, English-only utterances, and SAM3-detectable solid objects. Real robots facing odometry drift, tilted/non-Manhattan spaces, moving people, transparent/reflective/thin objects (windows, small tabletop items, `hairdryer`), or **absent-target queries** (forced to return a box from the pool!) are excluded without a graceful abstention mechanism.
- **Why It Threatens Core Claim:** The paper generalizes from curated static ScanNet validation rooms to "embodied instruction following and robotic manipulation" without testing sensitivity to pose noise, missing `axisAlignment`, non-target queries, or dynamic clutter.
- **Minimum Resolution Test:** Add a brief pose-noise / `axisAlignment`-perturbation sensitivity check (or explicitly bound all claims to offline-posed, gravity-aligned static indoor RGB-D scans), document the exclusion scope (small/flat/transparent objects, absent targets, non-English queries), and discuss abstention requirements for real deployment.
- **Confidence:** `4/5` — assumptions stated in L74 but excluded scenarios and sensitivity are unaddressed.

#### DA-M7 — The "So What?" Test: Modest Evaluation Scale (`n = 250`) and Incremental Architectural Combination
- **Dimension:** Significance / Novelty / Benchmark Scale
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L51` ("We adapt view-consensus aggregation into a lightweight NumPy/Open3D graph algorithm"); `manuscript-text: draft_main_conference.md:L123-L125` ("`n = 250` refined validation queries" across Dev, Holdout, and Nr3D).
- **Challenge:** Viewed adversarially, the pipeline combines three established ideas: MaskClustering's view-consensus graph (with a same-frame mutex constraint), rotating a top-down BEV to camera heading, and formatting candidate 3D stats into a text table. While clean engineering, is it a main-conference breakthrough when (a) each split evaluates only `250` queries (~2.6% of full ScanRefer val's ~9,508 queries) — leaving wide CIs (`±7pp` to `±11pp`) that cannot resolve `+1.20pp` or `+2.80pp` effects, (b) it still trails `TAB-Official` on both ScanRefer (`-2.80pp`/`-4.00pp`, `-13.20pp` `@0.25`) and Nr3D (`-9.60pp`, `-21.1pp` `hard`), and (c) there is zero evaluation on a second *distinct* 3D dataset family (e.g., ARKitScenes, Multi3DRefer, ScanNet++, or real robot RGB-D)? Both ScanRefer and Nr3D share ScanNet scenes and sensor stacks.
- **Why It Threatens Core Claim:** Reviewers may view this as a useful workshop/findings engineering optimization of TAB-Agent rather than a general "paradigm law" for embodied multimodal agents.
- **Minimum Resolution Test:** Scale `E2E-Frozen` (which is cheap at `88 s/q` or faster locally) to a larger ScanRefer val sample (`n >= 1,000`) or a non-ScanNet indoor RGB-D benchmark, plus verify the method generalizes to at least one alternative VLM backbone family (e.g., Gemini, GPT, or Qwen3-VL-32B).
- **Confidence:** `4/5` — structural limitation of a 250-query ScanNet-only design.

#### DA-M8 — Single-Run Determinism & Gateway Nondeterminism Unverified Across Seeds / Local Serving
- **Dimension:** Reproducibility / Measurement Variance
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L126` ("use `api:qwen3.5-35b-a3b` at `temperature = 0`"); `manuscript-text: draft_main_conference.md:L200` ("`4` transient API read timeouts recovered automatically by retry").
- **Challenge:** API-served models routed through a third-party gateway (`tokendance.space`) at `temperature = 0` are not guaranteed bitwise deterministic (floating-point batching, MoE routing jitter, silent backend quantization/updates). When the difference between `E2E-Frozen` and `TAB-Base` is just **3 queries** (`106` vs. `103` out of `250`) and `v6.2 → v6.3` swung by 13 queries, zero repeat-run variance measurement leaves run-to-run noise unquantified.
- **Why It Threatens Core Claim:** Without run-to-run variance estimates (or local open-weight serving with pinned SHA/weights), small deltas (`+1.20pp`, `+0.80pp` CoreRefine) are indistinguishable from API inference jitter.
- **Minimum Resolution Test:** Run a small repeated-inference stability check (e.g., 2×–3× on a 50-query stratified subset or full Suite A `hbev_tbl`) reporting flip rate and `±1σ` variance, and document API provider/model snapshot dates.
- **Confidence:** `3/5` — plausible MoE/gateway nondeterminism, though exact flip rate is unmeasured.

---

### MINOR

#### DA-m1 — Mixed Clustered/Unclustered Inference on Holdout-250
- **Dimension:** Statistical Reporting Consistency
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L197` ("unpaired two-proportion z = -0.911, p = 0.3621, scene-clustered 95% CI `[-14.77, +7.79]pp`").
- **Challenge:** §5.1 states scene-clustered inference is used "so intra-scene query correlation is never ignored," yet L197 reports an *unclustered* two-proportion `z`-test right beside a scene-clustered CI (`26` scenes, ~9.6 queries/scene!). Under intra-scene correlation, the unclustered `z`-test is anticonservative and inconsistent with the CI.
- **Why It Threatens Core Claim:** Minor here (it would only make `p` *larger* / less extreme), but undermines methodological precision.
- **Minimum Resolution Test:** Replace the unclustered z-test with a scene-clustered Wald/permutation p-value matching the bootstrap CI.
- **Confidence:** `5/5`.

#### DA-m2 — Minor Code/Config Hygiene & Documentation Discrepancies
- **Dimension:** Reproducibility / Internal Consistency
- **Typed Evidence Anchor:** `json-manifest: tab_cloud/e2e_results/results_e2e_full250_v63.jsonl.manifest.json:L282` ("`"no_active_rescue": false`"); `doc-plan: tab_cloud/ops/TOP_VENUE_VALIDATION_PLAN.md:L12` ("`TAB-Base` ... `TAB_IMG_MAX_SIDE=800`, `TAB_API_MAX_TOKENS=2048`") vs. `code-script: tab_cloud/run_full250.sh:L7-L8` ("`640`", "`1024`"); `log-report: tab_cloud/ops/RUN_REPORT_v63.md:L65` ("wall clock 6 小时 39 分 14 秒") vs. `manuscript-text: draft_main_conference.md:L143` ("total runtime `6.11 h`").
- **Challenge:** (a) `v6.3` manifest sets `"no_active_rescue": false`, yet the paper never clarifies whether active rescue triggered during `E2E-Frozen` or whether it counts as "0 active turns" (L212). (b) Internal project planning docs disagree with actual `run_full250.sh` on `TAB-Base` image resolution (`800` vs. `640`) and token cap (`2048` vs. `1024`). (c) `Dev-250` reports compute sum `6.11 h` rather than wall clock `6.65 h` (whereas Holdout reports both).
- **Why It Threatens Core Claim:** Erodes trust in audit consistency and raises questions about whether "0 active turns" holds strictly.
- **Minimum Resolution Test:** Audit and document `no_active_rescue` trigger count in `v6.3` / Holdout / Nr3D, align all docs to `run_full250.sh` (`640px`, `1024` tokens), and report both compute-sum and wall-clock hours consistently.
- **Confidence:** `5/5`.

#### DA-m3 — Overstated Causal & Rhetoric Phrasing
- **Dimension:** Scientific Tone / Calibration
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L23` ("establishes a clean paradigm law"); `manuscript-text: draft_main_conference.md:L166` ("proving clean orthogonal complementarity"); `manuscript-text: draft_main_conference.md:L179` ("proves our core thesis"); `manuscript-text: draft_main_conference.md:L7` ("confirms zero overfitting").
- **Challenge:** Multiple claims use definitive verbs ("proves", "confirms zero overfitting", "paradigm law", "dominates") for observational breakdowns, wide CIs, or non-significant deltas.
- **Why It Threatens Core Claim:** Triggers immediate reviewer pushback disproportionate to the actual strength of the evidence.
- **Minimum Resolution Test:** Replace absolute claims with calibrated scientific phrasing ("suggests", "consistent with", "no statistically detectable difference within CI", "empirical trade-off on ScanRefer-250").
- **Confidence:** `5/5`.

#### DA-m4 — Missing Paired `TAB-Base` Exact Breakdowns & Artifact Release Specification
- **Dimension:** Completeness / Reproducibility
- **Typed Evidence Anchor:** `manuscript-text: draft_main_conference.md:L26` ("We release an exact, scene-clustered audit") — no repository URL, checksum, license, or list of exact Holdout-250 / Dev-250 query indices is included; Table 3 omits `@0.25` and `mIoU` paired p-values/CIs.
- **Challenge:** Readers cannot verify exact splits or reproduce the `seed = 2026` Holdout-250 sampling (`99 unique / 151 multiple`) without release artifacts and checksums.
- **Why It Threatens Core Claim:** Limits independent verification of the central audit contribution.
- **Minimum Resolution Test:** Add a Reproducibility Statement with anonymized artifact link/plan, split manifest SHA-256 hashes, hardware specs, and full Table 3 paired delta/CI columns.
- **Confidence:** `5/5`.

---

## Ignored Alternative Explanations / Paths

1. **Resolution & Chain-of-Thought Gain Alone (`1024px` + `TAB_THINKING=1`):** A substantial share of `E2E-Frozen`'s `+5.70pp` `multiple@0.5` advantage over `TAB-Base` (`640px`, `TAB_THINKING=0`) could disappear—or even invert—if `TAB-Base` were simply given `1024px` images and `TAB_THINKING=1` (as the project's own `复现成果说明.md:L160` hypothesizes!).
2. **Backend-Only Upgrade on Existing Active Proposals:** Instead of replacing TAB-Agent's active loop with a coarse 24-frame SAM3 pass (losing `-13.20pp` `@0.25`), the authors never tested injecting their **Heading-Up BEV + Bidirectional 3D Table** backend directly into `TAB-Base`'s existing reconstructed point clouds / candidate boxes. That simpler hybrid might preserve `TAB-Base`'s `65.20%–71.20%` `@0.25` *and* close the `multiple` gap without Geo-Refine's brittle thresholds.
3. **Dense Frame / Adaptive Keyframe Sampling Instead of Fixed `k = 24`:** The authors attribute the entire `@0.25` and `unique` deficit to fixed 24-frame uniform sampling, yet never report a simple Pareto curve for `k_frames in {16, 24, 48, 64}` on Dev-250 (they ran a `val50_oracle_v42_k48` check, never plotted it!) to show whether `k = 48` closes `@0.25` at still-low compute (`~120–150 s/q`).
4. **Winner's-Curse Variance:** The `+1.20pp` edge of `v6.3` over `TAB-Base` and the `-4.00pp` drop from Dev (`42.40%`) to Holdout (`38.40%`) are jointly explained by selecting the peak of a high-variance 7-version tuning trajectory (`37.20%` to `42.40%`) on `n = 250`.
5. **Tighter Box Geometry vs. Reasoning Gain:** Because `TAB-Base + v2.1 Geo-Refine` boosted `unique` by `+6.52pp` even though `v2.1` was a weak reasoner (`47.83%` `unique`), part of the VC frontend's benefit may simply be ScanNet depth-buffered bounding-box calibration (fewer stray floor/wall outlier points than TAB-Agent's raw backprojection), rather than "global spatial consensus."

---

## Missing Stakeholder Perspectives

- **Robotic Manipulation / Embodied Safety Operators:** Directly invoked in §1, yet their primary requirement is *not* binary `@0.5` throughput on cached ScanNet scenes—it is low miss rate (`@0.25`), reliable 3D extents (`mIoU`), predictable tail latency (not `224–617 s` spikes or gateway timeouts), and abstention when a target is occluded or absent.
- **API-Cost-Conscious Developers & Privacy-Regulated Deployments:** Output/thinking-token-heavy designs (`2.93M` output tokens vs. `1.32M`) invert token-savings claims under realistic LLM pricing (output billed 3×–10× input) and prompt caching, while cloud API reliance excludes offline/on-robot/privacy-sensitive settings.
- **Users in Non-Ideal Homes & Non-English Communities:** Residents of cluttered/small-object homes (flat tabletops, wall-mounted fixtures), dynamic spaces, non-Manhattan layouts lacking `axisAlignment`, and non-English speakers experience disproportionate failure rates (`0/6`, `2/11`, `26.47%` unseen, `42.1%` Nr3D `hard`) that are minimized by headline averages.
- **Open-Source Reproducers:** Rely on pinned weights, exact scripts, and normalized compute benchmarks rather than an unpinned third-party API relay (`tokendance.space`).

---

## Observations (Non-Defects)

To keep scrutiny fair and calibrated (#574 B1), several genuine strengths deserve acknowledgment:
1. **Unusually thorough numerical auditing:** Exact IEEE `float64` replay (`audit_full250_cpu_replay.txt`), manifest tracking, zero-duplicate checks, and scene-clustered bootstrap CIs (`B = 10,000`) are much stronger than typical 3D-VG papers and made independent verification straightforward.
2. **Candid disclosure of unfavorable raw numbers:** Unlike papers that bury weak baselines, the draft reports `TAB-Official` (`45.20%`/`46.4%`, `71.20%` `@0.25`), Nr3D `hard` (`-21.1pp`), and the `8`-scene unseen Holdout dip (`26.47%`) inside the main text (even where Abstract/Conclusion framing overreaches).
3. **Genuine engineering promise in speed/call reduction:** Cutting VLM tool calls by ~82× (from `68k` to `834`) while maintaining comparable `@0.5` accuracy is a practically valuable direction—*provided* the `thinking`/resolution confound, `mIoU`/`@0.25` deficit, and `Qwen3-VL-32B-Instruct` gap are cleanly controlled.
4. **High-signal negative result on VLM box arbitration (§5.7):** Reporting that post-hoc VLM judges hurt `Geo-Refine` (`45.60% → 43.60%/44.00%`) is a genuinely useful empirical lesson for agentic grounding research.

---

## Criteria Check

- **Binding Status:** `criteria_binding_unavailable` (no resolved `ReviewCriteriaBindingManifest` was passed to Seat 5).
- **Venue Alignment:** No venue-fit or acceptance-probability claim is made here; all findings above evaluate scientific validity, statistical rigor, causal identification, experimental fairness, scholarship, and stakeholder impact independently.
- **Summary Counts:** `5 CRITICAL` (`DA-C1`–`DA-C5`), `8 MAJOR` (`DA-M1`–`DA-M8`), `4 MINOR` (`DA-m1`–`DA-m4`). All five `CRITICAL` items are acceptance-blocking if left validated and unresolved.
