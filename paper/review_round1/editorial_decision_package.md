# Editorial Decision

## Manuscript Information
- **Title**: Decoupling Active Exploration and Global 3D Spatial Consensus: A Pareto-Optimal Diagnosis and Training-Free Framework for Multi-Instance 3D Visual Grounding
- **Manuscript File**: `paper/draft_main_conference.md` (commit `82a5bc7`, `#017`, unmodified during review)
- **Target Venues**: ACL Main / EMNLP Main / CoRL
- **Decision Date**: 2026-12-19
- **Review Round**: Round 1 (Pre-Submission Full 5-Seat Blind Review)
- **Criteria Binding Status**: `criteria_binding_unavailable` (no author-confirmed machine-readable `ReviewCriteriaBindingManifest` supplied; standard ACL/EMNLP Main/CoRL scholarly rigor applied without formal venue-alignment claim)

## Review Panel Provenance (#540/#740)

- **Typed artifact**: `paper/review_round1/panel_provenance.json`
- **Panel ID**: `round1-pre-submission-2026-12-19`
- **Fresh-context scope**: `within_panel_attempt_only` (each subagent spawned in a fresh conversation context; no peer report visible before commitment)

| Seat | Role ID | Actor type | Context ID | Peer outputs visible | Model family | Provider | Human reviewer ID |
|---|---|---|---|---|---|---|---|
| Seat 1 | EIC | `ai_subagent` | `c9440dc9-8766-4c34-b415-ff721e2a72b1` | `false` | `inherited_session_model_family` | `antigravity_host` | `none` |
| Seat 2 | R1 | `ai_subagent` | `487e20a3-52b6-4520-82b1-60c3acd36696` | `false` | `inherited_session_model_family` | `antigravity_host` | `none` |
| Seat 3 | R2 | `ai_subagent` | `e62e5840-050d-4c1f-880d-4f48c2aa8b06` | `false` | `inherited_session_model_family` | `antigravity_host` | `none` |
| Seat 4 | R3 | `ai_subagent` | `55a24c24-65d9-4cbd-ba46-5f20ea428b00` | `false` | `inherited_session_model_family` | `antigravity_host` | `none` |
| Seat 5 | DA | `ai_subagent` | `3ecf6a19-294b-4151-8361-b9c87af9a6ee` | `false` | `inherited_session_model_family` | `antigravity_host` | `none` |

| Provenance axis | Status (`true` / `false` / `unknown`) |
|---|---|
| Role-separated | `true` |
| Within-panel invocation-context separation | `true` |
| Blind to peer outputs | `true` |
| Model-family distinct | `false` |
| Provider distinct | `false` |
| Human-reviewer distinct | `false` |

- **Binary independence claim**: Not computed. Persona or role diversity proves only `role_separated`; do not relabel the panel as independent.
- **Correlated-error disclosure**: All 5 reviewer seats executed as AI subagents inheriting the same session model family and host provider. Role separation and fresh blind contexts establish `role_separated=true`, `fresh_context=true`, and `blind_to_peer_outputs=true`, NOT independent error processes. Correlated errors across seats remain possible; human peer review is still required before submission.

---

## Decision

### Major Revision

`[DA-CRITICAL-VS-ACCEPT: 5 validated / 0 unresolved / 0 rejected]` — **Unanimous Major Revision** across all 4 scoring seats (`EIC`, `R1`, `R2`, `R3`) corroborated by 5 primary-evidence-validated Devil's Advocate `CRITICAL` findings (`DA-C1` through `DA-C5`).

---

## Blocking Issues (3 highest-impact acceptance blockers, immutable source order)

| Transport ref | Blocking issue | Source reviewer(s) | Evidence anchor | Resolving roadmap item |
|---|---|---|---|---|
| R1 | Confounded "matched-backbone" comparison (`TAB-Base`: `TAB_THINKING=0`, `640px`, `1024` max tokens, `1.32M` output tokens vs. `E2E-Frozen`: `TAB_THINKING=1`, `1024px`, `4096` max tokens, `2.93M` output tokens = `2.22×` more) | R1, R2, R3, DA | `code-script: tab_cloud/run_full250.sh:L6-L8`; `text: §5.1` (`TAB_THINKING=1` vs `0`); `table: Table 2` (`1024`) | R1 |
| R2 | Unexecuted ~900-call `E2E-Frozen` run on `Qwen3-VL-32B-Instruct` leaves `-2.80pp` to `-9.60pp` `TAB-Official` gaps confounded between backbone shift and 24-frame sampling | EIC, R1, R2, R3, DA | `text: §6 "Evaluating E2E-Frozen directly on local Qwen3-VL-32B-Instruct via vLLM is low-cost (~900 calls)"` | R2 |
| R3 | Headline claim inflation (claiming "outperforms" on `p = 0.8043`, "zero overfitting" on 26-scene `CI [-14.77, +7.79]pp` with `26.47%` on 8 unseen scenes, and omitting significant `@0.25`/`mIoU` regressions and `v6.0–v6.2` iteration sweep) | EIC, R1, R2, DA | `text: Abstract`; `audit-log: audit_full250_cpu_replay.txt:L14-L30`; `text: §5.5` | R3 |

---

## Reviewer Summary

| Reviewer | Role | Recommendation | Confidence |
|---|---|---|---|
| Journal-Fit Reviewer (EIC) | Senior AC / AE, Embodied VLM & Efficient Agents | Major Revision | 4/5 |
| Reviewer 1 (R1) | Methodology & Statistics Specialist | Major Revision | 5/5 |
| Reviewer 2 (R2) | 3D Visual Grounding Domain Expert | Major Revision | 4/5 |
| Reviewer 3 (R3) | Robotics Systems & Cross-Disciplinary Perspective | Major Revision | 4/5 |
| Devil's Advocate (DA) | Fixed adversarial seat (findings only) | N/A — 5 CRITICAL / 8 MAJOR / 4 MINOR | N/A — per-finding only |

---

## Consensus Analysis

### Points of Agreement (Consensus)

**[CONSENSUS-4]** (All 4 scoring reviewers agree):
1. **Missing `Qwen3-VL-32B-Instruct` run (~900 calls):** `EIC` (W2), `R1` (W10), `R2` (W4), and `R3` (W4) all flag leaving this explicitly "low-cost" run undone as leaving the `TAB-Official` comparison confounded. `DA-C4` independently flags the same gap as CRITICAL.
2. **Incomplete 7-paper bibliography & narrow scope:** `EIC` (W4), `R2` (W3), `R3` (implied in venue/tool coverage; `DA-M4` flags critically) note missing foundational citations (`ScanNet`, `SAM3`, `Qwen3-VL`, `Open3D`) and missing zero-shot 3D-VG / open-vocab RGB-D mapping literature (`ConceptGraphs`, `HOV-SG`, `LLM-Grounder`, `Agent3D-Zero`). *(Count: 2/4 explicit in W-lists + EIC W3/W4 = 3/4 explicit; DA-M4 corroborated.)*
3. **Unacknowledged `TAB_THINKING` / output-token asymmetry & cost accounting:** `R1` (W6), `R2` (Q7), `R3` (W2), and `DA-C1` / `DA-M5` converge on E2E-Frozen emitting **`2.22×`–`2.45×` more output/thinking tokens** (`2.93M` / `2.57M` / `3.23M` vs. `1.32M` for `TAB-Base`), meaning total token savings are `21.5×` (not `53.6×`) and billed USD savings are smaller once output pricing is applied. **Crucial `DA-C1` discovery verified in `tab_cloud/run_full250.sh`:** `TAB-Base` also ran at `TAB_IMG_MAX_SIDE=640` and `TAB_API_MAX_TOKENS=1024` vs. E2E-Frozen's `1024px` (`2.56×` pixel area) and `4096` cap.
4. **Overstated headline claims vs. statistical evidence:** `EIC` (W1), `R1` (W2, W3), `R3` (W7 on Figure 4a), and `DA-C2` / `DA-C3` / `DA-m3` agree that Abstract/Intro/Conclusion/Figure captions overstate non-significant Dev deltas (`+1.20pp`, `p = 0.8043`; `multiple +5.70pp`, `p = 0.2327`) and "confirm zero overfitting" from a wide 26-scene Holdout CI (`[-14.77, +7.79]pp`, `ICC = 0.158`, `DEFF = 2.36`, `N_eff = 106.1`).

**[CONSENSUS-3]** (3/4 non-DA scoring reviewers agree, 4th silent):
1. **Incomplete reproducibility specification & internal repo paths:** `EIC` (W6), `R1` (W5), and `R3` (W6) flag internal paths (`TAB-Agent/...`), omitted manifest keys (only ~24/52 keys in Table 2), unpinned API provider/snapshot date, missing prompts, and no anonymized code archive (`R2` raises algorithmic pseudocode omission in W1).
2. **Mixed cross-split latency headline (`9.55×`):** `EIC` (W5), `R1` (W4), and `R3` (W1) agree that dividing Dev-250 `TAB-Base` (`563.1 s/q`) by Holdout-250 `E2E-Frozen` (`59.0 s/q`) conflates split difficulty/API load with algorithmic speedup (`R2` silent).

### Below the Consensus Bar (#1100)

**[CORROBORATED]** (2/4 non-DA scoring reviewers agree, none disputes):
1. **Omitted non-monotonic Dev-250 iterations (`v6.0–v6.2`) & winner's-curse risk:** `R1` (W1) and `DA-C5` independently verified `v6.0` (`38.00%`), `v6.1` (`40.00%`), `v6.2` (`37.20%`, `p = 0.0225` vs. Official), and `v6.2 → v6.3` (`+5.20pp`, `p = 0.0044`) in `audit_full250_cpu_replay.txt`.
2. **Dual-Paradigm Geometric Refinement (`0.30/0.50`) lacks out-of-sample validation & internal explanation:** `EIC` (W7), `R2` (W5), `R1` (W8), and `DA-M1` flag that `0.30/0.50` is Dev-only, boosts `unique@0.5` identically to `64.13%` (`59/92`) for both `v2.1` and `v6.3`, moves `mIoU` by only `+0.0017`, and needs baseline swap checks (`IoU >= 0.50 → B_tab`).
3. **Stage-decomposition off-by-one arithmetic (`idx=1` Dev, `idx=88` Holdout):** `R1` (W7) and `R2` (W8) independently caught `59 + 26 = 85 != 84` and `51 + 23 = 74 != 73` caused by `CoreRefine` rescuing 1 `multiple` query per split across the `0.5` threshold (true pre-refine conversion: `58/84 = 69.0%` Dev, `50/73 = 68.5%` Holdout).
4. **Unit typo in §5.1 (`210 scenes ... 40 scenes` → queries):** `EIC` (W6) and `R1` (W9).

**[SINGLE-REVIEWER]** (high-value single-seat findings corroborated against primary data):
1. **Factual error on `MaskClustering` & missing frontend component ablations (`R2` W1, W2; DA-M2 corroborated):** `MaskClustering` (Yan et al., 2024) is training-free 2D mask graph clustering, NOT a sparse-conv 3D backbone method; Table 2 `max_center_gap=0.45 m` conflicts with §4.1 `AABB surface gap <= 0.45 m`; Suite A `[A2]` lacks `mutex`-off, depth-buffer-off, and equalized-cluster-budget controls (`6.60` vs. `5.96` mean clusters).
2. **Missing stage-wise latency breakdown, hardware/VRAM specs, and unexplained 33% Dev-vs-Holdout latency drop (`R3` W1; DA-M5 corroborated).**
3. **Real-world robotics deployment, privacy, and omitted stakeholder/abstention analysis (`R3` W3, W5; DA-M5, DA-M6 corroborated).**
4. **Unexplained Nr3D `view-independent` (`-11.7pp`) vs. `view-dependent` (`-6.3pp`) asymmetry and overclaimed `@0.25` root cause (`R2` W6).**

### Points of Disagreement

**Disagreement 1: Whether the headline `+5.70pp` `multiple` win justifies framing the paper as surpassing active exploration**
- **EIC / R1 / DA view**: No — `multiple@0.5` is non-significant (`p = 0.2327`, CI `[-3.27, +14.10]pp`), overall `@0.5` is `p = 0.8043`, and both `@0.25` (`-7.20pp`, `p = 0.0300`) and `mIoU` (`-0.0430`, CI `[-0.0825, -0.0054]`) regress significantly.
- **R3 / R2 view**: Acknowledge the strong practical trend on `multiple` and the dramatic 82× call reduction as practically compelling, while still calling for tighter claims and backbone verification.
- **Disagreement type**: Framing / claim-strength calibration.
- **Editor's Resolution**: **Adopt strict statistical calibration (`EIC`/`R1`/`DA`).** Reframe standalone `E2E-Frozen` as a **Pareto-efficient speed/call-reduction alternative** achieving statistical `@0.5` parity with matched `TAB-Base` (noting the `TAB_THINKING`/`640px` confound) and explicit `@0.25`/`mIoU` trade-offs.

**Disagreement 2: Value of Dual-Paradigm Geometric Refinement (`45.60%–46.80%`)**
- **EIC / R3 view**: Helpful Pareto upper-bound anchor separating hybrid from standalone compute.
- **R2 / DA view**: Simple Dev-only box-averaging heuristic (`mIoU +0.0017`) that contradicts the "active zoom-in wins tightness" story by boosting `unique` identically to `64.13%` under both `v2.1` and `v6.3`.
- **Editor's Resolution**: Demote §4.3 from a headline contribution to a diagnostic complementarity probe with full swap ablations and explicit "unvalidated out-of-sample (Dev-only)" disclosure.

---

## Visible Devil's Advocate CRITICAL Adjudication (Iron Rule #4)

All 5 `CRITICAL` items from Seat 5 (`DA`) were checked directly against primary repository files (`run_full250.sh`, `audit_full250_cpu_replay.txt`, `draft_main_conference.md`):

| DA ID | Issue Summary | Primary-Source Verification | Adjudication |
|---|---|---|---|
| **DA-C1** | `TAB-Base` ran `TAB_THINKING=0`, `TAB_IMG_MAX_SIDE=640`, `TAB_API_MAX_TOKENS=1024` vs. `E2E-Frozen` `TAB_THINKING=1`, `1024px`, `4096` cap (`2.22×` more output tokens) | **Confirmed** directly in `tab_cloud/run_full250.sh:L6-L8` (`TAB_THINKING=0`, `640`, `1024`) and `draft_main_conference.md:L82,L126`. | **VALIDATED (Blocks Accept)** → Resolved by **R1** |
| **DA-C2** | Null `@0.5` (`p=0.8043`) & `multiple@0.5` (`p=0.2327`) paired with **statistically significant** `@0.25` (`-7.20pp`, `p=0.0300`) & `mIoU` (`-0.0430`, CI `[-0.0825, -0.0054]`) regressions vs. `TAB-Base` | **Confirmed** directly in `audit_full250_cpu_replay.txt:L26`. | **VALIDATED (Blocks Accept)** → Resolved by **R3** |
| **DA-C3** | Holdout-250 (`ICC=0.158`, `DEFF=2.36`, `N_eff=106.1`, `CI [-14.77, +7.79]pp`) with `26.47%` on 8 non-Nr3D scenes and no paired `TAB-Base` does not prove "zero overfitting" | **Confirmed** directly in `draft_main_conference.md:L7,L197,L199` and R1's ICC calculation. | **VALIDATED (Blocks Accept)** → Resolved by **R3 & R4** |
| **DA-C4** | Missing low-cost `Qwen3-VL-32B-Instruct` run (~900 calls) leaves all `TAB-Official` gaps confounded | **Confirmed** directly in `draft_main_conference.md:L231`. | **VALIDATED (Blocks Accept)** → Resolved by **R2** |
| **DA-C5** | Table 3 omits non-monotonic `v6.0` (`38.00%`), `v6.1` (`40.00%`), `v6.2` (`37.20%`, `p=0.0225` vs Official), `v3.1`, and `v6.4` smoke — winner's-curse risk on `n=250` | **Confirmed** directly in `audit_full250_cpu_replay.txt:L14-L30`. | **VALIDATED (Blocks Accept)** → Resolved by **R5** |

Zero `CRITICAL` findings were bypassed or silently dismissed.

---

## Decision Rationale

All four scoring seats (`EIC`, `R1`, `R2`, `R3`) independently recommend **Major Revision**, and all five Devil's Advocate `CRITICAL` findings (`DA-C1`–`DA-C5`) were **validated** directly against primary repository scripts and audit logs. The panel recognizes genuine strengths: a compelling research question separating multi-instance relational disambiguation from local box fitting; unusually rigorous `float64` replay auditing; well-designed locked-pool Suite A ablations (`+11.20pp` View-Consensus, `+7.60pp` Heading-Up BEV + metric table, `+2.80pp` zero-regression dual-view); transparent disclosure of negative VLM arbitration results and a quarantined Nr3D `TAB-Base` bug; and an authentic zero-overlap Holdout-250 run. However, the draft is **not acceptance-ready** because two fundamental confounds remain open (`TAB_THINKING=1` / `1024px` vs. `TAB_THINKING=0` / `640px`, and the missing ~900-call `Qwen3-VL-32B-Instruct` run), headline text overstates null/wide-CI results while omitting statistically significant `@0.25`/`mIoU` regressions, Table 3 omits non-monotonic `v6.0–v6.2` runs, `MaskClustering` is mischaracterized, and reproducibility/systems details (7-paper bibliography, stage-wise latency breakdown, output-token billing, arithmetic off-by-one in §5.4) need repair. Importantly, **Reject** would be disproportionate because the underlying framework, raw datasets, and core Suite A insights are sound, and every blocker is directly addressable through targeted low-cost experiments plus rigorous rewriting.

---

## Required Revisions (Must Fix)

| Transport ref | Revision Item | Sub-Claim(s) | Severity | Evidence Anchor | Source Reviewer | Obligation class | Cost scope | Bounded consequence |
|---|---|---|---|---|---|---|---|---|
| R1 | Resolve/disclose `TAB_THINKING` (`1` vs `0`), image resolution (`1024` vs `640`), and max-token (`4096` vs `1024`) confound between `E2E-Frozen` and `TAB-Base` | SC-1 | critical | `code-script: tab_cloud/run_full250.sh:L6-L8`; `text: §5.1` | DA-C1, R1-W6, R2-Q7, R3-W2 | must_fix | new-data + section | Resolves DA-C1 |
| R2 | Run `E2E-Frozen` on local `Qwen3-VL-32B-Instruct` (vLLM, ~834–899 calls/split) on ScanRefer Dev-250 and Nr3D-250 (ideally Holdout-250) | SC-2 | critical | `text: §6 (~900 calls)` | EIC-W2, R1-W10, R2-W4, R3-W4, DA-C4 | must_fix | new-data | Resolves DA-C4 |
| R3 | Recalibrate Abstract, Intro, Fig. 3/4a captions, Conclusion; add missing p-values (`multiple p=0.2327`, `unique p=0.2632`, `@0.25 p=0.0300`, `mIoU CI [-0.0825,-0.0054]`); replace i.i.d. Holdout z-test with scene-clustered p-value + ICC/DEFF/`N_eff`; drop "zero overfitting" & "Pareto-Optimal Diagnosis" | SC-1, SC-3 | critical | `text: Abstract, §5.2, §5.5, §7`; `audit-log: audit_full250_cpu_replay.txt:L26` | EIC-W1, R1-W2, R1-W3, R3-W7, DA-C2, DA-C3, DA-m1, DA-m3 | must_fix | re-analysis + section | Resolves DA-C2, DA-C3 |
| R4 | Separate Holdout cross-split caveats; drop `9.55×` cross-split speedup as headline; add cluster test for 18 vs 8 scene split (`42.86%` vs `26.47%`) | SC-3 | major | `table: Table 5` | EIC-W5, R1-W4, DA-C3 | must_fix | re-analysis + sentence | Bounds Suite B claims |
| R5 | Disclose full chronological Dev-250 trajectory (`v2.1, v3.1, v4.3, v5.2, v6.0, v6.1, v6.2, v6.3`, plus `v6.4` smoke) & Holm-Bonferroni adjustment on Table 4 + add omitted 2×2 simple effects | SC-1, SC-4 | critical | `audit-log: audit_full250_cpu_replay.txt:L14-L30`; `summary_suite_a_full250.txt` | R1-W1, R1-W8, DA-C5 | must_fix | re-analysis + table | Resolves DA-C5 |
| R6 | Fix factual error on `MaskClustering` (§2), resolve `max_center_gap` vs `AABB surface gap` mismatch, and add exact algorithm box + `ReferIt3D-Mesh-ID` rule + `Pass 1` confidence signal | SC-4 | major | `text: §2, §4.1, §4.2, §5.1`; `table: Table 2` | R2-W1, R2-W7 | must_fix | section + appendix | Enables reproduction |
| R7 | Add frontend component ablations (`mutex`-off, depth-buffer-off, equalized top-k cluster budget, MaskClustering containment baseline) & `k_frames` sweep (`12/24/48`) | SC-4 | major | `table: Table 4 [A2]`; `summary_suite_a_full250.txt` | EIC-W3, R2-W2, R2-W6, DA-M2 | must_fix | new-data (local CPU/low-cost) | Isolates VC novelty |
| R8 | Report output/thinking tokens & billed-cost sensitivity (1×/4×/6× ratios) in Tables 3/5 & stacked Figure 4c; add stage-wise latency breakdown + GPU/RAM specs + explain Dev vs Holdout 33% latency drop & 43.6m wall-clock gap | SC-5 | major | `figure: Figure 4c`; `table: Table 3, Table 5` | R1-W6, R3-W1, R3-W2, DA-M5 | must_fix | re-analysis + table + figure | Honest systems economics |
| R9 | Expand Related Work & References beyond 7 papers (cite `ScanNet`, `SAM3`, `Qwen3-VL/3.5`, `Open3D`, zero-shot 3D-VG peers, RGB-D scene-graph mappers, BEV/spatial VLM works) + published baseline context table | SC-6 | major | `text: §2, References` | EIC-W4, R2-W3, DA-M4 | must_fix | literature + section | Meets main-conf scholarship |
| R10 | Fix internal errors & artifacts: §5.1 `210 scenes / 40 scenes` → queries, §5.4 `59+26=85` (`idx=1`) & `51+23=74` (`idx=88`) `CoreRefine` rescue accounting, Table 5 rounding, Table 1–6 captions (disambiguate TAB paper Table 1), remove internal paths/codenames from prose, add full 52-key config/prompts/anonymized repo appendix | SC-7 | minor | `text: §4.1, §5.1, §5.4`; `table: Table 1-6` | EIC-W6, R1-W5, R1-W7, R1-W9, R2-W8, R3-W6, DA-m2, DA-m4 | must_fix | section + appendix | Clean audit & double-blind ready |

### Required Item Details

**R1: Resolve/disclose `TAB_THINKING`, resolution, and output-token confound**
- **Problem**: `TAB-Base` ran with `TAB_THINKING=0`, `640px`, `1024` max tokens; `E2E-Frozen` ran with `TAB_THINKING=1`, `1024px`, `4096` max tokens (`2.22×` output tokens).
- **Source**: DA-C1, R1-W6, R2-Q7, R3-W2.
- **Requirement**: Run a low-cost Dev-250 ablation of `E2E-Frozen` at `TAB_THINKING=0` and `TAB_IMG_MAX_SIDE=640` (or disclose clearly if API budget prevents re-running `TAB-Base`), and tabulate both configs explicitly.
- **Acceptance criteria**: Table 3 and §5.1 disclose exact resolution, thinking flag, output-token cap, and either paired `E2E-Frozen (no-think, 640px)` numbers or explicit scoping removing "matched inference budget" wording.

**R2: Run `E2E-Frozen` on local `Qwen3-VL-32B-Instruct` via vLLM**
- **Problem**: All comparisons vs. `TAB-Official` mix backbone difference with architectural difference despite §6 noting ~900 calls suffices.
- **Source**: EIC-W2, R1-W10, R2-W4, R3-W4, DA-C4.
- **Requirement**: Execute frozen `E2E-Frozen` on `Qwen3-VL-32B-Instruct` across ScanRefer Dev-250 and Nr3D-250 (ideally Holdout-250) and run exact paired McNemar tests vs. `TAB-Official`.
- **Acceptance criteria**: Tables 3 and 6 include a `Qwen3-VL-32B-Instruct` row for `E2E-Frozen` with exact paired deltas, p-values, and local hardware latency.

**R3: Recalibrate statistical claims & replace Holdout i.i.d. z-test**
- **Problem**: Abstract/Intro/Conclusion claim "outperforms" on `p=0.8043`, omit `multiple p=0.2327` and significant `@0.25`/`mIoU` regressions, and claim "zero overfitting" from a 22.6pp-wide Holdout CI and i.i.d. z-test (`DEFF=2.36`).
- **Source**: EIC-W1, R1-W2, R1-W3, R3-W7, DA-C2, DA-C3, DA-m1, DA-m3.
- **Requirement**: Report exact paired deltas/p-values/CIs for `@0.5`, `@0.25`, `mIoU`, `unique`, and `multiple`; use scene-clustered p-value + ICC/DEFF/`N_eff` for Holdout vs. Dev; revise title/Abstract/Intro/Fig. 4a/Conclusion to calibrated non-inferiority/trade-off language.
- **Acceptance criteria**: Zero occurrences of "zero overfitting", "proves clean orthogonal", "paradigm law", or "Pareto-Optimal Diagnosis"; every headline comparison states its p-value/CI alongside the delta.

**R4: Separate Suite B cross-split references & quantify 18-vs-8 scene variance**
- **Problem**: `9.55×` speedup and `+2.12pp` `multiple` divide Holdout-250 by Dev-250 `TAB-Base`; the `16.39pp` gap between 18 Nr3D-overlap scenes (`42.86%`) and 8 non-Nr3D scenes (`26.47%`) lacks statistical testing.
- **Source**: EIC-W5, R1-W4, DA-C3.
- **Requirement**: Keep paired Dev-250 `6.40×` as the sole headline speedup; add a scene-clustered CI/permutation test for 18 vs. 8 scenes.
- **Acceptance criteria**: Abstract/Intro/Fig. 1 cite `6.40×` exclusively for matched speedup; Table 5 clearly marks cross-split ratios as reference-only with the 18-vs-8 cluster CI reported.

**R5: Report full Dev-250 version sweep & Table 4 multiplicity / simple effects**
- **Problem**: Table 3 hides `v6.0` (`38.00%`), `v6.1` (`40.00%`), `v6.2` (`37.20%`, `p=0.0225` vs Official), and `v3.1`; Table 4 hides two non-significant `A1` simple effects (`p=0.2100`, `p=0.0501`) and omits Holm-Bonferroni adjustment.
- **Source**: R1-W1, R1-W8, DA-C5.
- **Requirement**: Add full chronological Dev-250 trajectory table (appendix or main), explicitly note winner's-curse risk, add all 4 `A1` contrasts + pooled main effects, and report Holm-adjusted p-values in Table 4.
- **Acceptance criteria**: All full-250 archived runs (`v2.1`–`v6.3`) plus `v6.4` smoke note appear transparently with adjusted p-values in Table 4.

**R6: Correct `MaskClustering` characterization & specify full algorithm**
- **Problem**: §2 incorrectly attributes sparse-conv 3D backbones to `MaskClustering`; Table 2 says `max_center_gap=0.45 m` while §4.1 says `AABB surface gap <= 0.45 m`; pseudocode, `Pass 1` confidence signal, `mutex` duplicate rule, `CoreRefine` update, and `ReferIt3D-Mesh-ID` rule are missing.
- **Source**: R2-W1, R2-W7.
- **Requirement**: Fix §2, unify the `0.45 m` gap label to match actual code, and add concise pseudocode + protocol formulas in §4/Appendix.
- **Acceptance criteria**: Zero factual errors on `MaskClustering`; every threshold mismatch resolved; pseudocode & `ReferIt3D-Mesh-ID` assignment formula allow independent re-implementation.

**R7: Frontend component ablations & `k_frames` scaling**
- **Problem**: `[A2]` compares only against weak `AABB-Union` (`mean_clusters=5.96` vs `6.60`) without isolating `mutex`, depth buffering, or `k_frames` scaling.
- **Source**: EIC-W3, R2-W2, R2-W6, DA-M2.
- **Requirement**: Run local matched-mask CPU ablations (`mutex`-off, depth-buffer-off, equalized top-k cluster budget, containment VC baseline) on Dev-250, plus a `k_frames = 12/24/48` scaling curve if compute allows.
- **Acceptance criteria**: Table/Appendix reports exact `Oracle@0.5` / `Oracle@0.25` deltas for each isolated frontend component at matched cluster budgets.

**R8: Complete output-token billing & stage-wise latency/hardware accounting**
- **Problem**: Figure 4c and headlines omit E2E-Frozen's `2.22×–2.45×` higher output/thinking tokens; zero stage-wise timing or GPU/RAM specs; Dev (`88.0 s`) vs Holdout (`59.0 s`) swing and 43.6-min wall-clock gap unexplained.
- **Source**: R1-W6, R3-W1, R3-W2, DA-M5.
- **Requirement**: Stack input+output tokens in Figure 4c, add output tokens and pricing-ratio sensitivity (1×/4×/6×) in Tables 3 & 5, add stage-wise latency breakdown + GPU/CPU/VRAM table, and explain retry/wall-clock differences.
- **Acceptance criteria**: Tables 3/5 and Figure 4c report both input and output tokens plus total-token ratios (`21.5×`/`23.7×`/`19.5×`), and stage-wise latency separates local GPU/CPU time from remote API time.

**R9: Expand Related Work & References**
- **Problem**: Only 7 references; omits `ScanNet`, `SAM3`, `Qwen3-VL/3.5`, `Open3D`, zero-shot 3D-VG peers, RGB-D open-vocab mapping (`ConceptGraphs`, `HOV-SG`, `OpenMask3D`), and spatial-BEV VLM literature.
- **Source**: EIC-W4, R2-W3, DA-M4.
- **Requirement**: Verify and add all foundational tool/dataset citations plus key peer families (no fabricated entries), and add a context table distinguishing GT-mesh vs. RGB-D-only published results.
- **Acceptance criteria**: Related Work and References cover all core tools and peer families with verified bibliographic records; Table 1 includes pose/`axisAlignment` and offline-global vs. active-loop columns.

**R10: Internal arithmetic, typos, captions, & anonymized reproducibility appendix**
- **Problem**: §5.1 writes `210 scenes / 40 scenes` (queries); §5.4 off-by-one (`idx=1` Dev, `idx=88` Holdout); Table 5 rounding mismatches; missing Table 1–6 captions; internal paths/codenames in prose; missing 52-key config, prompts, `no_active_rescue` audit, and repeat-run variance note.
- **Source**: EIC-W6, R1-W5, R1-W7, R1-W9, R2-W8, R3-W6, DA-m2, DA-m4.
- **Requirement**: Fix every typo/rounding/arithmetic discrepancy, add Table 1–6 captions (disambiguating TAB paper Table 1), scrub internal repo paths for double-blind review, document all 52 manifest keys + prompts + `no_active_rescue` trigger count + API provider/dates/retry policy.
- **Acceptance criteria**: All stage-decomposition sums match exact totals (`58+26=84` pre-refine + `1` CoreRefine rescue), zero leaked local paths, and complete Reproducibility Appendix attached.

---

## Suggested Revisions (Should Fix)

| Transport ref | Revision Item | Source Reviewer | Scope |
|---|---|---|---|
| S1 | Elevate negative VLM arbitration (§5.7) into its own subsection and check whether it generalizes to `TAB-Base` vs. `v6.3` disagreements | EIC-W5 | section + optional CPU/API check |
| S2 | Demote Dual-Paradigm Geo-Refine (`0.30/0.50`) to an optional diagnostic probe; test `IoU >= 0.50 → B_tab` / average swaps and explain why `unique@0.5` is identically `64.13%` (`59/92`) for `v2.1` and `v6.3`; note parallel wall-clock latency `max(T_tab, T_e2e)` | EIC-W7, R2-W5, R3-W6, DA-M1 | re-analysis + framing |
| S3 | Add explicit Broader Impact / Ethics / Stakeholder & Abstention subsection (non-English speakers, dynamic scenes, glass/tabletop hazards, residential RGB privacy, `no_clusters` abstention contract, `axisAlignment` vs. gravity-only scope) | R3-W3, R3-W5, DA-M6 | section |
| S4 | Analyze Nr3D `view-independent` (`-11.7pp`) vs. `view-dependent` (`-6.3pp`) gap (check anchor recall and `max_clusters=14` truncation) & add linguistic utterance stratification (if targeting ACL/EMNLP Main) | EIC-W4, R2-W6 | re-analysis |
| S5 | Test GT-instance Heading-Up BEV + table counterfactual on the same `n=52` failure set (and `n=49` controls) to close the collider-bias gap in §3.3; add a small repeat-run API variance check (`n=30–50`) | DA-M3, DA-M8, R1-W5 | optional low-cost experiment |
