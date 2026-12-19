# Peer Review Report — Peer Reviewer 1: Methodology & Statistics (R1)

## Manuscript Information
- Title: Decoupling Active Exploration and Global 3D Spatial Consensus: A Pareto-Optimal Diagnosis and Training-Free Framework for Multi-Instance 3D Visual Grounding
- File: `d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\paper\draft_main_conference.md`
- Target Venues: ACL Main / EMNLP Main / CoRL
- Artifacts Cross-Checked (read-only): `tab_cloud/e2e_results/summary_suite_a_full250.txt`, `tab_cloud/e2e_results/audit_full250_v63_local.txt`, `tab_cloud/e2e_results/suite_b_holdout/summary_suite_b_holdout.txt`, `tab_cloud/e2e_results/suite_c_nr3d/summary_suite_c_nr3d.txt`, `tab_cloud/ops/RUN_REPORT_SUITE_B.md`, raw JSONLs and manifests for Dev-250 (`v6.3`), Holdout-250 (`suite_b_holdout`), and Nr3D-250 (`suite_c_nr3d`), plus run logs (`run_v63.log`, `run_suite_b_e2e.log`, `run_suite_c_e2e.log`).

## Reviewer Information
- Role: Seat 2, Peer Reviewer 1 — Methodology & Statistics
- Identity: R1 (blind, role-separated panel)
- Review Focus: Paired and unpaired statistical inference, clustering/ICC and power analysis, causal ablation integrity (Suite A), cross-split generalization and overfitting risk (Suites B and C), post-hoc selection bias across iterative versions, reproducibility completeness, and internal numeric consistency.

## Overall Assessment
- Recommendation: Major Revision
- Confidence Score: 5 (High — directly audited raw JSONLs, run manifests, exact tests, bootstrap intervals, and manuscript arithmetic)

### Summary Assessment
This manuscript exhibits unusually strong empirical hygiene in several respects: full IEEE `float64` replay audits, exact McNemar tests, scene-clustered bootstrap confidence intervals, a locked-pool 2x2 factorial ablation (Suite A), honest disclosure of non-significant headline differences (`+1.20pp`, `p = 0.8043`), quarantine of an invalid Nr3D `TAB-Base` run, and scene-stratified reporting on a strictly disjoint ScanRefer holdout. Core Suite A causal findings are statistically well supported and verified directly against archived summaries.

However, five methodological and statistical weaknesses prevent acceptance in the current form. First, Dev-250 experienced iterative development across at least seven full-250 runs (`v2.1` through `v6.3`), yet Table 3 omits the non-monotonic `v6.0`–`v6.2` runs (`37.20%`–`40.00%`), creating selection-optimism and multiplicity risks without correction. Second, Dev-250 (`n = 250`) is severely underpowered (~`9.0pp` MDE overall, ~`11.9pp` on `multiple`), while headline claims lean on omitted subgroup McNemar p-values (`multiple`: `p = 0.2327`) and an imprecise null 2x2 interaction (`CI [-5.11, +5.04]pp`). Third, Suite B compares Holdout-250 (26 scenes, `ICC = 0.158`, `DEFF = 2.36`, `N_eff = 106`) to Dev-250 (115 scenes, `DEFF = 1.00`) via an i.i.d. z-test (`p = 0.3621`) and claims "zero overfitting" despite a `22.6pp`-wide cluster CI and no paired Holdout `TAB-Base`. Fourth, `E2E-Frozen` enables `TAB_THINKING=1` (`2.22x` more output tokens than `TAB-Base`), introducing an unacknowledged reasoning-budget confound. Fifth, reproducibility artifacts (pinned API snapshot, complete Table 2 hyperparameters, prompts, blind code archive) are incomplete. All issues are fixable through tighter claims, complete reporting, and one low-cost local backbone check.

## Strengths
- S1: Rigorous replay-based auditing with exact binary paired tests and scene-clustered bootstrap resampling. The paper recomputes all metrics from archived JSONLs in `float64`, verifies zero duplicate/missing rows, and pairs exact McNemar tests with `B = 10,000` scene-clustered bootstrap CIs (`seed = 42`). Every reported McNemar p-value we checked in Suite A, Dev-250, and Dual-Paradigm Geo-Refine reproduces exactly to four decimal places.
  - Evidence Anchor: `text: §5.1 "All metrics are re-computed from archived JSONL outputs in exact IEEE float64 precision"`
- S2: Clean matched-mask and matched-pool causal ablation design (Suite A) across all 250 queries. Rather than ablating on cherry-picked subsets, Suite A locks identical 24-frame SAM3 masks (`A2`: `+11.20pp`, `p = 0.0001`), a frozen candidate pool (`A1`: 2x2 Heading-Up BEV by 3D Spatial Table, combined `+7.60pp`, `p = 0.0019`), and identical pre-refine pools (`A0`: adaptive dual-view `+2.80pp`, `+7/-0`, `p = 0.0156`). All manifest config keys (51 shared keys) are verified identical across Dev `v6.3`, Holdout-250, and Nr3D-250.
  - Evidence Anchor: `table: Table 4` (`Suite A Arm (n = 250 Paired)`)
- S3: Transparent Pareto framing and negative-result reporting. Standalone `E2E-Frozen` (`88.0 s/q`) is cleanly separated from the high-compute Dual-Paradigm Geo-Refine operating point (`~651.1 s/q`), non-significant overall gains over `TAB-Base` (`p = 0.8043`) and deficits versus `TAB-Official` (`-2.80pp` to `-4.00pp` `@0.5`, `-13.20pp` `@0.25`) are stated upfront, and negative VLM arbitration attempts (`45.60% -> 43.60% / 44.00%`) are documented instead of hidden.
  - Evidence Anchor: `text: §5.2 "E2E-Frozen achieves +1.20pp overall @0.5 (+34/-31, McNemar p = 0.8043"`
- S4: Strict zero-overlap scene holdout (Suite B) and zero-tuning cross-dataset transfer (Suite C) with honest error accounting. Holdout-250 uses 26 disjoint scenes (`overlap = 0` with Dev-115), explicitly flags Dev-250 `TAB-Base` and `TAB-Official` as cross-split references, and transparently reports the `42.86%` (18 Nr3D-overlap scenes) versus `26.47%` (8 non-Nr3D scenes) stratification.
  - Evidence Anchor: `text: §5.5 "Table 5 explicitly marks Dev-250 TAB-Base and TAB-Official rows as cross-split reference lines"`
- S5: Principled quarantine of a corrupted baseline run. The authors quarantined an early Nr3D `TAB-Base` run affected by a `SKILL.md` launch-directory bug instead of publishing an artificially weak baseline.
  - Evidence Anchor: `text: §6 "launch-directory bug preventing SKILL.md loading and was strictly quarantined"`

## Weaknesses
- W1: Iterative post-hoc version selection on Dev-250 without showing non-monotonic intermediate runs or correcting for multiple comparisons.
  - Problem: Archived `audit_full250_v63_local.txt` documents seven full-250 Dev runs (`v2.1`: `33.20%`, `v4.3`: `38.80%`, `v5.2`: `39.20%`, `v6.0`: `38.00%`, `v6.1`: `40.00%`, `v6.2`: `37.20%`, `v6.3`: `42.40%`), plus `v3.1` in `tab_cloud/e2e_results/`. Table 3 displays only a monotonic subset (`v2.1`, `v4.3`, `v5.2`, `v6.3`), omitting `v6.0`–`v6.2`. In particular, `v6.2 -> v6.3` jumps `+5.20pp` (`+16/-3`, `p = 0.0044`) immediately after a `-2.80pp` dip (`v6.1 -> v6.2`). Neither the iterative Dev-250 comparisons nor the seven Table 4 tests apply multiplicity correction (e.g., Holm-Bonferroni or Benjamini-Hochberg).
  - Evidence Anchor: `table: Table 3` (`Standalone E2E-v2.1`, `E2E-v4.3`, `E2E-v5.2`, `E2E-Frozen (v6.3)`); `absence: paper/draft_main_conference.md — expected disclosure of v6.0–v6.2 trajectory and multiple-testing correction; checked Abstract, §5.1–§5.3, Table 3, Table 4`
  - Why it matters: Selecting the best checkpoint across eight full-250 Dev runs inflates Dev-250 accuracy via winner's curse, directly explaining part of the `-4.00pp` Dev-to-Holdout drop (`42.40% -> 38.40%`). Under Holm-Bonferroni across Table 4's hypothesis tests, borderline contrasts (`world_tbl vs. world_notbl`, `p = 0.0357`) lose significance at alpha = 0.05.
  - Suggestion: Add the complete `v2.1`–`v6.3` trajectory (at least in an appendix table), explicitly note that `v6.3` was selected on Dev-250 prior to freezing for Suites B and C, and report Holm-adjusted p-values alongside raw exact p-values in Table 4.
  - Severity: Major
  - Confidence: 5 — direct verification of `audit_full250_v63_local.txt` and exact binomial/Holm calculations

- W2: Underpowered Dev-250 comparisons, omitted subgroup p-values, and over-interpretation of a wide null 2x2 interaction CI.
  - Problem: With 65 discordant pairs (`+34/-31`) on Dev-250 (`n = 250`), an exact two-sided McNemar test has 80% power (alpha = 0.05) only for a ~`9.0pp` effect (and ~`11.9pp` on `multiple`, with 45 discordant pairs across `n = 158`). Yet the paper omits the paired exact McNemar p-values for `multiple` and `unique` vs. `TAB-Base`, which we compute directly from the raw JSONLs as `p = 0.2327` (`+27/-18`, `multiple`) and `p = 0.2632` (`+7/-13`, `unique`). Likewise, the Suite A 2x2 interaction estimate (`+0.00pp`, CI `[-5.11, +5.04]pp`) spans `10.15pp`, yet the text states it proves "clean orthogonal complementarity."
  - Evidence Anchor: `text: §5.2 "outperforms TAB-Base by +5.70pp on multiple queries (37.34% vs. 31.65%, +27/-18, CI [-3.27, +14.10]pp)"`; `text: §5.3 "proving clean orthogonal complementarity between visual orientation alignment and explicit metric coordinates"`
  - Why it matters: Lack of statistical significance in a `n = 250` trial reflects insufficient power, not proof of zero interaction or established `multiple` superiority. The `+5.70pp` `multiple` headline appears in the Abstract, Introduction, and Conclusion without clarifying `p = 0.2327`.
  - Suggestion: Report explicit MDE/power calculations in §5.1, add `p = 0.2327` (`multiple`) and `p = 0.2632` (`unique`) in §5.2, and soften "proving clean orthogonal complementarity" to "consistent with approximate additivity (though the CI spans ±5pp of potential interaction)."
  - Severity: Major
  - Confidence: 5 — verified directly against Dev-250 raw JSONLs and analytical McNemar power math

- W3: Unpaired z-test in Suite B ignores severe intra-scene clustering, and a 22.6pp-wide CI does not prove "zero overfitting."
  - Problem: Section 5.1 states that "intra-scene query correlation is never ignored." However, Dev-250 spans 115 scenes (1–8 queries/scene, mean `2.17`; binary `@0.5` `ICC = -0.012`, `DEFF = 1.00`, `N_eff = 250.0`), whereas Holdout-250 concentrates 250 queries into only 26 scenes (4–12 queries/scene, mean `9.62`; `ICC = 0.158`, `DEFF = 2.36`, `N_eff = 106.1`). Yet Abstract, §5.5, and Conclusion cite an i.i.d. unpaired two-proportion z-test (`z = -0.911`, `p = 0.3621`) and frame parity as "confirming zero overfitting." Our unpaired scene-clustered bootstrap (`B = 10,000`, `seed = 42`) confirms the CI (`[-14.83, +7.60]pp`, matching reported `[-14.77, +7.79]pp`) and yields a larger two-sided cluster p-value (`p ≈ 0.48`).
  - Evidence Anchor: `text: §5.5 "(unpaired two-proportion z = -0.911, p = 0.3621, scene-clustered 95% CI [-14.77, +7.79]pp)"`; `text: §7 "confirms zero overfitting (38.40% Acc@0.5, p = 0.3621 vs. Dev-250"`
  - Why it matters: Using an i.i.d. z-test when `DEFF = 2.36` understates standard errors. More substantively, failing to reject a null difference when the 95% CI spans `[-14.77, +7.79]pp` does not prove equivalence or "zero overfitting"—it leaves up to a ~15pp real generalization drop compatible with the data.
  - Suggestion: Replace the primary z-test with the scene-clustered bootstrap or cluster-adjusted Wald/t-test (26 vs. 115 clusters), report `N_eff` and ICC, and rephrase "confirms zero overfitting" to "shows no statistically significant drop within wide 26-scene uncertainty (`CI [-14.77, +7.79]pp`)."
  - Severity: Major
  - Confidence: 5 — computed exact ICC, DEFF, `N_eff`, and cluster bootstrap directly from Holdout/Dev JSONLs

- W4: Lack of paired `TAB-Base` on Holdout-250 and Nr3D, cross-split latency ratios, and under-analyzed 16.39pp scene-stratum gap.
  - Problem: Dev-250 is the only split with a matched-backbone active baseline. Table 5 compares Holdout-250 `E2E-Frozen` (`38.40%`, `59.0 s/q`) directly against Dev-250 `TAB-Base` (`41.20%`, `563.1 s/q`), reporting `multiple +2.12pp` and `9.55x faster`. Note that `E2E-Frozen` itself ran `29.0 s/q` (`33%`) faster on Holdout-250 than Dev-250 (`59.0` vs. `88.0 s/q`), so `9.55x` divides Dev-250 baseline latency by Holdout-250 candidate latency. Furthermore, Holdout-250 exhibits a `16.39pp` spread between the 18 Nr3D-overlap scenes (`42.86%`, `n = 182`) and the 8 completely unseen non-Nr3D scenes (`26.47%`, `n = 68`).
  - Evidence Anchor: `table: Table 5` (`Delta: Holdout vs. TAB-Base (Dev ref.)`, `+2.12pp`, `9.55x faster`)
  - Why it matters: Cross-split ratios conflate algorithm speed/accuracy with scene complexity, cluster density, and API load variations between runs. Even though the 8 unseen scenes are small (`n = 68`), a `26.47%` `@0.5` result cannot be dismissed solely by anecdotal examples (`scene0461_00` `100%` vs. `scene0015_00` `0/6`).
  - Suggestion: Do not headline `9.55x` speedup or `+2.12pp` `multiple` across disjoint splits as performance gains; keep `6.40x` (paired Dev-250) as the sole speedup headline. Add a cluster-level CI/permutation test for the 18 vs. 8 scene split and run at least a stratified subset (e.g., `n = 50`–`68` across the 8 non-Nr3D scenes) with `TAB-Base` if budget permits.
  - Severity: Major
  - Confidence: 5 — verified cross-split definitions and latency/scene distributions in Table 5 and `RUN_REPORT_SUITE_B.md`

- W5: Incomplete reproducibility specification (unpinned API snapshot, missing Table 2 hyperparameters, omitted prompts, no blind code archive, and unquantified API non-determinism).
  - Problem: All primary runs rely on `api:qwen3.5-35b-a3b` without naming the API provider, endpoint, serving date, or immutable model snapshot/hash, and without a repeated-run variance check to rule out MoE/serving non-determinism at `temperature = 0`. The run manifests contain 52 configuration keys, but Table 2 omits roughly half (including `core_views=32`, `refine_views=12`, `refine_thresh=0.45`, `refine_max_orig_frames=4`, `vc_linkage=average`, `clean_mode=strict`, `no_tiebreak=true`, `bbox_q_low/high`, Open3D SOR/DBSCAN parameters, `top_p`, `max_tokens` for `TAB_THINKING=1`, and exact SAM3 checkpoint/commit). System/user prompts and any anonymized code/data archive or supplementary appendix are absent.
  - Evidence Anchor: `table: Table 2` (`Frozen Parameter Setting (E2E-Frozen)`); `absence: paper/draft_main_conference.md — expected API snapshot/provider, repeat-run variance, prompts, full 52-key config, SAM3 checkpoint, and blind code URL; checked full manuscript`
  - Why it matters: External reviewers and replicators cannot reproduce exact prompts, token budgets, clustering settings, or API model state, and cannot confirm that `temperature = 0` over an external MoE endpoint is deterministic.
  - Suggestion: Add a complete Reproducibility Appendix listing all 52 manifest keys, verbatim prompts, exact SAM3/Open3D versions, API provider/date range (Dec 2026) with explicit non-determinism caveat, a 1-shot repeat check on a small subset (`n = 30`), and an anonymized code artifact link.
  - Severity: Major
  - Confidence: 5 — directly diffed Table 2 against all three 52-key JSONL manifests and scanned the manuscript text

- W6: Unacknowledged `TAB_THINKING=1` vs. `TAB_THINKING=0` reasoning-token asymmetry between `E2E-Frozen` and `TAB-Base`.
  - Problem: Section 5.1 states that `E2E-Frozen` runs with `TAB_THINKING=1` for reasoning, whereas `TAB-Base` uses `TAB_THINKING=0` for tool calls. Derived from the manuscript's own Dev-250 token totals (`104.34M - 103.02M = 1.32M` output tokens for `TAB-Base` vs. `4.85M - 1.92M = 2.93M` output/thinking tokens for `E2E-Frozen`; verified in `run_v63.log`: `out = 2,925,265`), `E2E-Frozen` consumes **`2.22x` MORE output/thinking tokens** per query than `TAB-Base` while slashing input tokens `53.6x`.
  - Evidence Anchor: `text: §5.1 "(TAB_THINKING=1 for E2E reasoning; TAB_THINKING=0 for query parsing and TAB-Base tool calls)"`; `text: §5.2 "total input+output tokens by 21.5x (4.85M vs. 104.34M, counting 2.93M thinking/output tokens)"`
  - Why it matters: Output/thinking tokens are typically billed at higher rates than input tokens and substantially enhance spatial reasoning accuracy. Framing efficiency solely around input tokens (`53.6x`) and calls (`81.7x`) without highlighting the `2.22x` output-token increase—and without ablating `E2E-Frozen` at `TAB_THINKING=0`—leaves a reasoning-mode confound in the matched-backbone comparison.
  - Suggestion: Explicitly tabulate input tokens, output/thinking tokens, and estimated API dollar cost separately in Table 3, and report an ablation or note quantifying `E2E-Frozen` with `TAB_THINKING=0` vs. `1`.
  - Severity: Major
  - Confidence: 5 — verified exact token counts from `run_v63.log` and §5.2 arithmetic

- W7: Numerator/denominator mismatch in §5.4 conditional backend accuracy due to Stage-3 `CoreRefine` rescues.
  - Problem: Section 5.4 reports Dev-250 `multiple` conditional accuracy as `59/84 = 70.2%` with `26` backend/refinement misses, yet `59 + 26 = 85 != 84`. Raw JSONL inspection identifies `idx=1` (`scene0222_00`, `multiple`), where `oracle_iou = 0.4063 < 0.50` was lifted to `pred_iou = 0.5164` by `CoreRefine`. True pre-refine conversion from `oracle@0.5` is `58/84 = 69.0%`. The identical mismatch occurs in Holdout-250 (`idx=88`, `scene0389_00`, `multiple`, `0.4187 -> 0.5675`), making `96 + 29 = 125 != 124` and `124 + 64 = 188 != 189` (`or25`); true pre-refine `multiple` conditional accuracy is `50/73 = 68.5%`, not `69.9%`. Holdout `multiple` bucket counts are also omitted (only derivable by subtraction).
  - Evidence Anchor: `text: §5.4 "the pipeline converts 59/84 (70.2% conditional accuracy), with remaining losses split cleanly across backend disambiguation (26)"`; `text: §5.4 "multiple conditional backend accuracy holds steady at 69.9% (51/73"`
  - Why it matters: Mixing a post-refinement numerator with a pre-refinement oracle denominator breaks disjoint-partition accounting (`sum != n_oracle`) and makes the stage decomposition fail an arithmetic check.
  - Suggestion: Either compute conditional accuracy strictly pre-refinement (`58/84 = 69.0%` Dev, `50/73 = 68.5%` Holdout) and add a `+1 CoreRefine cross-threshold rescue` entry, or define the denominator using post-refine oracle boxes. List Holdout `multiple` bucket counts explicitly.
  - Severity: Minor
  - Confidence: 5 — directly inspected `idx=1` (Dev `v6.3`) and `idx=88` (Holdout) in raw JSONLs

- W8: Incomplete reporting of Suite A 2x2 simple-effect contrasts and unvalidated Geo-Refine thresholds.
  - Problem: `summary_suite_a_full250.txt` contains four 2x2 simple-effect contrasts, yet Table 4 omits `hbev_tbl vs. world_tbl` (`+2.80pp`, `+15/-8`, `p = 0.2100`, CI `[-0.81, +6.30]pp`) and `hbev_tbl vs. hbev_notbl` (`+4.80pp`, `+22/-10`, `p = 0.0501`, CI `[+0.41, +9.16]pp`). Notably, Heading-Up BEV alone does not reach `p < 0.05` in either table stratum (`p = 0.1892` without table; `p = 0.2100` with table). Separately, the Dual-Paradigm Geo-Refine thresholds (`0.30 / 0.50` in §4.3) are only evaluated on Dev-250 without cross-validation or Holdout-250 testing.
  - Evidence Anchor: `table: Table 4` (rows `[A1]`); `equation: §4.3` (`0.30 <= IoU_3D(B_tab, B_e2e) < 0.50`)
  - Why it matters: Selective display of the two more favorable simple effects hides that neither Heading-Up BEV contrast reaches nominal significance individually; reporting all four contrasts and the pooled main effects improves causal transparency.
  - Suggestion: Add the two omitted `A1` contrasts (plus pooled Heading-Up and Table main-effect rows with CIs) to Table 4, and state explicitly that Geo-Refine thresholds `0.30/0.50` lack out-of-sample validation.
  - Severity: Minor
  - Confidence: 5 — verified directly against `summary_suite_a_full250.txt`

- W9: Internal unit typo, missing table captions/reference collisions, rounding mismatches, and retry/wall-clock accounting gaps.
  - Problem: Several minor reporting errors appear across the draft:
    1. §5.1 line 125 writes "`210` scenes overlapping ScanRefer dev and `40` completely unseen scenes" on Nr3D — these are **210 queries** (across 81 scenes) and **40 queries** (across 18 scenes), since Nr3D has 99 scenes total.
    2. None of the six Markdown tables carry explicit captions (`Table 1:`–`Table 6:`), and `Table 1` collides with citations to the original TAB-Agent paper's "Table 1" (§3.1, Abstract, §5.2, Table 5).
    3. Table 5 deltas reflect minor rounding differences vs. exact fractions: `-12.16pp` (exact `-12.15pp`), `+2.12pp` (exact `+2.13pp`), `-4.84pp` (exact `-4.83pp`).
    4. `TAB-Base`'s `inv_box = 1` abort and `E2E-Frozen`'s `no_clusters = 1` failures (Dev-250, Holdout-250 `idx=35`, Nr3D `idx=9`) are not flagged inside Tables 3, 5, and 6.
    5. Run logs record API read timeouts/retries (`3` in Dev `v6.3`, `4` in Holdout, `3` in Nr3D), and Holdout reports `4.09 h` compute sum (`mean = 59.0 s/q`) alongside `4 h 49 m` wall clock (`69.4 s/q` effective, `+17.7%` overhead) without clarifying whether retried attempts are included in logged call/token totals.
  - Evidence Anchor: `text: §5.1 "210 scenes overlapping ScanRefer dev and 40 completely unseen scenes"`; `table: Table 5` (`-12.16pp`, `+2.12pp`, `-4.84pp`)
  - Why it matters: These errors undermine audit precision, especially in a paper foregrounding exact `float64` auditing and cost accounting.
  - Suggestion: Fix line 125 to queries/scenes counts, add explicit captions to Tables 1–6 (using "TAB paper Table 1" for external references), harmonize Table 5 rounding rules, add status footnotes for `inv_box`/`no_clusters`, and clarify retry/wall-clock accounting.
  - Severity: Minor
  - Confidence: 5 — verified directly against draft lines, Nr3D JSONL, `audit_full250_v63_local.txt`, and run logs

- W10: Unverified backbone attribution against `TAB-Official` (`Qwen3-VL-32B-Instruct`).
  - Problem: `TAB-Official` lacks latency, call, and token counts in Table 3, and `E2E-Frozen` is never evaluated on `Qwen3-VL-32B-Instruct`. Attributing the `-2.80pp` to `-4.00pp` Dev-250 gap and the `-21.1pp` Nr3D `hard` gap partly to the "VLM backbone offset" therefore relies on assuming that `E2E-Frozen` experiences the same `-4.00pp` penalty from `qwen3.5-35b-a3b` as `TAB-Base` did.
  - Evidence Anchor: `text: §5.2 "reflecting both the -4.00pp VLM backbone offset observed on TAB-Base and the coarse spatial tightness"`; `table: Table 3` (blank cost cells for `TAB-Official`)
  - Why it matters: Different prompting paradigms (single-pass multi-image BEV harness vs. multi-turn tool loop) can exhibit very different scaling gaps across VLM backbones, so the assumed `-4.00pp` transfer is untested.
  - Suggestion: Because `E2E-Frozen` requires only ~834–899 calls on a 250-query split, running `E2E-Frozen` locally on `Qwen3-VL-32B-Instruct` would cleanly remove this confound. If compute blocks it, frame the backbone offset as a hypothesis rather than a proven decomposition.
  - Severity: Minor
  - Confidence: 4 — methodological inference grounded in §5.2 and §6

## Detailed Comments

### Experimental Setup & Reproducibility
- All three archived manifests (`v6.3`, Holdout-250, Nr3D-250) confirm exact config freezing across 51 shared keys (`dual_view_always` is `None` in `v6.3` and `False` in Holdout/Nr3D, functionally equivalent). This is commendable.
- However, Table 2 documents only ~24 of 52 manifest keys. Please supply an appendix table with the full manifest diff/defaults, exact prompts, Open3D SOR/DBSCAN parameters, SAM3 checkpoint/hash, and `TAB_THINKING=1` max-output-token cap.
- Note `axisAlignment` dependency (§4): although standard for ScanNet GT evaluation, explicitly flag it alongside pose/intrinsics in the reproducibility checklist.
- Confirm the exact serving provider, model snapshot/date (logs span 2026-12-11 to 2026-12-19), and any `seed` passed to the API (only bootstrap `seed = 42` and Holdout `seed = 2026` are currently documented).
- Note the `10` transient read timeouts across the three runs (`3` Dev, `4` Holdout, `3` Nr3D) and verify whether failed-before-retry calls consume billable API tokens omitted from `834`/`804`/`899`.

### Statistical Analysis & Power
- Analytical 80% power MDE (alpha = 0.05, two-sided exact McNemar approximation):
  - Dev-250 `E2E-v6.3` vs. `TAB-Base` (`65` discordant / `250`): MDE ≈ `9.0pp`.
  - Dev-250 `multiple` (`45` discordant / `158`): MDE ≈ `11.9pp`.
  - Dev-250 `E2E-v6.3` vs. `TAB-Official` (`67` discordant / `250`): MDE ≈ `9.1pp`.
- Missing paired p-values computed from raw Dev-250 JSONLs:
  - `E2E-v6.3` vs. `TAB-Base` (`unique`, `n = 92`): `+7/-13`, exact McNemar `p = 0.2632`.
  - `E2E-v6.3` vs. `TAB-Base` (`multiple`, `n = 158`): `+27/-18`, exact McNemar `p = 0.2327`.
- All Suite A exact McNemar p-values match `summary_suite_a_full250.txt` verbatim:
  - `A2` VC vs. AABB: `+39/-11`, `p = 0.0001`
  - `A1` `hbev_notbl` vs. `world_notbl`: `+14/-7`, `p = 0.1892`
  - `A1` `world_tbl` vs. `world_notbl`: `+20/-8`, `p = 0.0357`
  - `A1` `hbev_tbl` vs. `world_tbl` (omitted in Table 4): `+15/-8`, `p = 0.2100`
  - `A1` `hbev_tbl` vs. `hbev_notbl` (omitted in Table 4): `+22/-10`, `p = 0.0501`
  - `A1` `hbev_tbl` vs. `world_notbl`: `+27/-8`, `p = 0.0019`
  - `A0` DV vs. SV: `+7/-0`, `p = 0.0156`
  - `A0` DV+Core vs. DV: `+2/-0`, `p = 0.5000`
- Holm-Bonferroni adjustment across the 7 displayed Table 4 tests: `A2` (`0.0001`), `A1 hbev_tbl vs. world_notbl` (`0.0019`), and `A0 DV vs. SV` (`0.0156`) remain significant at alpha = 0.05 (wait: `0.0156 * 5 = 0.078`, so **only `A2` and `A1 combined` remain `< 0.05` strictly under Holm over 7 tests!**), while `world_tbl vs. world_notbl` (`0.0357 * 4 = 0.143`) does not. Clearly specify the primary confirmatory family before computing adjusted p-values.
- Holdout vs. Dev clustering diagnostics:
  - Dev-250 (`115` scenes): 1–8 queries/scene (mean `2.17`), binary `@0.5` `ICC = -0.012`, `DEFF = 1.00`, `N_eff = 250.0`.
  - Holdout-250 (`26` scenes): 4–12 queries/scene (mean `9.62`), binary `@0.5` `ICC = 0.158`, `DEFF = 2.36`, `N_eff = 106.1`.
  - Unpaired i.i.d. z-test: `z = -0.911`, `p = 0.3621` (reproduced).
  - Unpaired scene-clustered bootstrap (`B = 10,000`, `seed = 42`): 95% CI `[-14.83, +7.60]pp`, two-sided `p ≈ 0.4846` (matches manuscript's `[-14.77, +7.79]pp` CI).
- Note on §5.2 Geo-Refine p-values: `v2.1` (`+13/-2`, `p = 0.0074`), `v6.3` (`+17/-3`, `p = 0.0026`), dual-arb `43.60%` (`+19/-13`, `p = 0.3771`), and `44.00%` (`+18/-11`, `p = 0.2649`) all reproduce exactly.

### Suite A / B / C Integrity
- Suite A: Verified matched-pool integrity and exact numbers against `summary_suite_a_full250.txt`. Consider adding the pooled main effects of Heading-Up BEV and Spatial Table alongside the four cell-to-cell contrasts.
- Suite B: Verified `overlap = 0`, `26` scenes, `n = 250` (`99 unique`, `151 multiple`), `18` Nr3D-overlap scenes (`182` queries, `78/182 = 42.86%`, `@0.25 = 63.74%`, `mIoU = 0.3815`), `8` non-Nr3D scenes (`68` queries, `18/68 = 26.47%`, `@0.25 = 44.12%`, `mIoU = 0.2574`), Dual-View (`trig = 88`, `dis = 51`, `SV = 93`, `Pre = 95`, `+3/-1`, `p = 0.6250`; `Final = 96`, `+1/-0`, `p = 1.0000`), and `sum_s = 14,738.0 s` (`4.09 h`, `mean = 58.95 s/q`, `p50 = 35.15 s/q`, `min = 0.9 s`, `max = 615.4 s`). Note the extreme right skew (`min = 0.9 s` to `max = 615.4 s` on Holdout; `6.6 s` to `616.6 s` on Dev).
- Suite C: Verified `n = 250`, `99` unique scenes (`81` Dev-overlap with `210` queries; `18` unseen with `40` queries), `1` `no_clusters` (`idx=9`, `scene0086_00`, `multiple`), `sum_s = 21,147.9 s` (`5.87 h`, `mean = 84.59 s/q`, `p50 = 61.80 s/q`), `899` calls, `2,113,570` input tokens, `3,230,187` output tokens. Subgroup counts sum correctly (`136+114 = 250`, `96+154 = 250`, `210+40 = 250`) and deltas match `summary_suite_c_nr3d.txt`.

### Internal Numeric Consistency Audit
- Exact matches verified:
  - Table 3 ratios: `563.1 / 88.0 = 6.40x`, `513.6 / 64.8 = 7.93x`, `68,143 / 834 = 81.7x`, `103.02 / 1.92 = 53.6x`, `104.34 / 4.85 = 21.5x`, `39.10 h`, `6.11 h`.
  - Table 3 percentages: `TAB-Base` `57.61%` / `31.65%` (`25.96pp` gap), `E2E-v6.3` `51.09%` / `37.34%` (`+5.70pp` `multiple`), `TAB-Official` `56.52%` / `38.61%`.
  - Geo-Refine counts: `v2.1` `114/250 = 45.60%` (`59/92 = 64.13%`, `55/158 = 34.81%`); `v6.3` `117/250 = 46.80%` (`59/92 = 64.13%`, `58/158 = 36.71%`).
  - Holdout Wilson 95% CI: `[32.59%, 44.56%]` (exact match).
  - Table 5 compute ratios (note cross-split caveat in W4): `563.1 / 59.0 = 9.544x -> 9.55x`, `68,143 / 804 = 84.75x -> 84.8x`, `103.02 / 1.826484 = 56.40x -> 56.4x`.
- Discrepancies / issues flagged:
  1. §5.1 line 125: "`210` scenes overlapping ScanRefer dev and `40` completely unseen scenes" → should be **queries** (in 81 and 18 scenes, respectively).
  2. §5.4 line 177: Dev `multiple` `59 + 26 = 85 != 84` (`idx=1` `CoreRefine` rescue from `0.4063 -> 0.5164`); pre-refine conversion is `58/84 = 69.0%`, not `70.2%`.
  3. §5.4 line 181: Holdout `total` `96 + 29 = 125 != 124` and `124 + 64 = 188 != 189` (`idx=88` `CoreRefine` rescue from `0.4187 -> 0.5675`); pre-refine `multiple` conversion is `50/73 = 68.5%`, not `69.9%`.
  4. Table 5 rounding: `-12.16pp` (exact `-12.15pp`), `+2.12pp` (exact `+2.13pp`), `-4.84pp` (exact `-4.83pp`), and `4.09 h` (exact from `14,738.0 s`) vs. `59.0 * 250 / 3600 = 4.10 h`.
  5. Table numbering: Add explicit captions for Tables 1–6 and disambiguate references to the original TAB-Agent paper's "Table 1."

## Questions for Authors
1. Why were `E2E-v6.0` (`38.00%`), `v6.1` (`40.00%`), and `v6.2` (`37.20%`) omitted from Table 3, and what specific changes produced the `+5.20pp` (`p = 0.0044`) jump from `v6.2` to `v6.3` on Dev-250?
2. What is the accuracy and latency of `E2E-Frozen` with `TAB_THINKING=0` (matching `TAB-Base`'s tool-call thinking mode), and what is the estimated total API dollar cost for both `E2E-Frozen` and `TAB-Base` factoring in input vs. thinking/output token pricing?
3. How stable is `api:qwen3.5-35b-a3b` at `temperature = 0` across repeated calls on a fixed subset (e.g., `n = 30`–`50`)? Which provider/endpoint and serving date range produced each suite?
4. Will you provide an anonymized repository containing all 52 config keys, verbatim prompts, and exact evaluation scripts (`audit_validation_suites.py`, `offline_eval_audit.py`), and clarify whether timeout-retried requests are included in the reported call/token totals?
5. Can you evaluate `E2E-Frozen` (~834–899 calls) locally on `Qwen3-VL-32B-Instruct` via vLLM to disentangle VLM backbone differences from the 24-frame sampling gap against `TAB-Official`?
6. For Holdout-250's `8` non-Nr3D scenes (`26.47%`, `n = 68`), what is the scene-clustered difference/CI vs. the `18` Nr3D-overlap scenes (`42.86%`, `n = 182`), and are there systematic scene-geometry differences (e.g., object size, camera trajectory coverage) explaining the gap?

## Criteria Check
- `criteria_binding_unavailable`: No venue-specific reviewer rubric binding file was supplied alongside the task prompt. Evaluation used standard ACL Main / EMNLP Main / CoRL methodology, statistical rigor, causal ablation, generalization, and reproducibility criteria reflected in Card 2 (`pre_submission_review_cards.md`).
