# Pre-Submission Review Phase 0: Coverage & Reviewer Configuration Cards

Target venues: ACL Main / EMNLP Main / CoRL (confirmed by author on 2026-12-17).
Manuscript: `paper/draft_main_conference.md` (~6,328 words, 7 sections, 6 tables, 5 figures, 7 verified references).
Mode: `full` pre-submission peer review (`academic-paper-reviewer` v1.11.1, Phase 0 only).
Status: **Paused at Checkpoint Rule 1** — Phase 1 reviewer seats have NOT been dispatched. Awaiting author confirmation of the 4 dynamic cards (plus fixed Seat 5 Devil's Advocate).

---

## Coverage

| Component | Status | Location Anchor |
|---|---|---|
| Title & Abstract | Read in full | `draft_main_conference.md` L1–L8 |
| Section 1: Introduction & Contributions | Read in full | `draft_main_conference.md` L11–L34 |
| Section 2: Related Work & Table 1 | Read in full | `draft_main_conference.md` L37–L52 |
| Section 3: Empirical Diagnosis (Dual Bottleneck) | Read in full | `draft_main_conference.md` L55–L69 |
| Section 4: Method (`E2E-Frozen`, Table 2, Dual-Hybrid) | Read in full | `draft_main_conference.md` L72–L115 |
| Section 5: Experiments (Dev-250, Suite A, B, C, Error Decomp., Qual.) | Read in full | `draft_main_conference.md` L118–L225 |
| Section 6: Limitations and Future Work | Read in full | `draft_main_conference.md` L227–L232 |
| Section 7: Conclusion | Read in full | `draft_main_conference.md` L235–L238 |
| References (7 entries, 7/7 matched bidirectional) | Verified | `draft_main_conference.md` L241–L249 |
| Figures 1–5 (300 DPI PNG + PDF) | Regenerated & visually inspected (`fig1`, `fig3`, `fig4` updated for Suite B) | `paper/figures/fig1..fig5.png` |
| Raw JSONL/log backing audits (`offline_eval_audit.py`, `audit_validation_suites.py`) | Verified independently | `tab_cloud/results_full250/`, `tab_cloud/e2e_results/`, `tab_cloud/holdout_data/` |
| External supplementary materials / anonymized code archive | `[unverified]` (not yet packaged for blind submission) | Not present in draft |

---

## Stakeholder Coverage

- **Who the manuscript assumes will benefit:** Researchers and embodied-robotics practitioners needing training-free, zero-GT-mesh 3D visual grounding under bounded latency and API budgets (especially on cluttered multi-instance queries).
- **Who bears the cost:** Evaluators verifying baseline parity (`TAB-Base` requires ~35–39 h / ~68k API calls per 250-query split) and users operating on dense scenes or requiring tight single-object `@0.25` bounding boxes where 24-frame uniform sampling lags active zoom-in.
- **Who may be left out:** Non-English grounding speakers, dynamic/non-static indoor scenes, real-world noisy depth cameras (beyond curated ScanNet RGB-D), and users needing real-time (<1 s) robotic control.
- **Assigned seat competence:** Peer Reviewer 3 (Perspective & Systems) explicitly audits beneficiaries, cost bearers, deployment trade-offs, and omitted real-world stakeholders; Devil's Advocate (Seat 5) audits whether cross-split comparisons and compute-cost arguments create hidden blind spots.

---

## Field Analysis

- **Primary Discipline:** Vision-and-Language Embodied AI / Multimodal Agents (NLP + 3D Vision intersection).
- **Secondary Discipline:** Robotics Perception & Spatial Reasoning (RGB-D 3D Visual Grounding).
- **Research Paradigm:** Empirical diagnosis + training-free architectural decoupling + controlled causal ablation.
- **Methodology Type:** Quantitative benchmark evaluation with paired exact tests (`McNemar`), scene-clustered bootstrap CIs, 2×2 factorial ablation, cross-dataset zero-tuning transfer, and scene-disjoint holdout audit.
- **Target Tier:** Main conference (ACL / EMNLP Main / CoRL).
- **Paper Maturity:** Complete empirical draft with Suite A, B, and C closed; pre-submission tightening stage.

---

## Reviewer Configuration Cards (4 Dynamic Seats + 1 Fixed Seat)

### Card 1 — Journal-Fit Reviewer (`eic_agent`, internal ID `EIC`)
- **Persona:** Senior Area Chair / Associate Editor covering Embodied Vision-Language Grounding and Efficient Multimodal Agents at EMNLP / ACL Main / CoRL.
- **Primary Expertise:** Paradigm-level significance, scientific positioning, honesty of Pareto trade-offs, and audience relevance.
- **Key Review Focus:**
  - Does the paper's core scientific message ("decoupling active exploration from global 3D spatial consensus") clearly surpass a mere engineering speedup of TAB-Agent?
  - Are the headline claims strictly calibrated to the matched-backbone evidence (`+1.20pp` overall, `p = 0.8043`, vs. `+5.70pp` `multiple` and `6.40×`–`9.55×` speedup) without over-claiming superiority over `TAB-Official` (`32B-VL`)?
  - Is the balance between positive results, negative results (VLM arbitration degradation), and limitations compelling for main-conference readers?
- **Location Anchors:** Abstract L5–L7, Section 1 L17–L29, Table 3, Section 6 L227–L232.

### Card 2 — Peer Reviewer 1: Methodology & Statistics (`methodology_reviewer_agent`)
- **Persona:** Quantitative ML / NLP Evaluation Specialist focusing on causal ablations, non-parametric inference, leakage control, and reproducibility.
- **Primary Expertise:** Paired binary hypothesis testing, scene-clustered bootstrap resampling, factorial interaction design, error decomposition, and reproducible benchmarking.
- **Key Review Focus:**
  - Verify statistical rigor of Dev-250 paired comparisons (`McNemar`, scene-clustered 95% CIs, `B = 10,000`), Suite A 2×2 interaction (`+0.00pp`, CI `[-5.11, +5.04]pp`), and Suite B unpaired Holdout vs. Dev comparison (`z = -0.911`, `p = 0.3621`, `26`-scene cluster CI `[-14.77, +7.79]pp`).
  - Scrutinize the lack of a paired `TAB-Base` run on Suite B Holdout-250 and quarantined Nr3D `TAB-Base` run: are cross-split reference caveats sufficiently prominent and immune to misinterpretation?
  - Check statistical power and potential post-hoc selection bias across iterative `v2.1 -> v6.3` development on Dev-250 vs. frozen evaluation on Holdout-250 (`26` scenes, `8` non-Nr3D scenes scoring `26.47%`).
  - Check reproducibility gaps: random seeds, API model version pinning (`qwen3.5-35b-a3b`), latency variance (`p50/p95`), and prompt/code release readiness (`[unverified]`).
- **Location Anchors:** Table 2, Section 5.1, Table 3, Table 4 (Suite A), Table 5 (Suite B), Table 6 (Suite C).

### Card 3 — Peer Reviewer 2: Domain Expertise (`domain_reviewer_agent`)
- **Persona:** 3D Visual Grounding & Open-Vocabulary 3D Scene Understanding Researcher (CVPR/ECCV/CoRL background).
- **Primary Expertise:** ScanRefer, Nr3D/ReferIt3D protocols, zero-shot 3D grounding (`ZSVG3D`, `SeeGround`, `VLM-Grounder`, `TAB-Agent`), multi-view mask graph clustering (`MaskClustering`), and RGB-D coordinate conventions.
- **Key Review Focus:**
  - Technical novelty and clarity of the mutex-constrained depth-buffered View-Consensus frontend vs. `MaskClustering` (Yan et al., 2024) and naive AABB-Union.
  - Completeness of Related Work (only 7 core references): are critical concurrent/recent zero-shot 3D-VG baselines or spatial-BEV VLM grounding methods missing?
  - Fair interpretation of the `-4.00pp` backbone offset (`Qwen3-VL-32B-Instruct` vs. `qwen3.5-35b-a3b`), the `-13.20pp` `@0.25` tightness gap, and the `-21.1pp` Nr3D `hard` gap.
  - Validity of the Dual-Paradigm Geometric Refinement rule (`0.30 / 0.50`) as a standalone contribution vs. a simple ensemble heuristic.
- **Location Anchors:** Table 1 (Related Work), Section 3.2–3.3, Section 4.1–4.3, Section 5.4, Section 5.6 (Nr3D).

### Card 4 — Peer Reviewer 3: Cross-Disciplinary Perspective & Systems (`perspective_reviewer_agent`)
- **Persona:** Embodied Robotics Systems & Efficient Multimodal Deployment Researcher.
- **Primary Expertise:** Real-robot RGB-D pipelines, edge/API compute economics, latency tails, failure modes in real homes, and stakeholder trade-offs.
- **Key Review Focus:**
  - Practical deployability of `59–88 s/q` (p95 `166–224 s/q`) and `~3.2–3.6` VLM calls/query in real embodied workflows vs. `563 s/q` active agents.
  - Stakeholder audit: who benefits from training-free RGB-D grounding, who bears the residual failure risk (flat tabletops `scene0015_00`, wall windows `scene0684_00`, dense `hard` Nr3D rooms), and how the paper handles `axisAlignment` / pose assumptions absent on uncalibrated robots.
  - Ethical / transparency review: honest disclosure of the quarantined Nr3D `TAB-Base` launch-dir bug, unaligned cross-split caveats, API dependency, and missing open-weight reproduction (`Qwen3-VL-32B-Instruct`).
- **Location Anchors:** Section 1, Section 4.2, Section 5.5 (Holdout scene strata), Figure 4 (Cost ledger), Section 6.

### Seat 5 — Fixed Devil's Advocate (`devils_advocate_reviewer_agent`)
- No dynamic configuration card (fixed fifth execution seat).
- Focus: Construct strongest possible rejection arguments (e.g., non-significant `+1.20pp` overall `@0.5` vs. matched `TAB-Base`, `38.40%` Holdout drop on the `8` non-Nr3D scenes `26.47%`, missing paired `Qwen3-VL-32B-Instruct` run, sparse 7-paper bibliography) and verify whether the manuscript's logic survives hostile Area Chair scrutiny.
