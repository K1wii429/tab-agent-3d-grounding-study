# Peer Review Report — Journal-Fit Reviewer (EIC)

## Manuscript Information
- Title: Decoupling Active Exploration and Global 3D Spatial Consensus: A Pareto-Optimal Diagnosis and Training-Free Framework for Multi-Instance 3D Visual Grounding
- Source file: `d:\HuaweiMoveData\Users\K1wii\Desktop\work for antigravity\TAB-3D-Grounding-Project\paper\draft_main_conference.md`
- Length / structure: 251 lines, 7 sections, 6 tables, 5 figures, 7 references
- Target venues: ACL Main / EMNLP Main / CoRL
- Stage: Blind pre-submission peer review (Phase 1, Seat 1)

## Reviewer Information
- Role: Journal-Fit Reviewer (internal ID: EIC)
- Identity: Senior Area Chair / Associate Editor covering Embodied Vision-Language Grounding and Efficient Multimodal Agents at ACL Main, EMNLP Main, and CoRL
- Review Focus: Scientific message beyond engineering speedup, calibration of headline claims to matched-backbone evidence, balance of positive results / negative results / limitations, originality, significance, clarity, and venue fit

## Overall Assessment
- Recommendation: Major Revision
- Confidence Score: 4/5 (experienced Senior AC in embodied vision-language grounding and efficient multimodal agents; did not independently audit raw JSONL files or statistical code, which lies outside this seat's focus)
- Summary Assessment:
This manuscript investigates a timely question for embodied multimodal agents: which components of zero-GT-mesh 3D visual grounding require multi-turn active viewpoint exploration, and which benefit more from global 3D spatial consensus? Through a systematic audit of TAB-Agent on ScanRefer, the authors diagnose a Dual Bottleneck spanning frontend cross-view clutter and backend single-view 2D disambiguation failure, then introduce E2E-Frozen, a training-free pipeline combining depth-buffered view-consensus clustering with a Camera-Heading-Up bird's-eye view and bidirectional metric spatial table. On matched qwen3.5-35b-a3b Dev-250 evaluation, E2E-Frozen cuts mean latency 6.40x and VLM calls 81.7x while achieving parity overall (+1.20pp, p = 0.8043) and gains on multiple (+5.70pp). Full-250 causal ablations, error decomposition, a Holdout-250 attempt, Nr3D transfer, and transparent negative arbitration results make this a promising, genuinely informative submission. However, I recommend Major Revision before acceptance at ACL Main, EMNLP Main, or CoRL. Three substantive issues hold the draft back: (1) headline text in the Abstract, Introduction, and Conclusion overstates non-significant differences as superiority and declares zero overfitting despite low power and 26.47% on eight fully unseen Holdout scenes; (2) the low-cost (~900-call) E2E-Frozen run on Qwen3-VL-32B-Instruct is missing, leaving backbone shift confounded with paradigm limits against TAB-Official; and (3) a seven-paper bibliography, single-baseline evaluation, missing linguistic or robotics framing, and internal-report formatting weaken its standing as a general paradigm paper.

## Strengths

### S1. Compelling paradigm-level framing backed by a diagnostic Dual Bottleneck audit
The paper asks a genuinely interesting scientific question that elevates the work above an ad-hoc runtime optimization: rather than merely pruning tool calls, it empirically separates multi-instance relational disambiguation from fine local bounding-box fitting. Showing that projecting even exact ground-truth 3D instances onto a first-person 2D image drops VLM accuracy to chance on clutter-heavy failures gives the reader a concrete reason why active 2D exploration loops stall on distractors.
- Evidence Anchor: `text: §1 "Which sub-problems in zero-GT-mesh 3D visual grounding truly require multi-turn active viewpoint exploration, and which are solved better"`
- Evidence Anchor: `text: §3.3 "single-view first-person disambiguation achieves 32.7% (17/52), matching the exact query-weighted uniform random baseline"`

### S2. Well-isolated, full-split causal ablations with reusable spatial-harness insights
Suite A locks candidate pools and SAM3 masks across all 250 queries rather than cherry-picking easy or failing subsets. The 2x2 factorial finding that camera-heading-up BEV alignment and bidirectional metric tables contribute additive, orthogonal gains (+7.60pp combined, +0.00pp interaction) is directly transferable to other embodied VLM agent designs, regardless of whether they use TAB-Agent.
- Evidence Anchor: `table: Table 4 rows "[A2] Frontend Clustering" (+11.20pp, p = 0.0001), "[A1] Heading-Up BEV + Table" (+7.60pp, p = 0.0019), "[A1] 2×2 Interaction (H × T)" (+0.00pp), and "[A0] Adaptive Dual-View" (+2.80pp, p = 0.0156)`

### S3. Rare transparency on negative results, limitations, and quarantined baselines
Reporting that post-hoc VLM arbitration degraded accuracy relative to simple geometric overlap rules provides a valuable lesson for researchers building VLM judges over 3D proposals. Equally commendable is the explicit disclosure and quarantine of a launch-directory-bugged Nr3D TAB-Base run instead of silently presenting a broken baseline.
- Evidence Anchor: `text: §5.7 "degraded 45.60% Geo-Refine to 43.60% (+19/-13 vs. Base, p = 0.3771) with naked boxes"`
- Evidence Anchor: `text: §6 "an early Nr3D TAB-Base run suffered a launch-directory bug preventing SKILL.md loading and was strictly quarantined"`

### S4. Explicit Pareto framing and careful cross-split labeling inside core tables
Inside Section 5 and Tables 3 and 5, the authors lay out the exact trade-offs between accuracy, boundary tightness, latency, VLM calls, and token usage without hiding the deficits against TAB-Official or the cross-split status of Holdout-250 reference baselines.
- Evidence Anchor: `table: Table 3 rows "TAB-Base" (41.20%, 563.1 s/q, 68,143 calls) and "E2E-Frozen (v6.3)" (42.40%, 88.0 s/q, 834 calls)`
- Evidence Anchor: `table: Table 5 rows "TAB-Base (Dev-250 ref., cross-split)" and "TAB-Official (Dev-250 ref., cross-split)"`

### S5. Stage-wise error decomposition cleanly connects deficits to sampling granularity
Breaking Dev-250 and Holdout-250 outcomes into disjoint frontend, truncation, tightness, and backend selection stages convincingly shows that the egocentric backend nearly saturates unique queries (97.9% conditional accuracy on Dev-250) and holds steady on multiple queries (70.2% vs. 69.9% on Holdout-250). That makes the -13.20pp Acc@0.25 gap interpretable and guides principled follow-up work.
- Evidence Anchor: `text: §5.4 "the backend + refinement stages select 47/48 correctly (97.9% conditional backend accuracy, only 1 selection miss)"`
- Evidence Anchor: `figure: Figure 3(b) showing disjoint Dev-250 and Holdout-250 stage error profiles`

## Weaknesses

### W1. Headline claims overstate non-significant differences and under-qualify "zero overfitting"
- Problem: While Section 5.2 honestly reports statistical uncertainty, the Abstract, Introduction, Figure 3 caption, and Conclusion use stronger victory language ("outperforming", "surpasses", "outperforms") for a +1.20pp overall Acc@0.5 difference (+34/-31, p = 0.8043, scene-clustered 95% CI [-5.91, +8.16]pp) without stating its non-significance right there. Likewise, the +5.70pp gain on multiple queries (whose CI [-3.27, +14.10]pp crosses zero and has no reported p-value in Section 5.2) is featured as an established superiority claim. Finally, the Abstract and Conclusion claim Holdout-250 "confirms zero overfitting" from a non-significant unpaired test (p = 0.3621, CI [-14.77, +7.79]pp across 26 scenes) while omitting that the 8 scenes unseen in both Dev-115 and Nr3D score 26.47% (vs. 42.86% on the 18 Nr3D-overlapping scenes).
- Evidence Anchor: `text: Abstract "outperforming the matched active baseline TAB-Base (41.20%, 103/250) by +1.20pp overall and +5.70pp on multiple queries"`
- Evidence Anchor: `text: Abstract "confirms zero overfitting: E2E-Frozen reaches 38.40% Acc@0.5 (p = 0.3621 vs. Dev-250)"`
- Evidence Anchor: `text: §5.2 "+1.20pp overall @0.5 (+34/-31, McNemar p = 0.8043, scene-clustered 95% CI [-5.91, +8.16]pp)"`
- Evidence Anchor: `text: Conclusion "outperforms matched active tool exploration on ScanRefer Dev-250 (42.40% vs. 41.20%, +5.70pp on multiple)"`
- Why it matters: Senior Area Chairs and readers routinely screen papers via Abstract, Introduction, Figure captions, and Conclusion. Claiming superiority on p = 0.8043 or confirming "zero overfitting" from a wide-CI null result creates a perception of claim inflation despite transparent tables inside Section 5.
- Suggestion: Recalibrate Abstract, Introduction, Figure 3 caption, and Conclusion to state accuracy parity overall (42.40% vs. 41.20%, +1.20pp, p = 0.8043), large efficiency gains (6.40x faster, 81.7x fewer calls), and a directional +5.70pp trend on multiple (explicitly listing its CI/p-value). Replace "confirms zero overfitting" with "shows no statistically detectable degradation across 26 unseen scenes, though variance is high and the 8 fully unseen non-Nr3D scenes drop to 26.47%".
- Severity: Major
- Confidence: 5/5 — direct textual comparison of headline sections against the paper's own reported statistics

### W2. Missing low-cost E2E-Frozen run on Qwen3-VL-32B-Instruct leaves backbone offset unresolved
- Problem: The paper compares E2E-Frozen (qwen3.5-35b-a3b) to TAB-Official (Qwen3-VL-32B-Instruct) and repeatedly attributes gaps (-2.80pp to -4.00pp @0.5, -13.20pp @0.25, -21.1pp Nr3D hard) to a mix of VLM backbone shift and 24-frame sampling granularity. Yet Section 6 explicitly notes that running E2E-Frozen directly on local Qwen3-VL-32B-Instruct takes only ~900 calls.
- Evidence Anchor: `text: §6 "Evaluating E2E-Frozen directly on local Qwen3-VL-32B-Instruct via vLLM is low-cost (~900 calls) and will cleanly remove the remaining backbone offset."`
- Evidence Anchor: `absence: Tables 3, 5, 6 — expected matched-backbone E2E-Frozen row on Qwen3-VL-32B-Instruct directly comparable to TAB-Official; checked Tables 3, 5, 6 and Section 6`
- Why it matters: For a main-conference acceptance decision, leaving an acknowledged ~900-call experiment undone is difficult to justify when that single run resolves the biggest confound in the paper. It would directly show whether global consensus beats, matches, or trails TAB-Official on the exact native checkpoint.
- Suggestion: Execute frozen E2E-Frozen on Qwen3-VL-32B-Instruct across ScanRefer Dev-250 and Nr3D-250 (and ideally Holdout-250, ~2,600 calls total) before submission, and include direct paired comparisons against TAB-Official.
- Severity: Major
- Confidence: 5/5 — direct assessment of experimental completeness and confound separation from the Area Chair perspective

### W3. Narrow single-agent, single-VLM scope risks reading as a TAB-Agent optimization report
- Problem: Although the core thesis claims a general paradigm decoupling across zero-GT-mesh 3D visual grounding, all experiments benchmark against one active agent (TAB-Agent) and evaluate E2E-Frozen on one VLM API model (qwen3.5-35b-a3b) at one main frame budget (k_frames = 24). Table 1 mentions ZSVG3D, SeeGround, and VLM-Grounder, but none appear as reference rows in the experimental tables. Moreover, the phrase "Pareto-Optimal" in the title claims optimality without sweeping the compute-accuracy frontier across frame budgets (e.g., k_frames = 12, 24, 48).
- Evidence Anchor: `absence: Tables 3, 5, 6 — expected quantitative reference context for VLM-Grounder or additional zero-shot 3D-VG baselines; checked Tables 1, 3, 5, 6`
- Evidence Anchor: `table: Table 3 rows "E2E-v2.1", "E2E-v4.3", "E2E-v5.2", and "E2E-Frozen (v6.3)" showing iterative development on Dev-250 with only one active baseline family`
- Why it matters: To convince ACL/EMNLP/CoRL reviewers that the decoupling insight generalizes beyond TAB-Agent, the paper needs either broader baseline context or cross-budget / cross-backbone evidence demonstrating the frontier shape rather than a single tuned operating point.
- Suggestion: Add a concise context table of published zero-shot 3D-VG results (explicitly separating GT-mesh methods from RGB-D-only agents), sweep k_frames (e.g., 12 / 24 / 48) on at least Dev-250 to substantiate a real Pareto curve, and replace "Pareto-Optimal" with "Pareto-Efficient" or "Accuracy–Latency Trade-Off".
- Severity: Major
- Confidence: 4/5 — grounded in main-conference standards for paradigm claims and baseline positioning

### W4. Sparse 7-paper bibliography and underspecified venue framing (NLP vs. Robotics)
- Problem: The reference list contains only 7 papers. It omits broader literature on spatial/BEV prompting for VLMs, efficient multimodal agent planning, open-vocabulary 3D grounding, and LLM/VLM-as-a-judge reliability. In addition, the analysis lacks venue-tailored depth: for ACL/EMNLP Main, there is no fine-grained linguistic breakdown of grounding expressions beyond binary unique/multiple and directional counts; for CoRL, the paper does not sufficiently situate its ScanNet assumptions (pre-computed axisAlignment, curated offline RGB-D trajectories, 59–88 s/q cloud latency with 166–224 s/q p95 tails) relative to real robotic deployment.
- Evidence Anchor: `absence: References — expected broader coverage of zero-shot 3D-VG, BEV/spatial prompting for VLMs, and efficient multimodal agents; checked References (7 entries total)`
- Why it matters: A 7-reference draft reads as incomplete to main-conference reviewers across all three target venues, and straddling ACL/EMNLP and CoRL without hitting either community's core expectations leaves the paper vulnerable to lukewarm venue-fit scores.
- Suggestion: Expand Related Work substantially to position the Dual Bottleneck and Heading-Up harness within recent spatial-reasoning VLM and zero-shot 3D-VG research. Choose one primary submission framing: add linguistic/relational utterance stratification if targeting ACL/EMNLP Main, or strengthen real-world RGB-D pose/latency/failure-mode discussion if targeting CoRL.
- Severity: Major
- Confidence: 4/5 — standard AC expectation for main-conference literature grounding and audience alignment

### W5. Mixed cross-split speedup headline and compressed negative arbitration result
- Problem: While the Dev-250 speedup is a clean matched comparison (6.40x faster, 81.7x fewer calls, 53.6x fewer input tokens), the card/paper context mixes in a 9.55x speedup calculated by dividing Holdout-250 E2E-Frozen latency (59.0 s/q) into Dev-250 TAB-Base latency (563.1 s/q). Separately, the negative result on VLM arbitration—one of the most insightful findings for VLM-agent readers—is compressed into one sentence in Section 5.7 on E2E-v2.1 rather than E2E-Frozen (v6.3).
- Evidence Anchor: `table: Table 5 row "Delta: Holdout vs. TAB-Base (Dev ref.)" reporting "9.55× faster" and "84.8× / 56.4× fewer"`
- Evidence Anchor: `text: §5.7 "degraded 45.60% Geo-Refine to 43.60% (+19/-13 vs. Base, p = 0.3771) with naked boxes and 44.00% (+18/-11, p = 0.2649)"`
- Why it matters: Comparing latency across two different scene splits conflates room length/complexity differences with algorithmic speedup. Compressing the negative arbitration finding weakens the paper's balance between positive and negative evidence.
- Suggestion: Headline only the matched Dev-250 efficiency ratios (6.40x mean / 7.93x median, 81.7x calls, 53.6x input tokens), clearly flagging Holdout's 9.55x figure as cross-split reference only. Give the negative arbitration lesson its own short subsection or expanded discussion paragraph clarifying whether the failure stems from v2.1's 4.1:1 asymmetry or generalizes to v6.3 disagreements.
- Severity: Minor
- Confidence: 4/5 — straightforward reporting hygiene and editorial balance

### W6. Internal-report writing artifacts and minor factual/notational slips
- Problem: The manuscript leaks local repository paths, script names, environment flags, and iterative version labels directly into the scientific prose. It also contains a factual wording error in Section 5.1 (calling 210 and 40 Nr3D queries "scenes"), an awkward title phrase ("Pareto-Optimal Diagnosis"), and an undefined box-averaging parameterization in Section 4.3.
- Evidence Anchor: `text: §4.1 "Implemented in TAB-Agent/agent/tools/view_consensus.py and tab_cloud/e2e_harness_eval.py:"`
- Evidence Anchor: `text: §5.1 "210 scenes overlapping ScanRefer dev and 40 completely unseen scenes"`
- Evidence Anchor: `text: §4.3 "our global box B_e2e can optionally refine an active local agent box B_tab post hoc without modifying either upstream model:"`
- Why it matters: Exposing internal paths and codenames lowers polish for top-tier venues and risks anonymity violations during double-blind review. Calling 250 queries "210 scenes ... and 40 ... scenes" contradicts Table 6 and Section 5.6 (99 total scenes, 18 unseen).
- Suggestion: Remove local filenames, internal flags (TAB_THINKING, alt_fp_path), and iterative engineering codenames (v2.1/v4.3/v5.2/v6.3, M2) from main-text prose in favor of clean algorithmic descriptions and an anonymized artifact statement. Fix Section 5.1 to say "210 queries in scenes overlapping ScanRefer dev and 40 queries in 18 completely unseen scenes". Explicitly specify whether Equation (1) averages center-and-size coordinates or min/max corners. Revise the title to remove "Pareto-Optimal Diagnosis".
- Severity: Minor
- Confidence: 5/5 — directly verifiable from manuscript text

### W7. Dual-paradigm composition should be framed explicitly as an ensemble/refinement heuristic
- Problem: The optional Dual-Paradigm Geometric Refinement mode averages or switches between two complete upstream systems at ~651 s/q combined cost via fixed 0.30/0.50 IoU thresholds. While separated from standalone E2E-Frozen in Table 3, featuring +4.40pp to +5.60pp in the Abstract without stating whether 0.30/0.50 were fixed a priori or chosen on Dev-250 risks inviting skepticism about tuning.
- Evidence Anchor: `table: Table 3 row "TAB-Base + VC Geo-Refine (v6.3)" (46.80%, ~651.1 s/q, 68,977 calls / 104.94M in-tok)`
- Evidence Anchor: `text: §4.3 "our global box B_e2e can optionally refine an active local agent box B_tab post hoc without modifying either upstream model:"`
- Why it matters: Because Holdout-250 has no paired TAB-Base run, this high-compute refinement rule has only been evaluated on Dev-250. Presenting it too prominently can dilute the paper's cleaner standalone decoupling contribution.
- Suggestion: Disclose explicitly how the 0.30/0.50 thresholds were selected (fixed prior vs. tuned on Dev-250), clearly describe it as a post-hoc dual-system refinement upper bound, and keep the Abstract's primary emphasis on the Dual Bottleneck and standalone E2E-Frozen.
- Severity: Minor
- Confidence: 4/5 — standard claim-positioning judgment on ensemble heuristics

## Detailed Comments

### Title & Abstract
- The title is evocative and signals the core thesis well, but "Pareto-Optimal Diagnosis" is imprecise: a diagnosis is not Pareto-optimal, and optimality over the compute frontier is not established. Consider something tighter, such as "Decoupling Active Exploration and Global 3D Spatial Consensus: Diagnosing and Accelerating Zero-GT-Mesh 3D Visual Grounding".
- The Abstract is information-dense and transparently lists TAB-Official gaps, which is admirable. However, it must stop short of calling +1.20pp (p = 0.8043) "outperforming" without reporting the p-value right alongside it, should note the CI for +5.70pp on multiple, and should remove the overstatement "confirms zero overfitting" in favor of accurate Holdout-250 reporting that mentions the 26.47% fully unseen stratum. Also keep the Abstract centered on the matched 6.40x speedup rather than combining Holdout's cross-split ratio.

### Introduction
- The motivating question in Section 1 (line 17) is strong and immediately readable for both NLP and robotics audiences.
- Bullet 1 (Empirical Diagnosis) neatly anchors the story with concrete numbers. One subtle narrative clarification helps: note briefly in the Intro that the 32.7% GT-projection disambiguation test intentionally conditions on TAB-Base's hard failures (as Section 3.3 responsibly discloses), so readers do not think VLMs always perform at chance on single-view grounding.
- Contribution bullet 2 repeats "surpasses matched TAB-Base" without p = 0.8043, and bullet 4 claims "zero overfitting" on Nr3D (40 unseen queries) and Holdout-250 without nuance. Align all four contribution bullets with the actual statistical precision of Section 5.
- Consider trimming repository/implementation-detail tone in the intro/figure caption.

### Contribution & Venue Fit
- Scientific novelty vs. engineering speedup: The paper clears the bar of conceptual interest over a pure engineering speedup thanks to (i) the Dual Bottleneck audit, (ii) the orthogonal 2x2 Heading-Up BEV + metric table ablation, (iii) the clean error decomposition distinguishing frontend tightness from backend reasoning, and (iv) the negative arbitration result.
- What prevents it from feeling like a finished main-conference paradigm paper right now is primarily scope: one active baseline family, one VLM backbone for the proposed system, 7 references, and missing matched evaluation on Qwen3-VL-32B-Instruct.
- Fit for ACL/EMNLP Main: High conceptual appeal to the efficient multimodal agent and grounded language tracks, especially if the authors add a targeted linguistic error analysis (camera-relative prepositions, ordinal phrases, anchor-dependent descriptions) and broaden Related Work on spatial reasoning in VLMs.
- Fit for CoRL: Strong thematic alignment with RGB-D embodied perception, but reviewers will press harder on missing VLM-Grounder comparison, ScanNet axisAlignment / offline trajectory assumptions, and the gap between 59–88 s/q API latency (p95 166–224 s/q) and real-robot control.

### Discussion / Limitations & Conclusion
- Section 6 is unusually candid and well-organized, openly flagging backbone shift, coarse 24-frame extent tightness, unpaired Holdout/Nr3D baselines, and the quarantined Nr3D TAB-Base bug. Adding a short paragraph discussing broader deployment limits (dependence on axisAlignment / clean ScanNet poses, English-only utterances, cloud API cost/reproducibility, and the lack of an open-weight run yet) would strengthen readiness.
- Note that the negative VLM arbitration lesson currently lives inside Section 5.7 (Qualitative Visualization). Elevating it into a crisp "Negative Results & Design Lessons" subsection before Limitations would significantly improve editorial balance.
- Section 7 (Conclusion) mirrors the same calibration slippages noted in W1 ("outperforms", "zero overfitting") and should be tightened alongside the Abstract and Introduction.
- Double-check all minor numerical/text slips: Section 5.1 line 125 ("210 scenes ... 40 completely unseen scenes"), Section 4.1 code paths, Section 4.3 undefined box-averaging convention, and a clear anonymized code/prompt release commitment for double-blind review.

## Questions for Authors
1. Because running E2E-Frozen on local Qwen3-VL-32B-Instruct requires only ~900 calls (Section 6), what prevents completing that run before submission so TAB-Official can be compared directly on a matched backbone?
2. Were the Dual-Paradigm Geometric Refinement thresholds (0.30 / 0.50) selected a priori or tuned on Dev-250? If tuned, please clarify how you avoid overfitting them given there is no paired Holdout-250 TAB-Base baseline.
3. Does the +5.70pp gain on multiple queries hold up under a different VLM backbone or across higher frame budgets (e.g., k_frames = 36 or 48), and what is its exact paired McNemar p-value on Dev-250?
4. Have you tested whether the negative VLM arbitration result (Section 5.7) persists when arbitrating disagreements between TAB-Base and E2E-Frozen (v6.3), rather than the earlier v2.1 pipeline with its 4.1:1 asymmetry?
5. Between ACL/EMNLP Main and CoRL, which venue is the primary target for camera-ready? If ACL/EMNLP, can you add a linguistic/relational utterance breakdown; if CoRL, how would the Heading-Up pipeline degrade without curated ScanNet axisAlignment?
6. Will the frozen prompts, graph clustering implementation, and JSONL audit scripts be packaged in an anonymized repository for blind review?

## Criteria Check
- Protocol status: `criteria_binding_unavailable` (no verified venue-binding manifest was supplied; no manifest was invented).
- Qualitative alignment against standard ACL Main / EMNLP Main / CoRL review dimensions:
  - Originality / Conceptual Significance: Solid — decouples exploration from global spatial consensus with causal ablations and a compelling Dual Bottleneck audit, though limited by single-agent scope.
  - Claim Calibration / Soundness: Needs revision — Section 5 is commendably transparent, but Abstract, Introduction, Figure 3, and Conclusion overstate p = 0.8043 and "zero overfitting" claims, and the Qwen3-VL-32B-Instruct confound remains open.
  - Empirical Balance & Honesty: Strong — clear Pareto trade-offs, negative arbitration lesson, quarantined bug disclosure, and cross-split labels; would benefit from giving negative arbitration more prominence and checking v6.3.
  - Venue Fit & Literature Context: Below main-conference bar right now — 7 references is too sparse, VLM-Grounder lacks quantitative context, and neither NLP linguistic analysis nor CoRL deployment framing is fully developed.
  - Clarity & Presentation Readiness: Moderate — core argument is readable and figures are conceptually strong, but internal repo paths, env flags, engineering codenames, title phrasing, and the Section 5.1 "210 scenes" typo require cleanup before submission.
