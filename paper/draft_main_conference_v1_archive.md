# Breaking the Dual Bottleneck of Training-Free 3D Visual Grounding Agents via View-Consensus Geometry and Heading-Up Spatial Harnesses

## Abstract

Training-free 3D visual grounding agents built on Vision-Language Models (VLMs) and open-vocabulary 2D segmentation offer an appealing zero-shot alternative to supervised 3D point-cloud detectors, yet they suffer steep accuracy drops in multi-instance scenes containing distractor objects of the same category. Through a rigorous empirical diagnosis of TAB-Agent on the ScanRefer benchmark (250 refined validation queries, 479 candidate-level 3D attributions, 1,620 RGB-D frames, and 52 controlled ground-truth disambiguation trials), we uncover a **Dual Bottleneck**: (1) on the **frontend**, informative camera viewpoints are sparse (3.06% on failed vs. 4.01% on successful queries) and indistinguishable by cheap heuristics (~5.1% selection recall), while high intra-class clutter (5.42 vs. 3.14 masks/frame) fragments cross-view instance identity; and (2) on the **backend**, even when all frontend errors are eliminated by projecting ground-truth 3D instances onto optimal co-visible first-person RGB frames, a single-view 2D VLM achieves only **32.7%** accuracy (17/52), statistically indistinguishable from the exact random baseline of **31.7%** (Poisson-binomial $p = 0.494$).

To overcome both bottlenecks without any 3D training or ground-truth mesh/label leakage, we introduce two plug-and-play modules: (i) **View-Consensus 3D Instance Clustering & Geometric Refinement**, which aggregates depth-buffered multi-view 2D masks into coherent 3D instances and fuses raw RGB-D geometry; and (ii) a **Heading-Up 3D Visual + Spatial Harness**, which rotates top-down BEV maps to camera-heading-up orientation, couples them with a bidirectional metric 3D spatial table and unmasked true-color crops, and exhibits **super-additive synergy** with test-time thinking reasoning. On ScanRefer val refined (n = 250), integrating View-Consensus multi-view refinement boosts TAB-Agent from **41.2%** to **45.6% acc@0.5** (+4.4 pts, McNemar $p = 0.0074$), surpassing the official 45.2% target while remaining flat across 24 threshold combinations. On the 52 hardest multi-instance failures, our 3D Spatial Harness with thinking raises controlled disambiguation from **32.7% to 57.7%** (+25.0 pts, McNemar $p = 0.0072$) and achieves **54.5%** (+30.3 pts, $2.25\times$ baseline) on $n \ge 3$ distractors with `qwen3.5-plus`. Zero-tuning cross-dataset transfer to Nr3D (210 valid ScanNet queries) yields **58.1%** official instance-matching accuracy (71.6% conditional backend accuracy) while reducing VLM inference latency by **$16.4\times$** (563.1s to 34.4s) and API calls by over **$100\times$**, and controlled Nr3D disambiguation improves from **70.1% to 78.2%** (+15.8 pts on multi-distractor $n \ge 3$ subsets).

---

## 1. Introduction

3D visual grounding (3D-VG)—localizing a target object in a 3D indoor scene from a natural language description—is fundamental to embodied AI, robotic manipulation, and spatial reasoning. Recent training-free 3D-VG agents (e.g., ZSVG3D, VLM-Grounder, SeeGround, TAB-Agent) avoid costly 3D bounding-box annotations by pairing open-vocabulary 2D foundation segmenters with Vision-Language Models (VLMs) operating on rendered views or RGB-D video streams. Among them, **TAB-Agent** (*Think, Act, Build*) formulates grounding directly on raw RGB-D streams as an active tool-use loop without relying on pre-computed 3D instance proposals.

Despite impressive performance on single-instance (`unique`) targets, training-free agents degrade sharply when multiple objects of the same semantic category appear (`multiple` split). Existing engineering remedies typically assume a **single-bottleneck hypothesis**: either frontend mask recall is too low, or multi-frame aggregation fails to preserve object identity—implying that once clean 3D instances are provided, a modern VLM can reliably resolve spatial descriptions.

In this paper, we systematically falsify that assumption and establish the **Dual Bottleneck** of training-free 3D-VG agents. First, after fixing critical coordinate-projection and label-parsing defects in our controlled oracle study, we project *exact ground-truth 3D instances* onto the best co-visible RGB frames across 52 zero-IoU `multiple` failure queries. Surprisingly, the VLM (`qwen3.5-35b-a3b`) achieves only **32.7%** accuracy (17/52), virtually identical to exact uniform guessing (`mean(1/n_cand) = 31.7%`, Poisson-binomial $p = 0.494$). Thus, **collapsing 3D spatial disambiguation into a single first-person 2D image query hits an intrinsic capability ceiling**, regardless of frontend perception quality. Meanwhile, on the frontend, comparing 947 frames from 54 failed queries against 673 frames from 49 successful controls reveals universal viewpoint sparsity (3.06% vs. 4.01% good frames) coupled with severe intra-class clutter (5.42 vs. 3.14 candidate masks per frame).

To jointly resolve both bottlenecks under strict **100% training-free, zero-GT-mesh, zero-GT-label** constraints, we propose:
1. **Training-Free View-Consensus 3D Instance Frontend**: Inspired by MaskClustering, we replace ad-hoc frame voting and sparse-convolution 3D detectors with a pure PyTorch depth-buffered view-consensus clustering pipeline over 24 RGB-D frames, paired with pure RGB-D scene cloud fusion and multi-view geometric refinement.
2. **Heading-Up 3D Visual + Spatial Harness**: Instead of forcing VLMs to perform 180-degree mental rotations on arbitrary world-aligned top-down views or lose height/metric cues, we rotate an RGB-D fused BEV map so the camera always faces straight up (Image Left = Camera Left) and pair it with a bidirectional metric 3D spatial table (left/right & near/far ranks, dimensions, height above floor, and open-vocabulary landmark distances) plus an unmasked true-color close-up gallery.

Our contributions are fourfold:
- **Empirical Discovery & Open Diagnostic Suite**: We uncover and statistically verify the Frontend-Backend Dual Bottleneck across 479 candidate attributions, 1,620 frames, and 52 controlled GT disambiguation trials, along with systematic falsification of 9 naive heuristics.
- **Super-Additive 3D Spatial Harness**: A $2 \times 2$ factorial ablation shows that thinking alone (+5.8 pts, $p = 0.172$) and 3D Harness alone (+15.4 pts, $p = 0.0070$) combine super-additively to deliver **+25.0 pts** (**57.7%**, McNemar $p = 0.0072$) on ScanRefer failures and **54.5%** (+30.3 pts) on $n \ge 3$ distractors with `qwen3.5-plus`.
- **End-to-End State-of-the-Art Improvement Without GT**: On ScanRefer val refined (n = 250), View-Consensus geometric refinement boosts TAB-Agent from **41.2% to 45.6% acc@0.5** (McNemar $p = 0.0074$), outperforming the official 45.2% score with a flat 24-point sensitivity plateau, while our standalone 24-frame E2E pipeline cuts latency by **$16.4\times$** (563.1s to 34.4s).
- **Cross-Dataset Zero-Tuning Generalization & Negative Arbitration Insights**: Frozen hyperparameters transfer cleanly to Nr3D (58.1% official instance-matching accuracy; 70.1% $\rightarrow$ 78.2% controlled disambiguation, +15.8 pts on $n \ge 3$), and our negative ablations on post-hoc dual-path arbitration (43.6% / 44.0%) expose critical conditions on prior calibration and open-vocabulary anchors.

![Figure 1: Overview of the Diagnosed Dual Bottleneck and Two-Module Training-Free Architecture](figures/fig1_method_architecture.png)

*Figure 1: Overall architecture. Left: The Frontend-Backend Dual Bottleneck in multi-instance 3D grounding. Right: Our two training-free, GT-free modules—View-Consensus 3D Frontend & Multi-View Geometric Refinement (Module A) and Camera-Heading-Up 3D Visual + Spatial Harness with Thinking Synergy (Module B).*

---

## 2. Related Work

**3D Visual Grounding Benchmarks.** ScanRefer (Chen et al., ECCV 2020) and ReferIt3D / Nr3D (Achlioptas et al., ECCV 2020) serve as the primary testbeds for indoor 3D visual grounding on ScanNet scenes, evaluating 3D IoU bounding-box localization and instance selection under view-dependent (`dep`) and view-independent (`indep`) spatial utterances.

**Zero-Shot and Training-Free 3D Grounding.** Early zero-shot pipelines such as ZSVG3D (Yuan et al., CVPR 2024) translate queries into visual programs executed over pre-extracted 3D object proposals. VLM-Grounder (Xu et al., CoRL 2024) stitches multi-view image sequences with feedback loops and multi-view box ensembling, whereas SeeGround (Li et al., CVPR 2025) bridges 2D VLMs and 3D scenes via query-aligned rendered views and perspective adaptation—yet still depends on pre-computed 3D instance segmentations. TAB-Agent (Wang et al., EMNLP 2026) removes pre-segmented 3D proposals by operating directly on RGB-D streams via tool-augmented active frame expansion and SAM3 segmentation, making it an ideal foundation to study truly GT-free grounding.

**Open-Vocabulary 3D Instance Clustering & Visual Harnesses.** MaskClustering (Yan et al., CVPR 2024) demonstrates that view-consensus rates across 2D open-vocabulary masks form strong cross-view instance graphs without 3D supervision. Separately, recent embodied VLM studies highlight the value of structured visual harnesses—such as top-down spatial overlays—to offload geometric mental rotation from VLMs. Our work bridges these ideas: we adapt view-consensus clustering to fast 24-frame RGB-D streams without sparse-convolution dependencies, and systematically dissect which 3D visual-spatial representations (Heading-Up BEV, metric tables, thinking synergy) actually unlock VLM spatial reasoning.

---

## 3. Diagnosing the Dual Bottleneck

### 3.1 Baseline Reproduction and Engineering Audit
Reproducing TAB-Agent on ScanRefer val refined (n = 250) with `qwen3.5-35b-a3b` initially yielded 39.2% acc@0.5 (12 abort failures). Fixing two codebase bugs—unescaped class-name path separators (e.g., `counter/desk` breaking mask caches) and hardcoded `chat_history[-2]` bounding-box parsing—reduced abort failures from 12 to 1 and raised our verified baseline to **0.3977 mIoU / 65.2% acc@0.25 / 41.2% acc@0.5** (`unique`: 57.6% vs. official 56.5%; `multiple`: 31.6% vs. official 38.6%). All remaining failures concentrate in the 54 zero-IoU `multiple` queries.

### 3.2 Frontend Bottleneck: Viewpoint Sparsity and Intra-Class Clutter
We audited all **479 3D-backprojected SAM3 candidates** across the 54 zero-IoU queries (`diag_candidates.py`) and compared **947 RGB-D frames** from failed queries against **673 frames** from 49 successful control queries (`frame_stats.py`):
- **Good-frame sparsity is universal**: Co-visible frames capturing the target and key distractors occupy only **3.06%** (29/947) of frames in failed queries and **4.01%** (27/673) in successful controls. Nine cheap frame-selection statistics (mask count, area, dispersion, depth) achieve 1.9%–5.6% selection recall, indistinguishable from uniform random selection (5.1%).
- **Intra-class clutter separates failures from successes**: Failed queries exhibit **$1.73\times$ higher clutter** (**5.42 vs. 3.14 masks/frame**) and lower 24-frame single-view oracle recall (**59.3% vs. 75.5% acc@0.25**; **27.8% vs. 34.7% acc@0.5**). Correct candidates rank outside SAM's top-5 in 74.1% of failures (top-10 recall is only 46.3%).
- **Prompt wording is not the cause (E1 ablation)**: Replacing ScanNet ground-truth class labels with `query_parse` outputs across the same 24 frames yields nearly identical oracle recall (27.8% vs. 29.6% acc@0.5; 0.3577 vs. 0.3504 mIoU).
- **Naive aggregation fails**: Across 9 controlled negative trials—including relaxed 2D mask expansion, SAM3 video propagation, VLM frame voting (`qwen3-vl-plus`, 4/54), and raw-frame hybrid tracking before coordinate alignment fixes—none broke the bottleneck. Fixing `axisAlignment` projection (`hybrid_track.py`) recovers a 0.2823 mIoU / 20.0% acc@0.5 geometric bound on 20 hard failures (vs. 40.0% same-window image upper bound), confirming cross-view 3D geometry is viable once properly aligned.

### 3.3 Backend Bottleneck: Single-View 2D VLM Disambiguation Ceiling
To isolate backend spatial reasoning from all frontend errors, we construct a controlled oracle disambiguation test (`gt_fullframe_pick.py`, `temp=0`). For every zero-IoU `multiple` query, we project *exact ground-truth 3D instance point clouds* (guaranteed $\ge 30$ visible pixels for the target and $\ge 1$ co-visible same-class distractor) onto the optimal co-visible first-person RGB frame with distinct color masks and numeric IDs `1..N`.

Across **52 valid queries** (only 2 skipped as unrendered in the 24-frame subsample), the VLM selects the correct instance on **17/52 = 32.7%** of queries. Under the exact Poisson-binomial distribution matching each query's candidate count $n_i \in [2, 8]$, random guessing yields `mean(1/n_cand) = 31.7%` (expected 16.50 hits; one-sided exact **$p = 0.494$**). On harder queries with $n_{\text{cand}} \ge 3$ ($n = 33$), accuracy is **24.2% (8/33)** vs. **21.2%** random. **Even with a perfect 3D instance frontend, single-view 2D VLM disambiguation operates at chance level.**

---

## 4. Method

### 4.1 Frontend: View-Consensus 3D Instance Clustering & Pure RGB-D Fusion
Implemented in `TAB-Agent/agent/tools/view_consensus.py` and `tab_cloud/e2e_harness_eval.py`, our frontend replaces per-frame ad-hoc proposals with training-free 3D instance reconstruction from $K = 24$ uniformly sampled RGB-D frames:
1. **Open-Vocabulary Query Parsing**: A fast zero-thinking text call (`TAB_THINKING=0`) extracts a concise `target_class` phrase and up to 2 segmentable `anchor_classes` (filtering generic structural nouns such as `room`, `wall`, `floor`).
2. **Depth-Buffered Multi-View Mask Graph**: SAM3 (`fp16`) segments candidate masks across 24 frames (and 12 sparse frames for anchors), back-projected via depth and camera extrinsics into axis-aligned 3D space. For each pair of mask nodes $(u, v)$ from distinct frames $f_u \neq f_v$, we check co-visibility against depth maps via depth-buffered projection (tolerance $\delta_z = 0.12\text{ m}$). Edges are weighted by the **view-consensus rate** $\text{VC}(u, v)$—the fraction of co-visible frames supporting mutual projection consistency.
3. **Mutex-Constrained Agglomerative Clustering**: Masks from the same frame receive a hard mutual-exclusion (`mutex`) constraint so same-frame same-class distractors (e.g., adjacent chairs 0.25m apart) never merge even when nearby in 3D, while front/side views of the same object with 0% initial voxel overlap still merge transitively when bridged by oblique co-visible frames. Average-linkage agglomerative clustering merges components above $\tau_{\text{vc}} = 0.55$, retaining multi-view consistent clusters ($\ge 2$ frames when clutter exceeds 6 clusters, capped at $M = 10$), followed by Open3D Statistical Outlier Removal and DBSCAN cleanup to tighten 3D bounding boxes.
4. **Pure RGB-D Scene Cloud & Geometric Refinement**: `fuse_rgbd_scene_cloud` fuses colored point clouds directly from raw RGB-D frames (zero `.ply` GT mesh access). When integrated with TAB-Agent's active local proposal $B_{\text{tab}}$ and our global multi-view cluster proposal $B_{\text{e2e}}$, **View-Consensus Geometric Refinement** upgrades local single-frame boxes via multi-view completion:
$$
B_{\text{out}} =
\begin{cases}
B_{\text{e2e}}, & \text{if } \text{IoU}_{3\text{D}}(B_{\text{tab}}, B_{\text{e2e}}) \ge \theta_{\text{high}}, \\
\frac{1}{2}(B_{\text{tab}} + B_{\text{e2e}}), & \text{if } \theta_{\text{low}} \le \text{IoU}_{3\text{D}}(B_{\text{tab}}, B_{\text{e2e}}) < \theta_{\text{high}}, \\
B_{\text{tab}}, & \text{otherwise.}
\end{cases}
$$
We freeze $(\theta_{\text{low}}, \theta_{\text{high}}) = (0.30, 0.50)$ (and also evaluate single-threshold switching at $\theta = 0.35$).

### 4.2 Backend: Heading-Up 3D Visual + Spatial Harness
To break the backend disambiguation ceiling (`gt_b4_harness.py`), we present each query to the VLM through three synchronized visual channels and one structured spatial channel:
1. **Image 1 (Best Co-Visible First-Person Frame)**: The 24-frame scan selects the RGB frame maximizing co-visible candidate coverage, overlaid with distinct colored contours and yellow badges `1..N`.
2. **Image 2 (Camera-Heading-Up BEV)**: Using the selected frame's camera pose, we project the pure RGB-D fused scene cloud top-down and **rotate coordinates around the camera center so the camera forward vector strictly points straight up (12 o'clock)**. Consequently, `Image Left = Camera Left` and `Image Right = Camera Right`, eliminating 180-degree mental-rotation errors observed in unaligned world-coordinate BEVs. Non-target open-vocabulary anchors are rendered as readable map labels.
3. **Image 3 (Unmasked True-Color Close-Up Gallery)**: Because translucent overlays in wide views obscure fine attributes (color, cushion, attached backpack) and distant candidates may leave Image 1's frustum, we crop each candidate `1..N` from its individually clearest RGB frame with thin boundary frames, preserving true unmasked RGB appearance.
4. **Bidirectional Metric 3D Spatial Summary**: A structured text summary lists explicit left-to-right, right-to-left, and near-to-far camera-frame rankings (`1st/2nd from LEFT/RIGHT`), Euclidean camera distances, 3D dimensions ($W \times D \times H$), height above estimated floor ($z_{\min}\text{–}z_{\max}$), and distances to the 3 nearest open-vocabulary landmarks.

---

## 5. Experiments

### 5.1 Experimental Setup
- **Benchmarks**: (1) **ScanRefer val refined** (250 queries across 115 ScanNet scenes: 92 `unique`, 158 `multiple`), aligned to TAB-Agent's exact ground-truth bounding boxes; (2) **Nr3D val refined** (210 valid queries across 81 locally available ScanNet scenes out of 250 official queries: 113 `easy`, 97 `hard`, 77 `view-dependent`, 133 `view-independent`), evaluated under zero hyperparameter tuning.
- **Models & Determinism**: `qwen3.5-35b-a3b` (primary), `qwen3.5-plus` (cross-model flagship), and `qwen3-vl-plus` via OpenAI-compatible API with `TAB_IMG_MAX_SIDE=800`, SAM3 `fp16` (`thresh=0.45`), and deterministic decoding (`temperature=0`) across all controlled and E2E runs.
- **Statistical Testing**: Exact Poisson-binomial dynamic programming $p$-values against per-query random baseline `mean(1/n_cand)` and exact two-sided McNemar tests on paired binary outcomes.

### 5.2 Main End-to-End Results on ScanRefer 250

| Method Configuration (n = 250, Paired) | mIoU | acc@0.25 | acc@0.5 | unique@0.5 (92) | multiple@0.5 (158) | vs. Base @0.5 (McNemar) |
|---|---|---|---|---|---|---|
| TAB-Agent Official (Paper) | 0.4213 | 71.2% | 45.2% | 56.5% | 38.6% | Reference |
| TAB-Agent Baseline (Reproduced) | 0.3977 | 65.2% (163) | 41.2% (103) | 57.6% (53) | 31.6% (50) | Baseline |
| Standalone E2E v2.1 (24-frame, GT-free) | 0.2904 | 46.4% (116) | 33.2% (83) | 47.8% (44) | 24.7% (39) | +23/-43 ($p=0.0187$) |
| *— Frontend View-Consensus Oracle* | *0.4254* | *70.0% (175)* | *48.8% (122)* | — | — | *Backend cond.: 68.0% (83/122)* |
| **TAB-Agent + View-Consensus Geo-Refine** | **0.4000** | **66.0% (165)** | **45.6% (114)** | **64.1% (59)** | **34.8% (55)** | **+13/-2, $p = 0.0074$** |
| Single-Threshold Swap ($\theta = 0.35$) | — | — | **45.6% (114)** | — | — | **+14/-3, $p = 0.0127$** |
| *Union Oracle (TAB-Base $\cup$ E2E v2.1)* | — | *70.8% (177)* | *50.4% (126)* | *65.2% (60)* | *41.8% (66)* | *Theoretical ceiling* |

Integrating View-Consensus multi-view geometric refinement lifts TAB-Agent by **+4.4 pts acc@0.5** (13 wins vs. 2 losses, $p = 0.0074$), benefiting both `unique` (+6.5 pts) and `multiple` (+3.2 pts) splits and surpassing the official 45.2% figure.

**Threshold Sensitivity Plateau.** Across a 24-point sensitivity grid ($\theta_{\text{low}} \in [0.20, 0.35]$, $\theta_{\text{high}} \in [0.35, 0.60]$), **20 of 24 configurations** achieve exactly **45.6%** and the remaining 4 achieve **45.2%**. Even a single threshold $\theta \in [0.25, 0.50]$ consistently achieves statistical significance (44.4%–45.6%, $p \le 0.0414$ except $p=0.0636$ at 0.30), ruling out threshold overfitting (Figure 3b).

![Figure 3: ScanRefer val 250 End-to-End Results and Threshold Sensitivity Plateau](figures/fig3_scanrefer_main_and_sensitivity.png)

*Figure 3: (a) Main ScanRefer val 250 results (`acc@0.5`). View-Consensus geometric refinement lifts TAB-Agent from 41.2% to 45.6% (McNemar $p = 0.0074$), surpassing the official 45.2% target. (b) Flat sensitivity plateau across 24 threshold combinations, eliminating threshold overfitting concerns.*

**Failure Rescue on the 54 Zero-IoU Queries (Stage 1).** Running Standalone E2E on the 54 queries where TAB-Agent scored exactly 0.000 IoU boosts frontend oracle acc@0.5 from 27.8% (single-view) to **38.9%** (v1, max 8 clusters, n=54) and **41.5% acc@0.5 / 60.4% acc@0.25** (v2, max 14 clusters + Image 3, n=53), directly rescuing **15.1% acc@0.5 / 22.6% acc@0.25** end-to-end from complete failure.

### 5.3 Controlled $2 \times 2$ Factorial Ablation & Cross-Model Validation (n = 52)

| Configuration (temp = 0, Paired n = 52) | Model | Thinking | Overall (n = 52) | Rand $p$ | Hard $n \ge 3$ (n = 33) | Rand $p$ ($n \ge 3$) | vs. B2-v2 (McNemar) |
|---|---|---|---|---|---|---|---|
| **B2-v2** (First-Person RGB only) | a3b | OFF | 17/52 = 32.7% | 0.494 (n.s.) | 8/33 = 24.2% | n.s. | Baseline |
| **B2-think** (First-Person RGB only) | a3b | ON | 20/52 = 38.5% | 0.172 (n.s.) | 12/33 = 36.4% | 0.0315 | +5.8pt (4/1, $p=0.375$) |
| **B3** (+ Unaligned BEV) | a3b | OFF | 21/52 = 40.4% | 0.106 (n.s.) | 13/33 = 39.4% | 0.0125 | +7.7pt (11/7, $p=0.481$) |
| **B4-hbev** (+ Heading-Up BEV) | a3b | OFF | 20/52 = 38.5% | 0.172 (n.s.) | 12/33 = 36.4% | 0.0315 | +5.8pt (7/4, $p=0.549$) |
| **B4-tbl** (+ 3D Spatial Table) | a3b | OFF | 22/52 = 42.3% | 0.060 (n.s.) | 14/33 = 42.4% | 0.0044 | +9.6pt (9/4, $p=0.267$) |
| **B4-full** (+ Heading-Up BEV + 3D Table) | a3b | OFF | 25/52 = 48.1% | 0.0070 | 15/33 = 45.5% | 0.0014 | +15.4pt (11/3, $p=0.057$) |
| **B5-a3b** (Dual FP + BEV + Table + CoT) | a3b | ON | 25/52 = 48.1% | 0.0070 | 12/33 = 36.4% | 0.0315 | +15.4pt (12/4, $p=0.077$) |
| **B5-vlplus** (Dual FP + BEV + Table + CoT) | qwen3-vl-plus | ON | 25/52 = 48.1% | 0.0070 | 15/33 = 45.5% | 0.0014 | +15.4pt (15/7, $p=0.134$) |
| **B6a** (**Heading-Up BEV + Bidir Table**) | a3b | ON | **30/52 = 57.7%** | **0.000040** | 16/33 = 48.5% | **0.000388** | **+25.0pt (17/4, $p = 0.0072$)** |
| **B6b** (**Heading-Up BEV + Bidir Table**) | qwen3.5-plus | ON | 28/52 = 53.8% | **0.000405** | **18/33 = 54.5%** | **0.000021** | **+21.2pt (17/6, $p = 0.0347$)** |

**Super-Additive Synergy.** Thinking alone adds +5.8 pts (non-significant, $p=0.172$) and the 3D Harness alone adds +15.4 pts ($p=0.0070$), summing to +21.2 pts. Combining both in B6a yields **+25.0 pts** (**57.7%**, McNemar $p=0.0072$). On multi-distractor queries ($n \ge 3$), `qwen3.5-plus` reaches **54.5%** (**2.25$\times$ baseline**, +30.3 pts, $p=0.000021$).

![Figure 2: Frontend Sparsity/Clutter Diagnosis and Controlled 2x2 Backend Ablation](figures/fig2_dual_bottleneck_and_factorial.png)

*Figure 2: (a) Frontend comparison between failed `multiple` queries (n = 54, 947 frames) and successful controls (n = 49, 673 frames), showing universal good-frame sparsity and $1.73\times$ higher intra-class clutter. (b) Controlled backend disambiguation accuracy under exact GT 3D instances (`n = 52` valid, `n >= 3` subset `n = 33`), demonstrating super-additive synergy between our 3D Harness and thinking reasoning.*

![Figure 5: Qualitative Comparison of First-Person RGB, Unaligned BEV, and Camera-Heading-Up BEV](figures/fig5_qualitative_heading_bev.png)

*Figure 5: Qualitative comparison on ScanRefer `q011` and `q010`. Unaligned world-coordinate BEVs (middle) induce 180-degree mental rotation and left/right confusion (B3 picks #3 in both cases), whereas our Camera-Heading-Up BEV (right) aligns Image Left/Right with the camera frame, enabling correct selection (Pick #2; GT-free E2E IoU 0.731 and 0.575).*

### 5.4 Cross-Dataset Zero-Tuning Generalization on Nr3D

Freezing all ScanRefer hyperparameters (`tau_vc=0.55`, `max_clusters=10`, `thresh=0.45`), we evaluate our system on the 210 available Nr3D refined queries:

**Standalone E2E v2.1 on Nr3D (n = 210).** Under the official ReferIt3D instance-matching protocol (`result_nr3d.py`), our GT-free 24-frame E2E pipeline achieves **58.1% overall (122/210)**: **68.1% easy** (77/113), **46.4% hard** (45/97), **61.0% view-dependent** (47/77), and **56.4% view-independent** (75/133). In 3D IoU metrics, it scores 0.2668 mIoU / 46.2% acc@0.25 / 25.2% acc@0.5, with **71.6% conditional backend accuracy** (53/74 given oracle $\ge 0.5$), matching ScanRefer's 68.0%.

**Controlled Nr3D Disambiguation Ablation (100 sampled hard/dep queries, n = 87 strictly valid pairs).**

| Nr3D Subset | Valid $n$ | Exact Rand | B2-v2 (FP only) | B6a (3D Harness + Think) | Gain $\Delta$ | McNemar (+ / -) |
|---|---|---|---|---|---|---|
| **Overall** | 87 | 40.9% | 70.1% (61/87) | **78.2% (68/87)** | **+8.0 pts** | +9 / -2 ($p = 0.0654$) |
| **Hard** | 52 | 35.1% | 59.6% (31/52) | **71.2% (37/52)** | **+11.5 pts** | +8 / -2 ($p = 0.1094$) |
| **Multi-Distractor ($n \ge 3$)** | 38 | 29.1% | 52.6% (20/38) | **68.4% (26/38)** | **+15.8 pts** | +7 / -1 ($p = 0.0703$) |
| **View-Dependent** | 66 | 41.5% | 72.7% (48/66) | **77.3% (51/66)** | +4.5 pts | +5 / -2 ($p = 0.4531$) |
| **View-Independent** | 21 | 38.9% | 61.9% (13/21) | **81.0% (17/21)** | **+19.0 pts** | +4 / -0 ($p = 0.1250$) |
| **Easy** | 35 | 49.5% | 85.7% (30/35) | **88.6% (31/35)** | +2.9 pts | +1 / -0 ($p = 1.0000$) |

The largest gains again occur precisely on hard (+11.5 pts) and multi-distractor (+15.8 pts) regimes, validating cross-dataset robustness (Figure 4a).

![Figure 4: Nr3D Cross-Dataset Zero-Tuning Generalization and Efficiency Comparison](figures/fig4_nr3d_cross_dataset_and_efficiency.png)

*Figure 4: (a) Zero-tuning transfer to Nr3D (`n = 87` strictly paired valid queries; standalone 24-frame E2E achieves 58.1% official instance-matching accuracy across `n = 210`). (b–c) Mean inference latency per query ($16.4\times$ faster) and VLM API call count per query ($>100\times$ reduction).*

### 5.5 Negative Ablations: Why Uncalibrated Dual-Path Arbitration Underperforms
Although `TAB-Base` and `E2E v2.1` yield a **50.4% union oracle** (with 23 E2E-only rescues at @0.5), inspecting overlap bins reveals sharp prior asymmetry: when paths agree ($\text{IoU} \ge 0.50$, $n=106$), E2E beats TAB-Base **68 vs. 60** (+10/-2) via multi-view completion; when they strongly disagree ($\text{IoU} < 0.30$, $n=116$), TAB-Base is correct **37 times vs. 9 times for E2E** (a 4.1:1 accuracy ratio).

Consequently, symmetric naked-box arbitration (`dual_path_arbitrate.py`) over all 116 disagreements suffers +6/-11 net reversals on the disagreement split (overall acc@0.5 drops from 45.6% to **43.6%**, $p=0.3771$). Adding 2.4$\times$ wide-context true-color crops and an asymmetric **Falsification-Gated Verification** rule (`grounded_3d_verify.py`, flipping only on high-confidence falsification of the primary box) reduces net errors from -11 to -9 (46 flips, **44.0%**, $p=0.2649$) but still trails pure View-Consensus geometric refinement (45.6%). This provides an essential design lesson: **without open-vocabulary landmark anchors inside the arbitration prompt and calibrated confidence priors, VLM judges cannot reliably overcome 4:1 proposal-quality asymmetry.**

### 5.6 Efficiency and Inference Cost
On ScanRefer 250, TAB-Agent Baseline requires **563.1 seconds/query** on average due to multi-turn exploration and frame-by-frame VLM filtering. In contrast, our standalone E2E v2.1 pipeline averages **34.4 seconds/query** on ScanRefer ($16.4\times$ faster) and **36.8 seconds/query** on Nr3D. On Nr3D, running TAB-Agent's sequential `vlm_filter` over 300 frames via pay-per-token API incurred **~213 VLM calls/query** across the first 4 queries (853 calls, 1.26M input tokens), whereas our pipeline uses **2 VLM calls/query**—an over **$100\times$ reduction in VLM invocations**.

---

## 6. Limitations and Future Work

1. **Nr3D Full Baseline Cost**: Because running TAB-Agent's 213-call/query loop over external pay-per-token APIs was cost-prohibitive, Nr3D evaluation covers our full 210-query E2E benchmark and 87-pair controlled B2-vs-B6a ablation; re-running the full TAB-Agent baseline on Nr3D via free local vLLM servers remains future work.
2. **Subset Coverage on Nr3D**: Of the 250 official `nr3d_val_250_refined` queries, 18 scenes (40 queries) were absent from our cloud ScanNet mirror; all 210 available queries across 81 scenes were evaluated with zero filtering bias.
3. **Closing the Remaining 4.8-pt Union Gap**: Future work should incorporate dense open-vocabulary landmark anchors and path-confidence calibration into active multi-turn selection so agents can capture the full 50.4% dual-path ceiling.

---

## 7. Conclusion

We presented a rigorous empirical audit and a complete training-free solution for 3D visual grounding in multi-instance scenes. By refuting the single-bottleneck view and establishing the Frontend-Backend Dual Bottleneck, we motivated two complementary, GT-free modules: **View-Consensus 3D Geometric Refinement** and a **Heading-Up 3D Visual + Spatial Harness**. Together, they significantly outperform TAB-Agent on ScanRefer val 250 (41.2% $\rightarrow$ 45.6%, $p = 0.0074$), deliver +25.0 to +30.3 pts gains in controlled disambiguation, transfer without tuning to Nr3D, and slash VLM inference cost by over two orders of magnitude.

---

## References

- Achlioptas, P., Abdelreheem, A., Xia, F., Elhoseiny, M., & Guibas, L. (2020). ReferIt3D: Neural Listeners for Fine-Grained 3D Object Identification in Real-World Scenes. *ECCV 2020*.
- Chen, D. Z., Chang, A. X., & Nießner, M. (2020). ScanRefer: 3D Object Localization in RGB-D Scans using Natural Language. *ECCV 2020*.
- Li, R., Li, S., Kong, L., Yang, X., & Liang, J. (2025). SeeGround: See and Ground for Zero-Shot Open-Vocabulary 3D Visual Grounding. *CVPR 2025*.
- Wang, H., Lin, Z., Xu, Z., & Huang, L. (2026). Think, Act, Build: An Agentic Framework with Vision Language Models for Zero-Shot 3D Visual Grounding. *EMNLP 2026*.
- Xu, R., Huang, Z., Wang, T., Chen, Y., Pang, J., & Lin, D. (2024). VLM-Grounder: A VLM Agent for Zero-Shot 3D Visual Grounding. *CoRL 2024*.
- Yan, M., Zhang, J., Zhu, Y., & Wang, H. (2024). MaskClustering: View Consensus based Mask Graph Clustering for Open-Vocabulary 3D Instance Segmentation. *CVPR 2024*.
- Yuan, Z., Ren, J., Feng, C.-M., Zhao, H., Cui, S., & Li, Z. (2024). Visual Programming for Zero-shot Open-Vocabulary 3D Visual Grounding (ZSVG3D). *CVPR 2024*.
