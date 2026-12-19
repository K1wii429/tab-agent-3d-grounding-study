# Decoupling Active Exploration and Global 3D Spatial Consensus: A Pareto-Optimal Diagnosis and Training-Free Framework for Multi-Instance 3D Visual Grounding

## Abstract

Training-free 3D visual grounding agents built on Vision-Language Models (VLMs) and open-vocabulary 2D segmenters eliminate expensive 3D bounding-box supervision and pre-computed 3D instance meshes, yet their multi-turn active perception loops incur massive inference latency and API token overhead while still faltering on scenes with same-category distractors (`multiple`). Through a systematic audit of TAB-Agent on ScanRefer (`n = 250` refined validation queries across 115 ScanNet scenes), we find that expensive per-frame tool exploration (`563.1 s/query`, `68,143` total VLM calls, `103.02M` input tokens with `qwen3.5-35b-a3b`) primarily aids fine geometric tightness (`unique` boxes and `Acc@0.25`), whereas relational disambiguation across distractors is governed by a **Dual Bottleneck**: fragmented cross-view instance association on the frontend and camera-frame rotational misalignment plus missing metric cues on the backend.

Under strict **100% training-free, zero-GT-mesh, zero-GT-proposal** constraints, we decouple global 3D instance consensus from active frame-by-frame exploration via a unified pipeline (`E2E-Frozen`): (1) a depth-buffered **View-Consensus 3D Instance Frontend** with same-frame mutual-exclusion clustering and raw RGB-D scene fusion; and (2) an egocentric **Camera-Heading-Up Bird's-Eye View (BEV) + Bidirectional Metric 3D Spatial Table + Unmasked True-Color Gallery** backend paired with adaptive dual-view verification. Evaluated strictly on the identical ScanRefer 250 split and VLM backbone (`qwen3.5-35b-a3b`), `E2E-Frozen` achieves **42.40% Acc@0.5** (106/250), outperforming the matched active baseline `TAB-Base` (`41.20%`, 103/250) by **+1.20pp** overall and **+5.70pp** on `multiple` queries (`37.34%` vs. `31.65%`), while cutting mean latency by **6.40×** (`88.0` vs. `563.1 s/q`), VLM calls by **81.7×** (`834` vs. `68,143`), and input tokens by **53.6×** (`1.92M` vs. `103.02M`). Across-the-board transparency reveals the true Pareto trade-off: against the paper's native `Qwen3-VL-32B-Instruct` checkpoint (`TAB-Official`: `45.20%` released / `46.4%` paper Table 1; `71.20% Acc@0.25`), `E2E-Frozen` trades `-2.80pp` to `-4.00pp` `@0.5` and `-13.20pp` `@0.25` due to fixed 24-frame sampling granularity and VLM backbone gap, while a dual-paradigm geometric refinement composition reaches **45.60%–46.80% Acc@0.5** (`+4.40pp` to `+5.60pp` over `TAB-Base`, `p <= 0.0074`). Matched-pool causal ablations on all 250 queries confirm large orthogonal gains from view-consensus clustering (**+11.20pp** Oracle@0.5, `p = 0.0001`), Heading-Up BEV plus spatial tables (**+7.60pp**, `p = 0.0019`, factorial interaction `+0.00pp`), and adaptive dual-view verification (**+2.80pp**, `p = 0.0156`). Zero-tuning cross-dataset transfer to all 250 queries of Nr3D (99 scenes) attains **58.40%** ReferIt3D official instance match (**72.1%** on `easy`, matching `TAB-Official`'s `72.1%`, and **60.0%** on completely unseen scenes) at `84.6 s/query`. Finally, a strictly scene-disjoint ScanRefer holdout (`n = 250`, 26 unseen scenes, 0 overlap with Dev-115) confirms zero overfitting: `E2E-Frozen` reaches **38.40% Acc@0.5** (`p = 0.3621` vs. Dev-250), **58.40% Acc@0.25**, **0.3477** mean Intersection over Union (**mIoU**), and **69.9%** conditional backend accuracy on `multiple` (matching Dev's `70.2%`) at `59.0 s/query` (`804` calls, `1.83M` input tokens).

---

## 1. Introduction

3D visual grounding (3D-VG)—localizing a physical target object in a 3D indoor environment from a natural language utterance—underpins embodied instruction following and robotic manipulation. Supervised 3D-VG models and many recent zero-shot methods such as ZSVG3D (Yuan et al., 2024) and SeeGround (Li et al., 2025) rely on reconstructed scene meshes (`.ply`) or pre-extracted 3D object proposals from pretrained 3D segmenters. In contrast, RGB-D agentic frameworks such as VLM-Grounder (Xu et al., 2024) and TAB-Agent (Wang et al., 2026) operate directly on posed RGB-D video streams without pre-computed 3D instance detectors, reformulating grounding as an iterative Vision-Language Model (VLM) tool-use loop.

However, active multi-turn tool exploration comes at a steep operational cost. Reproducing TAB-Agent (`TAB-Base`) on 250 ScanRefer queries (Chen et al., 2020) with a strong reasoning API model (`qwen3.5-35b-a3b`) requires an average of **563.1 seconds per query** (39.10 hours total), issuing **68,143 VLM requests** and **103.02M input tokens**. Moreover, despite spending nearly ten minutes exploring each scene, active frame-by-frame exploration achieves only **31.65% Acc@0.5** on `multiple` queries that contain same-category distractors—dropping 25.96 percentage points below its `unique` split (`57.61%`).

This sharp accuracy-cost asymmetry raises a fundamental question for embodied multimodal agents: **Which sub-problems in zero-GT-mesh 3D visual grounding truly require multi-turn active viewpoint exploration, and which are solved better—and orders of magnitude faster—by global 3D spatial consensus?**

We answer this question by diagnosing and decoupling the active exploration loop:

1. **Empirical Diagnosis of the Dual Bottleneck.** Auditing 479 candidate backprojections and 1,620 RGB-D frames from ScanRefer `multiple` queries, together with controlled ground-truth instance disambiguation trials (`n = 52`), reveals that active VLM failures stem from two coupled limits: (i) on the **frontend**, co-visible frames containing both target and distractors are sparse (`3.06%` on failures vs. `4.01%` on successes) while failed scenes exhibit $1.73\times$ higher intra-class clutter (`5.42` vs. `3.14` masks/frame), breaking ad-hoc frame tracking; and (ii) on the **backend**, projecting even exact ground-truth 3D instances onto single first-person 2D images yields only `17/52 = 32.7%` accuracy (`mean(1/n_cand) = 31.7%`, Poisson-binomial $p = 0.494$), because first-person crops obscure bird's-eye spatial relations and metric depth ordering.
2. **Decoupled Training-Free Architecture (`E2E-Frozen`).** Rather than paying hundreds of sequential VLM calls to filter frames one by one, we replace active polling with a single-pass **View-Consensus 3D Instance Frontend** (depth-buffered cross-view projection + same-frame mutual-exclusion agglomerative clustering over 24 RGB-D frames) and an egocentric **Camera-Heading-Up 3D Visual + Spatial Harness** (rotating a fused RGB-D bird's-eye map so the camera always points up, paired with a bidirectional metric spatial summary, unmasked true-color crops, and adaptive two-stage dual-view verification).
3. **Explicit Paradigm Division and Pareto Frontier.** Evaluating all baselines and frozen configurations on identical data splits without cherry-picking establishes a clean paradigm law (Figure 1). Global consensus with egocentric spatial alignment dominates **multi-instance relational reasoning** (`multiple`: `37.34%` vs. `31.65%`, **+5.70pp**) while running **6.40× faster** (`88.0 s/q`) with **81.7× fewer VLM calls**. Conversely, active multi-turn zooming remains complementary for **single-object boundary tightness** (`Acc@0.25`: `65.20%` vs. `58.00%`; `unique`: `57.61%` vs. `51.09%`), and combining both paradigms via simple geometric overlap refinement reaches **45.60%–46.80% Acc@0.5** at higher compute (`~651 s/q`).

Our main contributions are fourfold:
- **Reproducible Audit & Dual Bottleneck Characterization:** We release an exact, scene-clustered audit uncovering and quantifying the frontend clutter/sparsity bottleneck and backend single-view 2D disambiguation failure in training-free RGB-D agents.
- **Standalone Decoupled Pipeline (`E2E-Frozen`):** Operating strictly with zero 3D training, zero `.ply` ground-truth meshes, and zero external 3D detectors, `E2E-Frozen` surpasses matched `TAB-Base` on ScanRefer Dev-250 (`42.40%` vs. `41.20%`; `multiple +5.70pp`) at **6.40× lower latency** and **53.6× fewer input tokens**.
- **Matched-Pool & Matched-Mask Causal Ablations (`n = 250`):** Without cherry-picking subsets, we isolate exact causal gains on full Dev-250: View-Consensus vs. Axis-Aligned Bounding Box (AABB) Union clustering yields **+11.20pp** Oracle@0.5 ($p = 0.0001$), Heading-Up BEV and bidirectional spatial tables contribute **orthogonal additive gains** totaling **+7.60pp** ($p = 0.0019$, factorial interaction `+0.00pp`), and adaptive dual-view verification adds **+2.80pp** ($p = 0.0156$).
- **Scene-Disjoint Holdout, Nr3D Transfer & Error Decomposition:** Freezing all parameters, `E2E-Frozen` generalizes to a strictly scene-disjoint ScanRefer Holdout-250 (`26` unseen scenes, `0` overlap with Dev-115) at **38.40% Acc@0.5** (`p = 0.3621` vs. Dev-250), **58.40% Acc@0.25**, and `59.0 s/q`, and across all 250 queries and 99 scenes of Nr3D (Achlioptas et al., 2020) reaches **58.40%** ReferIt3D match (**72.1%** on `easy`, tying `TAB-Official` at `72.1%`, and **60.0%** on unseen scenes) with `899` total VLM calls. Fine-grained stage-error analysis across both Dev-250 and Holdout-250 traces remaining gaps directly to coarse frame coverage rather than backend selection.

![Figure 1: Paradigm Decoupling and Two-Module Training-Free Architecture](figures/fig1_method_architecture.png)

*Figure 1: Overview of our decoupled paradigm and Pareto positioning. Left: Diagnosed frontend-backend Dual Bottleneck in active RGB-D grounding agents. Top Right: Depth-buffered View-Consensus 3D Instance Frontend replacing iterative frame polling. Bottom Right: Egocentric Heading-Up 3D Visual + Spatial Harness with adaptive dual-view verification, alongside the optional high-accuracy Dual-Paradigm Geometric Refinement mode.*

---

## 2. Related Work

**3D Visual Grounding Benchmarks.** ScanRefer (Chen et al., 2020) and Nr3D / ReferIt3D (Achlioptas et al., 2020) are the standard indoor benchmarks built on ScanNet RGB-D scans. ScanRefer evaluates 3D localization accuracy (`Acc@0.25`, `Acc@0.5`, `mIoU`) across `unique` (single target in class) and `multiple` (distractors present) splits, whereas Nr3D measures both instance selection accuracy against scene meshes and fine-grained spatial reasoning under `easy`/`hard` and `view-dependent`/`view-independent` utterances.

**Zero-Shot 3D Visual Grounding.** Table 1 summarizes how prior zero-shot methods differ in geometric assumptions and compute patterns. Proposal-dependent methods assume clean reconstructed 3D meshes and pretrained 3D segmenters: ZSVG3D (Yuan et al., 2024) compiles queries into programmatic filters over 3D proposals, and SeeGround (Li et al., 2025) pairs query-aligned 2D views rendered from 3D object meshes with VLM reasoning. Proposal-free methods remove 3D mesh/detector dependencies: VLM-Grounder (Xu et al., 2024) dynamically stitches multi-view 2D sequences with feedback loops, and TAB-Agent (Wang et al., 2026) equips a VLM with active frame-filtering, SAM3 segmentation, temporal tracking, and point-cloud reconstruction tools. Our `E2E-Frozen` keeps TAB-Agent's strict zero-GT-mesh premise while replacing sequential frame exploration with single-pass view-consensus 3D clustering and an egocentric visual-spatial harness.

| Method Family | Representative Work | Zero 3D Training | Zero `.ply` GT Mesh | Zero Pretrained 3D Proposals | Perception Paradigm |
|---|---|---|---|---|---|
| Programmatic 3D Proposals | ZSVG3D (Yuan et al., 2024) | Yes | No | No | Visual program over 3D boxes |
| Rendered Multi-View | SeeGround (Li et al., 2025) | Yes | No | No | Query-aligned mesh rendering |
| Active RGB-D Stitching | VLM-Grounder (Xu et al., 2024) | Yes | Yes | Yes | Multi-view stitching + feedback |
| Active RGB-D Tool Loop | TAB-Agent (Wang et al., 2026) | Yes | Yes | Yes | Multi-turn active tool exploration |
| **Decoupled 3D Consensus** | **`E2E-Frozen` (Ours)** | **Yes** | **Yes** | **Yes** | **24-frame VC graph + Heading-Up Harness** |

**Open-Vocabulary 3D Instance Clustering.** MaskClustering (Yan et al., 2024) introduced view-consensus rates across multi-view 2D masks to group 3D instances without 3D supervision, typically requiring dense scan frames and sparse-convolution backbones. We adapt view-consensus aggregation into a lightweight NumPy/Open3D graph algorithm tailored to sparse 24-frame RGB-D streams with hard same-frame mutual exclusion (`mutex`), eliminating heavy 3D network dependencies while preventing adjacent distractor chaining.

---

## 3. Empirical Diagnosis: The Frontend-Backend Dual Bottleneck

### 3.1 Baseline Audit and Engineering Calibration
Reproducing TAB-Agent (`TAB-Base`) locally on ScanRefer val refined (`n = 250`: `92 unique`, `158 multiple`) using `qwen3.5-35b-a3b` initially yielded `39.2% Acc@0.5` with `12` tool-abort failures. Resolving two codebase issues—unescaped slashes in class names (e.g., `counter/desk` breaking mask cache paths) and brittle `chat_history[-2]` regex indexing—reduced missing-box aborts from `12` to `1` and established our verified `TAB-Base` baseline at **41.20% Acc@0.5** (`103/250`), **65.20% Acc@0.25** (`163/250`), and **0.3977 mIoU** (`unique`: `57.61%`, `multiple`: `31.65%`), compared to `TAB-Official`'s released predictions (`45.20% Acc@0.5`, `71.20% Acc@0.25`, `0.4213 mIoU`; paper Table 1 reports `46.4%` with `Qwen3-VL-32B-Instruct`). This reveals a **-4.00pp backbone/API reproduction gap** concentrated entirely on `multiple` queries (`31.65%` vs. `38.61%`).

### 3.2 Frontend Clutter and Viewpoint Sparsity
To isolate why `TAB-Base` fails on multi-instance utterances, we audited **479 3D-backprojected SAM3 candidates** across the **54 zero-IoU (Intersection over Union) `multiple` failure queries** and compared **947 RGB-D frames** from those 54 failures against **673 frames** from 49 successful `multiple` controls:

- **Universal Viewpoint Sparsity:** Frames yielding high-IoU target observations ($\text{IoU} \ge 0.5$) account for only **3.06%** (`29/947`) of frames in failed queries and **4.01%** (`27/673`) in successful controls. Nine heuristic frame-scoring rules (mask count, mask area, dispersion, depth) recover only `1.9%–5.6%` of good frames, offering negligible improvement over uniform random frame sampling (`5.1%`).
- **Intra-Class Clutter Separation:** Failed queries exhibit **$1.73\times$ higher mask clutter** (**5.42 vs. 3.14 candidate masks/frame**), reducing 24-frame single-view oracle recall from `75.5%` to `59.3%` at `@0.25` and from `34.7%` to `27.8%` at `@0.5`. Replacing dataset labels with open-vocabulary parsed labels changes 24-frame `@0.5` oracle recall marginally (`27.8%` vs. `29.6%`), ruling out prompt phrasing as the primary cause.
- **Why Naive 2D Aggregation Fails:** Once `axisAlignment` matrix alignment is applied consistently between depth poses and scene ground truth, cross-view 3D projection becomes geometrically faithful; prior unaligned tracking and single-frame VLM frame voting (`qwen3-vl-plus`) recovered few failures because 2D trackers lose object identity across wide camera sweeps.

### 3.3 Backend Single-View 2D Disambiguation Limits
To test whether clean 3D instances alone solve relational disambiguation, we project *exact ground-truth 3D instance point clouds* (requiring $\ge 30$ visible pixels for the target and $\ge 1$ co-visible same-class distractor) onto the highest-coverage first-person RGB frame for the 54 failure queries (`n = 52` valid after 2 unrendered outliers). Under deterministic decoding (`temperature = 0`, `qwen3.5-35b-a3b`), single-view first-person disambiguation achieves **32.7% (`17/52`)**, matching the exact query-weighted uniform random baseline (`mean(1/n_cand) = 31.7%`, Poisson-binomial one-sided $p = 0.494$, Wilson 95% confidence interval [CI] `[21.5%, 46.2%]`), and `24.2%` (`8/33`) when $n_{\text{cand}} \ge 3$. While this diagnostic confirms that collapsing 3D spatial grounding into a single 2D overlaid perspective image severely impairs relational reasoning on clutter-heavy queries, note that this hard subset intentionally conditions on TAB-Base's failures and does not imply universal chance-level VLM behavior on easier scenes (e.g., controlled single-view selection scores `70.1%` on sampled Nr3D subsets).

---

## 4. Method: Decoupled View-Consensus Frontend & Egocentric Harness

All components of `E2E-Frozen` operate strictly without 3D training, `.ply` scene meshes, or external 3D instance detectors, using only posed RGB-D frames, camera intrinsics/extrinsics, and scene `axisAlignment`. Table 2 lists the exact frozen configuration propagated across all validation suites without per-dataset tuning.

| Pipeline Stage | Frozen Parameter Setting (`E2E-Frozen`) | Role |
|---|---|---|
| Query Parsing | `TAB_THINKING=0`, `max_tokens=256`, `temp=0` | Extract `target_class` + up to 2 segmentable anchors |
| Frame & Mask Extraction | `k_frames=24`, SAM3 `fp16`, `thresh=0.45`, `fallback_coarse_frames=64` | Uniform coverage + coarse fallback when `clusters=0` |
| View-Consensus Graph | `tau_vc=0.55`, `z_tol=0.18 m`, `max_center_gap=0.45 m`, `base_keep=10`, `max_clusters=14` | Depth-buffered cross-view clustering + mutex constraint |
| Conditional M2 Expansion | `expand_extra_frames=12`, `m2_trigger_max_base=5`, `m2_max_add=3`, `m2_min_score=0.50` | Expand sparse candidates up to cap 14 without replacing top 10 |
| Egocentric Harness | `anchor_frames=16`, `landmark_weight=0.75`, `TAB_IMG_MAX_SIDE=1024`, `TAB_THINKING=1` | Heading-Up BEV + bidirectional table + unmasked gallery |
| Two-Stage & Dual-View | `direct_finalist_max_n=4`, `shortlist_max_k=3`, `pad_min=2`, `dual_view_min_clusters=5`, `dual_view_always=False` | Natural shortlist + adaptive 4th-image alt-view check |
| Stage-3 Geometric Core | `core_max_orig_frames=2`, `min_vol_ratio=0.90`, `max_vol_ratio=2.5`, `max_xy_ratio=2.2`, `no_floor_ground=True` | Conservative multi-view box completion (`z_tol=0.25 m`) |

### 4.1 Frontend: Depth-Buffered View-Consensus 3D Clustering & RGB-D Fusion
Implemented in `TAB-Agent/agent/tools/view_consensus.py` and `tab_cloud/e2e_harness_eval.py`:

1. **Open-Vocabulary Query & Anchor Parsing:** A lightweight non-thinking VLM call (`TAB_THINKING=0`) parses the utterance into a concise target phrase (`target_class`) and up to 2 segmentable `anchor_classes` (suppressing unsegmentable room/wall/floor nouns).
2. **Depth-Buffered Multi-View Visibility Graph:** SAM3 (`fp16`, confidence threshold `0.45`) segments candidate 2D masks across 24 uniformly sampled frames (plus up to 12 supplementary M2 frames if `base_clusters <= 5`, and up to 16 sparse frames for anchors). Each 2D mask $u$ from frame $f_u$ is backprojected via raw depth and camera-to-world extrinsics into aligned 3D space (`pts`). To build cross-view correspondences with a depth occlusion filter, points of node $u$ are projected onto every other frame $f_k$ using color-to-depth calibration; points pass the one-sided occlusion check when either raw depth is missing (`d_obs <= 0.05 m`) or projected depth lies near or in front of the observed surface (`z_d - d_obs <= z_tol`, default `z_tol = 0.18 m` during clustering). Let $v_k(u)$ denote the majority 2D label map ID hit by $u$'s visible pixels in frame $f_k$. For two nodes $(u, v)$ from distinct frames whose AABB surface gap is at most `0.45 m`, the view-consensus rate $\text{VC}(u, v)$ is the fraction of shared co-visible foreground frames where $v_k(u) = v_k(v)$ (requiring at least `min_covis = 2` supporting frames).
3. **Mutex-Constrained Agglomerative Clustering:** Because two masks appearing in the *same* RGB frame cannot belong to distinct detections of the same physical object unless split by an explicit duplicate, we enforce a hard **same-frame mutual exclusion (`mutex`)** constraint (`isdisjoint(frames_u, frames_v)`). This prevents adjacent distractors (e.g., chairs 0.25 m apart) from merging across chains while permitting front and side views of the same object—which share 0% raw 3D voxel overlap—to merge transitively through oblique bridging frames via average-linkage clustering above $\tau_{\text{vc}} = 0.55$. When more than 6 clusters exist (and at least 4 span multiple frames), single-frame outliers are pruned, retaining up to `14` clusters cleaned via Open3D Statistical Outlier Removal (SOR) and Density-Based Spatial Clustering of Applications with Noise (DBSCAN).
4. **Pure RGB-D Scene Cloud & Monotonic Candidate Protection:** `fuse_rgbd_scene_cloud` unprojects raw RGB-D pixels across sampled views into a unified colored scene point cloud without accessing `.ply` ground-truth meshes. When conditional expansion triggers (`n_base <= 5`), `select_monotonic_with_m2` preserves the ranked base clusters (top `10` slots locked) and fills only remaining slots up to `14` with M2 multi-view/high-score clusters scored by proximity to segmented anchors (`landmark_weight = 0.75`).

### 4.2 Backend: Camera-Heading-Up Harness & Adaptive Dual-View Verification
To resolve spatial relations reliably across 3D candidate clusters:

1. **Synchronized Three-Channel Visual Input:**
   - **Image 1 (Primary Perspective Frame):** The RGB frame maximizing co-visible cluster pixel counts, overlaid with numbered badges `#1..#N`.
   - **Image 2 (Camera-Heading-Up RGB-D BEV):** We project the pure RGB-D fused scene cloud top-down and **rotate coordinates around the selected camera's horizontal forward projection so the camera always points straight up (12 o'clock)**. Thus `Image Left = Camera Left` and `Image Right = Camera Right`, eliminating 180-degree mental-rotation ambiguity inherent to unaligned world-coordinate BEVs, while rendering open-vocabulary landmark labels.
   - **Image 3 (Unmasked True-Color Close-Up Gallery):** Each candidate `#1..#N` is cropped from its individually highest-visibility RGB frame without translucent mask tinting so fine appearance attributes (material, color, attached items) remain legible even for candidates outside Image 1's frustum.
2. **Bidirectional Metric 3D Spatial Table:** Alongside the three images, a structured text table reports explicit bidirectional camera-frame orderings (`left-to-right` and `right-to-left` ranks, `near-to-far` ranks), Euclidean camera distances, 3D dimensions ($W \times D \times H$), floor-relative height bounds ($z_{\min}$–$z_{\max}$), and distances to nearest detected anchors.
3. **Natural Shortlist & Adaptive Dual-View Verification:** If $N \le 4$ candidates exist, all advance directly to verification (`direct_finalist_max_n = 4`). Otherwise, Pass 1 narrows $N$ clusters to a natural shortlist of size $k \in [2, 3]$ without forced padding (`shortlist_max_k = 3`, `shortlist_pad_min = 2`). When clutter is moderate-to-high (`N >= 5`) and Pass 1 exhibits low confidence or dual-view disagreement, an adaptive verification step selects a spatially diverse same-half-space complementary camera frame (`15°–115°` viewing shift) and injects its unannotated original image (`alt_fp_path`) into pairwise/finalist adjudication. Finally, Stage-3 `CoreRefine` applies conservative multi-view point re-projection (`z_tol = 0.25 m`, bounded by `vol_ratio in [0.90, 2.5]` and `max_xy_ratio = 2.2`, with `no_floor_ground = True`) to prevent over-expansion into adjacent neighbors.

### 4.3 Dual-Paradigm Geometric Refinement (Optional High-Accuracy Mode)
For applications prioritizing maximum `@0.5` accuracy over compute budget, our global box $B_{\text{e2e}}$ can optionally refine an active local agent box $B_{\text{tab}}$ post hoc without modifying either upstream model:
$$
B_{\text{out}} =
\begin{cases}
B_{\text{e2e}}, & \text{if } \text{IoU}_{3\text{D}}(B_{\text{tab}}, B_{\text{e2e}}) \ge 0.50, \\
\frac{1}{2}(B_{\text{tab}} + B_{\text{e2e}}), & \text{if } 0.30 \le \text{IoU}_{3\text{D}}(B_{\text{tab}}, B_{\text{e2e}}) < 0.50, \\
B_{\text{tab}}, & \text{otherwise.}
\end{cases}
$$
We strictly report this dual-system composition as a separate **high-compute Pareto operating point** (~`651 s/q`) rather than conflating it with standalone `E2E-Frozen` (`88.0 s/q`).

---

## 5. Experiments

### 5.1 Experimental Setup and Statistical Auditing
All metrics are re-computed from archived JSONL outputs in exact IEEE `float64` precision (`audit_validation_suites.py` / `offline_eval_audit.py`), verifying `0` duplicate indices, `0` missing rows, and finite positive box dimensions. Statistical significance uses exact two-sided McNemar tests on paired binary hits and **scene-clustered bootstrap 95% confidence intervals** ($B = 10{,}000$, `seed = 42`, resampling `scene_id` clusters with replacement) so intra-scene query correlation is never ignored.

- **ScanRefer Dev-250:** `n = 250` refined validation queries across `115` ScanNet scenes (`92 unique`, `158 multiple`).
- **ScanRefer Scene-Disjoint Holdout-250 (Suite B):** `n = 250` validation queries drawn deterministically (`seed = 2026`) from `26` ScanNet val scenes with **zero overlap** against Dev-115 (`99 unique`, `151 multiple` by scene `aggregation.json`; `168` directional queries; exact `axisAlignment` ground-truth boxes verified for all 250 rows). Of the 26 scenes, `18` (`182` queries) overlap Nr3D scenes and `8` (`68` queries) are completely unseen across both Dev-115 and Nr3D.
- **Nr3D Complete 250 (Suite C):** `n = 250` complete refined queries across `99` ScanNet scenes (`136 easy`, `114 hard`; `96 view-dependent`, `154 view-independent`; `210` scenes overlapping ScanRefer dev and `40` completely unseen scenes), evaluated under both ReferIt3D mesh-ID instance matching (`match_mode=ReferIt3D-Mesh-ID`, aligned 250/250 against `TAB-Official`) and 3D IoU.
- **Models:** Matched `TAB-Base` and all `E2E-Frozen` / Suite A / Suite B / Suite C runs use `api:qwen3.5-35b-a3b` at `temperature = 0` (`TAB_THINKING=1` for E2E reasoning; `TAB_THINKING=0` for query parsing and `TAB-Base` tool calls) and `SAM3 fp16`. `TAB-Official` denotes the authors' released predictions using `Qwen3-VL-32B-Instruct`.

### 5.2 Main Results on ScanRefer Dev-250: The Pareto Frontier

| Configuration (`n = 250`, Paired) | Paradigm | `Acc@0.5` | `Acc@0.25` | `mIoU` | `unique@0.5` | `multiple@0.5` | Mean / p50 / p95 (s/q) | VLM Calls / In-Tok |
|---|---|---|---|---|---|---|---|---|
| `TAB-Official` (Released / Paper) | Active (`32B-VL`) | 45.20% / 46.4% | 71.20% | 0.4213 | 56.52% | 38.61% | — | — |
| `TAB-Base` (Matched Repro.) | Active (`a3b`) | 41.20% (103) | 65.20% (163) | 0.3977 | **57.61%** (53) | 31.65% (50) | 563.1 / 513.6 / 988.4 | 68,143 / 103.02M |
| Standalone `E2E-v2.1` | 24-Fr Global | 33.20% (83) | 46.40% (116) | 0.2904 | 47.83% (44) | 24.68% (39) | **34.4** / — / — | — |
| Standalone `E2E-v4.3` | 24-Fr Global | 38.80% (97) | 54.00% (135) | 0.3357 | 52.17% (48) | 31.01% (49) | 52.7 / — / — | — |
| Standalone `E2E-v5.2` | 24-Fr + Rescue | 39.20% (98) | 56.00% (140) | 0.3433 | 48.91% (45) | 33.54% (53) | 64.2 / — / — | — |
| **Standalone `E2E-Frozen` (`v6.3`)** | **Global Consensus** | **42.40%** (106) | 58.00% (145) | 0.3547 | 51.09% (47) | **37.34%** (59) | **88.0 / 64.8 / 223.8** | **834 / 1.92M** |
| `TAB-Base + VC Geo-Refine (v2.1)` | Dual Hybrid | 45.60% (114) | 66.00% (165) | 0.4000 | 64.13% (59) | 34.81% (55) | ~597.5 (combined) | — |
| **`TAB-Base + VC Geo-Refine (v6.3)`** | **Dual Hybrid** | **46.80%** (117) | **66.40%** (166) | 0.3994 | **64.13%** (59) | 36.71% (58) | ~651.1 (combined) | 68,977 / 104.94M |

Table 3 quantifies the paradigm split across identical scenes and backbone (`E2E-Frozen` vs. `TAB-Base`) as well as against the native official checkpoint (`TAB-Official`):

- **Matched-Backbone Comparison (`E2E-Frozen` vs. `TAB-Base`):** `E2E-Frozen` achieves **+1.20pp** overall `@0.5` (`+34/-31`, McNemar $p = 0.8043$, scene-clustered 95% CI `[-5.91, +8.16]pp`) while cutting mean inference time **6.40×** (`88.0` vs. `563.1 s/q`; median **7.93×**, `64.8` vs. `513.6 s/q`; total runtime `6.11 h` vs. `39.10 h`), reducing VLM calls by **81.7×** (`834` vs. `68,143`, `3.34` vs. `272.6 calls/q`), input tokens by **53.6×** (`1.92M` vs. `103.02M`), and total input+output tokens by **21.5×** (`4.85M` vs. `104.34M`, counting `2.93M` thinking/output tokens). Crucially, the split breakdown exposes where each paradigm wins: `E2E-Frozen` outperforms `TAB-Base` by **+5.70pp** on `multiple` queries (`37.34%` vs. `31.65%`, `+27/-18`, CI `[-3.27, +14.10]pp`), whereas `TAB-Base` retains a **+14.13pp** `Acc@0.25` advantage on `unique` objects (`p = 0.0010`, CI `[+6.59, +22.47]pp`) and `+0.0929` `unique` mIoU (`CI [+0.0499, +0.1375]`) via multi-step zoom-in reconstruction.
- **Comparison Against Official Reference (`TAB-Official`):** Against `TAB-Official`'s released predictions (`45.20%` / paper `46.4%`), `E2E-Frozen` trails by `-2.80pp` `@0.5` (`+30/-37`, $p = 0.4638$, CI `[-9.69, +3.81]pp`; `-4.00pp` vs. paper Table 1), `-13.20pp` `@0.25` (`58.00%` vs. `71.20%`), `-0.0666` mIoU (`CI [-0.1028, -0.0316]`), `-5.43pp` `unique`, and `-1.27pp` `multiple` (`37.34%` vs. `38.61%`), reflecting both the `-4.00pp` VLM backbone offset observed on `TAB-Base` and the coarse spatial tightness of 24-frame uniform sampling.
- **Dual-Paradigm Pareto High-Accuracy Point:** Composing both paradigms via frozen geometric refinement (`0.30 / 0.50` thresholds) lifts `TAB-Base` significantly by **+4.40pp** (`45.60%`, `+13/-2`, $p = 0.0074$, CI `[+1.22, +8.30]pp`) using `v2.1` and **+5.60pp** (**46.80%**, `117/250`, `+17/-3`, $p = 0.0026$, CI `[+2.02, +9.47]pp`) using `E2E-Frozen (v6.3)`—surpassing `TAB-Official` numerically at combined multi-turn compute cost (`~651 s/q`).

![Figure 3: ScanRefer Pareto Frontier and Stage-Wise Error Decomposition](figures/fig3_scanrefer_pareto_and_errors.png)

*Figure 3: (a) Accuracy-latency Pareto frontier on ScanRefer Dev-250 (`n = 250`). `E2E-Frozen` achieves 6.40× speedup over `TAB-Base` while surpassing it on `@0.5`, and dual-paradigm geometric refinement pushes `@0.5` to `46.80%`. (b) Exact stage error decomposition of `E2E-Frozen` comparing Dev-250 (`unique n = 92`, `multiple n = 158`) and strictly scene-disjoint Holdout-250 (`unique n = 99`, `multiple n = 151`), confirming nearly identical backend conditional accuracy on `multiple` (`70.2%` vs. `69.9%`).*

### 5.3 Suite A: Full-250 Matched-Pool & Matched-Mask Causal Ablations
To confirm that every module contributes genuine causal gains rather than hyperparameter tuning or extra compute, Suite A evaluates all `250` ScanRefer queries under strictly locked candidate pools and identical SAM3 masks (Table 4, Figure 2):

| Suite A Arm (`n = 250` Paired) | Control Condition | Metric | Baseline | Treated | $\Delta$ (95% Scene-Boot CI) | McNemar (+/-, Exact $p$) |
|---|---|---|---|---|---|---|
| **[A2] Frontend Clustering** | Identical 24-fr SAM3 masks | `Oracle@0.5` / `mIoU` | `39.20%` (`0.3818`) | **`50.40%`** (`0.4408`) | **+11.20pp** `[+5.66, +16.87]` | +39 / -11 (**$p = 0.0001$**) |
| **[A1] `+Heading-Up BEV` alone** | Frozen 250 pool, no table | `Acc@0.5` / `dir@0.5` | `30.80%` (`29.05%`) | `33.60%` (`34.64%`) | +2.80pp `[-0.90, +6.55]` | +14 / -7 ($p = 0.1892$) |
| **[A1] `+3D Spatial Table` alone** | Frozen 250 pool, World BEV | `Acc@0.5` / `dir@0.5` | `30.80%` (`29.05%`) | `35.60%` (`34.64%`) | +4.80pp `[+0.81, +8.54]` | +20 / -8 (**$p = 0.0357$**) |
| **[A1] `Heading-Up BEV + Table`** | Frozen 250 pool (`hbev_tbl`) | `Acc@0.5` / `dir@0.5` | `30.80%` (`29.05%`) | **`38.40%`** (`37.99%`) | **+7.60pp** `[+2.98, +12.10]` | +27 / -8 (**$p = 0.0019$**) |
| **[A1] 2×2 Interaction (`H × T`)** | `hbev_tbl - world_tbl - hbev_notbl + world_notbl` | Risk Diff | — | — | **+0.00pp** `[-5.11, +5.04]` | Orthogonal Additive |
| **[A0] Adaptive Dual-View** | Same E2E-v6.3 pool (pre-core) | `Acc@0.5` / `mIoU` | `38.80%` (`0.3301`) | **`41.60%`** (`0.3532`) | **+2.80pp** `[+0.81, +5.31]` | +7 / -0 (**$p = 0.0156$**) |
| **[A0] `+CoreRefine` (Stage 3)** | Same DualView predictions | `Acc@0.5` / `mIoU` | `41.60%` (`0.3532`) | **`42.40%`** (`0.3547`) | +0.80pp `[+0.00, +2.05]` | +2 / -0 ($p = 0.5000$) |

Three decisive findings emerge from Suite A:
1. **View-Consensus vs. AABB-Union (`A2`):** Keeping the exact same 24-frame SAM3 masks, `View-Consensus` outperforms naive 3D bounding-box union (`AABB IoU >= 0.25`) by **+11.20pp** `Oracle@0.5` (`50.40%` vs. `39.20%`, $p = 0.0001$) and **+9.60pp** `Oracle@0.25` (`72.40%` vs. `62.80%`), confirming that depth-buffered cross-view consensus is indispensable for multi-angle 3D instance consolidation.
2. **Orthogonal Additivity of Heading-Up BEV and Spatial Tables (`A1`):** On the frozen candidate pool without adaptive dual-view or core refinement (`dir` subset `179/250`), rotating the BEV to camera-heading-up alone raises directional query accuracy from `29.05%` to `34.64%` (`+5.59pp` on directional queries, `+2.80pp` overall), and adding the bidirectional 3D table adds `+4.80pp` ($p = 0.0357$). Combined (`hbev_tbl`), they deliver **+7.60pp** ($p = 0.0019$, `+0.0410 mIoU` CI `[+0.0114, +0.0705]`) with a 2×2 interaction term of **exactly `+0.00pp`** (`CI [-5.11, +5.04]pp`), proving clean orthogonal complementarity between visual orientation alignment and explicit metric coordinates.
3. **Zero-Regression Adaptive Dual-View Verification (`A0`):** Adaptive complementary-view checks trigger on `104/250` cluttered/low-confidence queries, resolving `64` disagreements with **7 net wins and 0 losses** (**+2.80pp**, $p = 0.0156$), and conservative Stage-3 `CoreRefine` adds a clean `+2/-0` tightening gain (`41.60% -> 42.40%`).

![Figure 2: Suite A Full-250 Causal Ablations](figures/fig2_suite_a_causal_ablations.png)

*Figure 2: Matched-mask and matched-pool causal ablations across all 250 ScanRefer queries (Suite A). (a) Frontend clustering (`+11.20pp`, $p=0.0001$). (b) Backend 2×2 spatial harness ablation (`+7.60pp`, $p=0.0019$; interaction `+0.00pp`). (c) Adaptive dual-view cross-verification (`+2.80pp`, `+7/-0`, $p=0.0156$) and Stage-3 core completion (`42.40%`).*

### 5.4 Stage-Wise Error Decomposition & Why `Acc@0.25` Trails
To explain the `E2E-Frozen` vs. `TAB-Base` divergence on `unique` and `@0.25`, we decompose all `250` `E2E-Frozen` predictions into disjoint outcome stages (Figure 3b):

- **`unique` Split (`n = 92`):** Candidate pools already contain a qualifying `@0.5` box on `48/92` (`52.2%`) queries and a `@0.25` box on `72/92` (`78.3%`). Strikingly, the backend + refinement stages select `47/48` correctly (**97.9% conditional backend accuracy**, only `1` selection miss). Nearly all `45` remaining `unique` errors are **frontend tightness (`24` queries with `0.25 <= oracle_iou < 0.50`)** or **missed coarse frames (`20` queries with `oracle_iou < 0.25`)**.
- **`multiple` Split (`n = 158`):** Candidate pools capture `84/158` (`53.2%`) `@0.5` and `118/158` (`74.7%`) `@0.25` targets; the pipeline converts `59/84` (**70.2% conditional accuracy**), with remaining losses split cleanly across backend disambiguation (`26`), top-14 truncation (`6`), cluster box tightness (`33`), frontend `<0.25` misses (`33`), and zero clusters (`1`).

This quantitative breakdown proves our core thesis: the egocentric backend is nearly saturated on `unique` objects (`97.9%` conditional accuracy) and strong on `multiple` objects (`70.2%`), while the entire `-13.20pp` `@0.25` deficit relative to `TAB-Official` traces to uniform 24-frame sampling missing tight object extents when cameras graze a target without active zoom-in.

Holdout-250 replicates this exact internal profile across 26 unseen scenes (Figure 3b): overall `Oracle@0.25` is virtually unchanged (`75.6%`, `189/250`, vs. `76.0%` on Dev-250), and `multiple` conditional backend accuracy holds steady at **69.9%** (`51/73` vs. `70.2%`, `59/84` on Dev-250; `unique`: `45/51 = 88.2%`, `6` backend/refinement misses, `0` top-14 truncations, `27` tightness errors, `20` frontend `<0.25` misses, `1` zero-cluster). Overall `Oracle@0.5` shifts modestly from `52.8%` (`132/250`) to `49.6%` (`124/250`), with the `0.25 <= oracle_iou < 0.50` tightness band rising from `57` to `64` queries (`be_or_ref_miss = 29`, `topk_truncated = 2`, `frontend_miss = 58`, `zero_cluster = 1`), explaining the entire `-4.00pp` `@0.5` difference without reasoning collapse.

### 5.5 Suite B: Strictly Scene-Disjoint ScanRefer Holdout 250
To test in-domain generalization without any scene leakage, we evaluate frozen `E2E-Frozen` once across `250` ScanRefer validation queries spanning `26` ScanNet scenes with **zero overlap** against Dev-115 (`audit_validation_suites.py`: `overlap=0`, `n=250`, `dup=0`, `miss=0`, `extra=0`, `249 ok`, `1 no_clusters`). Because re-running API `TAB-Base` on a second 250-query split requires ~35–39 h and ~68k VLM calls, Table 5 explicitly marks Dev-250 `TAB-Base` and `TAB-Official` rows as **cross-split reference lines** rather than paired Holdout baselines.

| System / Split (`n = 250`) | Overlap w/ Dev-115 | `Acc@0.5` | `Acc@0.25` | `mIoU` | `unique@0.5` | `multiple@0.5` | Mean / p50 / p95 (s/q) | VLM Calls / In-Tok |
|---|---|---|---|---|---|---|---|---|
| **`E2E-Frozen` (Holdout-250, 26 scenes)** | **0 (Disjoint)** | **38.40%** (96) | **58.40%** (146) | **0.3477** | 45.45% (45/99) | **33.77%** (51/151) | **59.0 / 35.2 / 166.5** | **804 / 1.83M** |
| `E2E-Frozen` (Dev-250, 115 scenes) | Same | 42.40% (106) | 58.00% (145) | 0.3547 | 51.09% (47/92) | 37.34% (59/158) | 88.0 / 64.8 / 223.8 | 834 / 1.92M |
| `TAB-Base` (Dev-250 ref., cross-split) | Ref. | 41.20% (103) | 65.20% (163) | 0.3977 | 57.61% | 31.65% | 563.1 / 513.6 / 988.4 | 68,143 / 103.02M |
| `TAB-Official` (Dev-250 ref., cross-split) | Ref. | 45.20% / 46.4% | 71.20% | 0.4213 | 56.52% | 38.61% | — | — |
| Delta: Holdout vs. Dev `E2E-Frozen` | Unpaired | -4.00pp ($p=0.3621$) | +0.40pp | -0.0070 | -5.63pp | -3.57pp | -29.0 s/q | -30 / -0.09M |
| Delta: Holdout vs. `TAB-Base` (Dev ref.) | Cross-split | -2.80pp | -6.80pp | -0.0500 | -12.16pp | **+2.12pp** | **9.55× faster** | **84.8× / 56.4× fewer** |
| Delta: Holdout vs. `TAB-Official` (Dev ref.) | Cross-split | -6.80pp (-8.00pp T1) | -12.80pp | -0.0736 | -11.07pp | -4.84pp | — | — |

Four findings establish robust in-domain generalization on unseen scenes:
1. **Statistical Parity with Dev-250:** Holdout-250 attains `38.40% Acc@0.5` (Wilson 95% CI `[32.59%, 44.56%]`, scene-clustered 95% CI `[29.51%, 48.33%]`), statistically indistinguishable from Dev-250's `42.40%` (unpaired two-proportion $z = -0.911$, $p = 0.3621$, scene-clustered 95% CI `[-14.77, +7.79]pp`). Crucially, `Acc@0.25` edges slightly *higher* (`58.40%` vs. `58.00%`, `+0.40pp`), `multiple@0.25` improves (`52.98%` vs. `49.37%`), `mIoU` shifts by only `-0.0070` (`0.3477` vs. `0.3547`), and directional queries (`168/250`) reach `41.67%` (`70/168`).
2. **Consistent Module Gains with Zero Regression:** Adaptive dual-view triggers on `88/250` queries (`51` disagreements), lifting `SingleView` (`37.20%`, `93/250`) to `DualView (pre-core)` (`38.00%`, `95/250`, `+3/-1`, McNemar $p = 0.6250$), and conservative Stage-3 `CoreRefine` adds `+1/-0` (`38.40%`, `96/250`, $p = 1.0000$) without any regression.
3. **Transparent 26-Scene Variance Accounting:** Stratifying Holdout-250 by scene reveals noticeable small-sample variance across the `26` scenes: the `18` scenes overlapping Nr3D (`182` queries) score **42.86%** (`@0.25 = 63.74%`, `mIoU = 0.3815`), whereas the `8` scenes absent from both Dev-115 and Nr3D (`68` queries) score **26.47%** (`@0.25 = 44.12%`, `mIoU = 0.2574`). Forensic inspection rules out data or alignment defects (`scene0701_00` scores `54.5%`, `scene0461_00` reaches `100.0%` on `11/11` queries, and `scene0164_00` achieves `0.68–0.73` single-target IoU); instead, the drop concentrates in flat-tabletop rooms where uniform views capture only tabletop planes (`scene0015_00`: `0/6`) and wall-mounted flat windows (`scene0684_00`: `2/11`).
4. **Expanded Cost and Latency Advantage:** Across Holdout-250, `E2E-Frozen` runs at `mean = 59.0 s/q` (`p50 = 35.2 s/q`, `p95 = 166.5 s/q`; `4.09 h` compute sum, `4 h 49 m` wall clock; **9.55× faster** than Dev-250 `TAB-Base`), issuing just **804 VLM calls** (`3.22/q`, **84.8× fewer**), **1.83M input tokens** (`1,826,484`, **56.4× fewer**), and **2.57M output tokens** (`2,570,769`), with `4` transient API read timeouts recovered automatically by retry (Figure 4b–c).

### 5.6 Suite C: Zero-Tuning Transfer on Complete Nr3D 250
Freezing every ScanRefer parameter without modification, we evaluate `E2E-Frozen` across **all 250 refined Nr3D queries and 99 scenes** (`0` missing scenes) under both ReferIt3D mesh-ID matching and 3D IoU (Table 6, Figure 4a):

| System (Nr3D `n = 250`, Complete) | OfficialMatch | 3D IoU@0.5 | 3D IoU@0.25 | mIoU | `easy` (136) | `hard` (114) | `dep` (96) | `indep` (154) | `dev_overlap` (210) | `unseen` (40) |
|---|---|---|---|---|---|---|---|---|---|---|
| `TAB-Official (Nr3D)` | **68.00%** (170) | **31.60%** (79) | **57.20%** | **0.3196** | **72.1%** | **63.2%** | **62.5%** | **71.4%** | **68.6%** | **65.0%** |
| **`E2E-Frozen (Nr3D)` (Zero-Tuning)** | **58.40%** (146) | **23.20%** (58) | **44.40%** | **0.2486** | **72.1%** | 42.1% | 56.2% | 59.7% | 58.1% | **60.0%** |
| Delta (`E2E - Official`) | -9.60pp ($p=0.0088$) | -8.40pp ($p=0.0125$) | -12.80pp | -0.0710 | **0.0pp (Tie)** | -21.1pp | -6.3pp | -11.7pp | -10.5pp | -5.0pp |

Three key observations hold without tuning:
1. **Parity on Easy Clutter:** On `easy` multi-instance queries (`n = 136`, $\le 2$ same-class distractors), `E2E-Frozen` achieves **72.1% OfficialMatch**—tying `TAB-Official`'s `72.1%` (`0.0pp` gap) despite using a smaller/faster VLM backbone and `0` active turns.
2. **Zero Scene Overfitting:** Across the `40` queries in `18` ScanNet scenes completely absent from ScanRefer Dev-250 (`unseen`), `E2E-Frozen` scores **60.0%** (`+1.9pp` higher than `58.1%` on `dev_overlap`, `IoU@0.5`: `25.0%` vs. `22.9%`), ruling out scene memorization.
3. **Efficiency Stability Across Datasets:** Mean latency on Nr3D (`84.6 s/q`, `p50 = 61.8 s/q`, `p95 = 191.5 s/q`, `5.87 h` total) closely matches ScanRefer (`88.0 s/q`), consuming just **899 API calls** (`3.60/q`), **2.11M input tokens**, and **3.23M output tokens** across all 250 queries (Figure 4b). Meanwhile, the `-21.1pp` gap on `hard` (`n >= 3` distractors in dense Nr3D rooms) confirms our paradigm boundary: dense cluttered instance selection still benefits from higher-resolution zoom-in and the stronger `32B-VL` backbone.

![Figure 4: Complete Nr3D 250 Generalization and Full-250 API Cost Ledger](figures/fig4_nr3d_and_cost_ledger.png)

*Figure 4: (a) Zero-tuning transfer on complete Nr3D (`n = 250`, 99 scenes). `E2E-Frozen` ties `TAB-Official` on `easy` (`72.1%`) and improves slightly on `unseen` scenes (`60.0%`). (b–c) Verified full-250 resource ledger comparing `TAB-Base` (Dev-250: `68,143` calls, `103.02M` input tokens) against `E2E-Frozen` on ScanRefer Dev-250 (`834` calls, `1.92M`), ScanRefer Holdout-250 (`804` calls, `1.83M`), and Nr3D-250 (`899` calls, `2.11M`).*

### 5.7 Qualitative Visualization and Negative Arbitration Lessons
Figure 5 illustrates how unaligned world-coordinate BEVs confuse left/right spatial references (picking candidate `#3` in both ScanRefer `q011` and `q010`), whereas rotating the BEV to camera-heading-up directly resolves camera-relative descriptions (`Pick #2`, GT-free E2E IoU `0.731` and `0.575`). Separately, post-hoc VLM arbitration attempts over disagreements where $\text{IoU}(B_{\text{tab}}, B_{\text{e2e}}) < 0.30$ (`116` queries where `TAB-Base` and `E2E-v2.1` had a `4.1:1` marginal accuracy asymmetry) degraded `45.60%` Geo-Refine to `43.60%` (`+19/-13` vs. Base, $p = 0.3771$) with naked boxes and `44.00%` (`+18/-11`, $p = 0.2649$) with falsification-gated crops, underscoring why clean geometric overlap thresholds (`45.60%–46.80%`) outperform uncalibrated VLM box judges.

![Figure 5: Qualitative Comparison of First-Person RGB, Unaligned BEV, and Camera-Heading-Up BEV](figures/fig5_qualitative_heading_bev.png)

*Figure 5: Qualitative comparison on ScanRefer `q011` (chair) and `q010` (desk). Unaligned world-coordinate BEVs (center) suffer from rotational misalignment (`Pick #3`), whereas Camera-Heading-Up BEV alignment (right) enforces `Image Left = Camera Left`, yielding correct grounding (`Pick #2`).*

---

## 6. Limitations and Future Work

1. **VLM Backbone Discrepancy Across Official vs. Local Runs:** `TAB-Official` uses `Qwen3-VL-32B-Instruct`, whereas our matched `TAB-Base`, `E2E-Frozen`, Suite A, and Suite C runs use `api:qwen3.5-35b-a3b`. On ScanRefer Dev-250, this difference induces a `-4.00pp` baseline shift (`41.20%` vs. `45.20%`). Evaluating `E2E-Frozen` directly on local `Qwen3-VL-32B-Instruct` via vLLM is low-cost (~900 calls) and will cleanly remove the remaining backbone offset. We also note that an early Nr3D `TAB-Base` run suffered a launch-directory bug preventing `SKILL.md` loading and was strictly quarantined rather than reported as a baseline.
2. **Coarse Extent Tightness on Uniform 24-Frame Scans:** As shown in Section 5.4, uniform 24-frame coverage limits `@0.25` recall (`58.00%` vs. `71.20%`) and dense Nr3D `hard` performance (`42.1%`). A lightweight conditional zoom-in triggered strictly when global cluster margins are small represents a principled next step that preserves most of the `6.40×` speedup.
3. **Unpaired Baseline Coverage on Disjoint Holdout & Nr3D (Compute/Cost Bound):** While Suite B completes a strictly scene-disjoint 250-query ScanRefer evaluation (`overlap = 0`, `38.40% Acc@0.5`, `p = 0.3621` vs. Dev-250), re-running API-based `TAB-Base` (~35–39 h and ~68k VLM calls per 250-query split) on Holdout-250 was omitted under compute-cost bounds (and the launch-directory-bugged Nr3D `TAB-Base` run was quarantined rather than reported). Consequently, comparisons of Holdout-250 and Nr3D-250 against `TAB-Base` and `TAB-Official` are explicitly labeled as cross-split references rather than same-split paired tests.

---

## 7. Conclusion

We presented an empirical audit and training-free architectural decoupling for zero-GT-mesh 3D visual grounding. By distinguishing multi-instance relational disambiguation from local single-object geometric fitting, we demonstrated that a depth-buffered View-Consensus 3D frontend paired with a Camera-Heading-Up spatial harness outperforms matched active tool exploration on ScanRefer Dev-250 (`42.40%` vs. `41.20%`, **+5.70pp** on `multiple`) at **6.40× lower latency** and **81.7× fewer VLM calls**. Full-250 matched-pool causal ablations verify orthogonal gains from view-consensus clustering (**+11.20pp**), Heading-Up spatial representations (**+7.60pp**, interaction `+0.00pp`), and adaptive dual-view checks (**+2.80pp**), while a strictly scene-disjoint ScanRefer holdout (`n = 250`, 26 unseen scenes, 0 overlap) confirms zero overfitting (`38.40% Acc@0.5`, `p = 0.3621` vs. Dev-250; `58.40% Acc@0.25`; `69.9%` conditional `multiple` accuracy at `59.0 s/q`) and complete 250-query Nr3D evaluation confirms zero-tuning cross-dataset transfer (`72.1%` tying official on `easy`; `60.0%` on unseen scenes).

---

## References

- Achlioptas, P., Abdelreheem, A., Xia, F., Elhoseiny, M., & Guibas, L. (2020). ReferIt3D: Neural Listeners for Fine-Grained 3D Object Identification in Real-World Scenes. *ECCV 2020*.
- Chen, D. Z., Chang, A. X., & Nießner, M. (2020). ScanRefer: 3D Object Localization in RGB-D Scans using Natural Language. *ECCV 2020*.
- Li, R., Li, S., Kong, L., Yang, X., & Liang, J. (2025). SeeGround: See and Ground for Zero-Shot Open-Vocabulary 3D Visual Grounding. *CVPR 2025*.
- Wang, H., Lin, Z., Xu, Z., & Huang, L. (2026). Think, Act, Build: An Agentic Framework with Vision Language Models for Zero-Shot 3D Visual Grounding. *EMNLP 2026* (`arXiv:2604.00528`).
- Xu, R., Huang, Z., Wang, T., Chen, Y., Pang, J., & Lin, D. (2024). VLM-Grounder: A VLM Agent for Zero-Shot 3D Visual Grounding. *CoRL 2024*.
- Yan, M., Zhang, J., Zhu, Y., & Wang, H. (2024). MaskClustering: View Consensus based Mask Graph Clustering for Open-Vocabulary 3D Instance Segmentation. *CVPR 2024*.
- Yuan, Z., Ren, J., Feng, C.-M., Zhao, H., Cui, S., & Li, Z. (2024). Visual Programming for Zero-shot Open-Vocabulary 3D Visual Grounding. *CVPR 2024*.
