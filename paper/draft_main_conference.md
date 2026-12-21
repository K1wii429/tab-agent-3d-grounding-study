# Decoupling Active Exploration and Global 3D Spatial Consensus: Diagnosing and Accelerating Zero-GT-Mesh 3D Visual Grounding

## Abstract

How much active exploration does a grounding system need to locate an object in a posed RGB-D sequence? E2E-Frozen clusters masks across a 24-frame base sample, then selects a proposal using camera-aligned views, metric relations and selective verification. On 250 ScanRefer development queries, it replaces 68,143 non-thinking TAB-Base calls with 834 calls including higher-resolution reasoning. Mean latency falls **6.40×** and total tokens **21.5×**, despite **2.22×** more output/thinking tokens.

Acc@0.5 is numerically higher (42.40% vs 41.20%, +1.20pp, scene-bootstrap 95% CI [-5.91, +8.16]pp, exact McNemar p = 0.8043). The 80% power minimum detectable effect is 9.03pp. These data establish neither superiority nor equivalence. Two metrics deteriorate significantly at nominal 5% levels. Acc@0.25 falls from 65.20% to 58.00% (-7.20pp, CI [-14.13, -0.41]pp, p = 0.0300) and mean IoU falls from 0.3977 to 0.3547 (-0.0430, CI [-0.0825, -0.0054], scene sign-flip p = 0.0253). Accuracy at 0.5 on 26 disjoint holdout scenes is 38.40% (Holdout minus Dev -4.00pp, CI [-14.83, +7.65]pp, clustered p = 0.4806). Nr3D instance match reaches 58.40%.

We completed two controls (R1 and R7) and independently recomputed their results. With TAB-Base's main inference limits (`TAB_THINKING=0`, 640px, 1024 max tokens), R1 takes **20.62 s/q** (27.31× faster) and uses **1.68M** tokens (62.05× fewer total, 20.00× fewer output). Acc@0.5 falls to **36.00%**, -5.20pp vs TAB-Base (p = 0.1480) and -6.40pp vs E2E-Frozen (p = 0.0037), including -8.23pp on multiple queries (p = 0.0072).

R7 isolates proposal quality. With identical masks, view consensus gains +10.80pp over AABB-Union at top-14 (p = 0.00027) and retains **48.00% vs 38.80%** Oracle@0.5 at equal candidate counts (`eq_min`, +9.20pp, p = 0.0022). In a separate 12/24/48-frame sweep, consensus recall rises from 37.60% to 46.80% to 54.80% at 0.5 and from 59.60% to 72.80% to 79.20% at 0.25. On multiple queries at 48 frames, consensus reaches 52.53% vs 33.54% (+18.99pp) at 0.5. More views improve coverage, while selection accuracy depends on the reasoning budget. Only R2, a local Qwen3-VL-32B-Instruct comparison, awaits 80 GB cloud execution.

## 1. Introduction

A chair may be visible in several views while its position relative to a desk is clear in only one. An active agent can search the sequence repeatedly, using language feedback to decide where to look next. This couples two decisions that can fail independently. Does the proposal set contain a sufficiently accurate box? Can the model identify it among similar objects?

We study these decisions under a zero-GT-mesh protocol. At inference the system receives a description, calibrated RGB-D observations, camera poses and ScanNet `axisAlignment`. It receives no annotated mesh, instance IDs, ground-truth boxes or pretrained 3D proposals. Pretrained 2D and language models supply perception and reasoning without task-specific fitting. The system can revisit recorded frames, including a fallback search when proposals are absent.

We compare an active TAB-Agent reproduction (Wang et al., 2026) with a pipeline that builds a global set of candidates before asking a vision-language model (VLM) to choose. Holding masks fixed tests the clustering stage. Holding candidates fixed tests whether a camera-oriented map and a metric table help selection. We then trace errors through proposal retention, selection and box completion. This distinction matters because a correct instance choice can still yield a poor box.

The frozen pipeline reduces mean query time **6.40×** on paired Dev-250, but its Acc@0.5 interval spans losses and gains. The estimated changes on multiple and unique queries have opposite signs (§5.2). We report lower Acc@0.25 and mean IoU, the full development history and separate evaluations to account for repeated development on these queries.

We completed R1 and R7 and audited both by independent recomputation. **R1 tests the inference budget.** TAB-Base makes 68,143 non-thinking calls. E2E-Frozen concentrates reasoning in a much smaller number of higher-resolution calls. Matching the main limits to TAB-Base (`TAB_THINKING=0`, 640px, 1024 max tokens) yields 20.62 s/q (27.31× faster) and 1.68M tokens (62.05× fewer total, 20.00× fewer output). R1 scores 36.00% at IoU 0.5, -5.20pp vs TAB-Base (p = 0.1480) and -6.40pp vs v6.3 (p = 0.0037), with the largest loss on multiple queries (-8.23pp vs v6.3, p = 0.0072).

**R7 tests proposal count and coverage.** On shared masks, the top-14 advantage of view consensus over AABB-Union (+10.80pp, p = 0.00027) persists at equal per-query candidate counts (48.00% vs 38.80%, +9.20pp, p = 0.0022). Across 12, 24 and 48 frames, consensus Oracle@0.5 rises from 37.60% to 46.80% to 54.80%, and Oracle@0.25 from 59.60% to 72.80% to 79.20%. AABB-Union stalls on multiple queries, trailing consensus by 18.99pp at 48 frames (33.54% vs 52.53%). This pattern is consistent with consensus keeping nearby instances separate as views accumulate (§5.3). Only the local Qwen3-VL-32B-Instruct control (R2) awaits execution on an 80 GB cloud GPU.

## 2. Related Work

**Data and supervision.** ScanNet supplies posed indoor RGB-D scans and aligned reconstructions (Dai et al., 2017). ScanRefer asks for a localized box (Chen et al., 2020), while ReferIt3D includes fine-grained identification among instances (Achlioptas et al., 2020). BUTD-DETR learns language-conditioned detection (Jain et al., 2022) and ViL3DRel models relations between 3D objects (Chen et al., 2022). Their supervised protocols provide context for the two tasks. We measure both box overlap and instance identity on Nr3D.

**Building a scene representation.** SAM introduced promptable image segmentation (Kirillov et al., 2023). We use concept prompts with SAM 3 (Carion et al., 2025) and Open3D point processing (Zhou et al., 2018). OpenMask3D associates open-vocabulary features with 3D masks (Takmaz et al., 2023). ConceptGraphs and HOV-SG organize observations into object and hierarchical scene graphs for planning and navigation (Gu et al., 2024) (Werby et al., 2024). MaskClustering is a training-free open-vocabulary 3D instance clustering method that builds a voting graph from co-visible 2D masks (Yan et al., 2024). We adapt the idea of dense multi-view containment consensus to sparse views using a single depth-buffered label map per frame and a hard same-frame exclusion rule. R7 compares containment scoring, depth buffering and same-frame exclusion on shared masks (§5.3).

**Grounding and spatial reasoning.** ZSVG3D generates visual programs over 3D proposals (Yuan et al., 2024). SeeGround renders query-dependent views of a point cloud (Li et al., 2025). Transcrib3D translates 3D information into text for reasoning (Fang et al., 2024). LLM-Grounder orchestrates grounding tools (Yang et al., 2024) and Agent3D-Zero explores scenes through selected viewpoints (Zhang et al., 2024). VLM-Grounder combines image stitching, feedback and multi-view projection (Xu et al., 2024). TAB-Agent alternates reasoning and tool use to build evidence over RGB-D frames (Wang et al., 2026). Qwen3-VL provides the model family for the released TAB reference (Bai et al., 2025). SpatialVLM studies spatial reasoning through training (Chen et al., 2024), and VSI-Bench probes spatial memory and reasoning across views (Yang et al., 2025). Our intervention changes which coordinates and views the judge sees at inference.

**Table 1: Published protocol context and inference requirements for selected ScanRefer configurations.** Zero 3D training refers to the grounding stage. Mesh-derived scene clouds count as reconstructed inputs. A dash indicates that the grounding step uses no separate 2D segmenter. “Unspecified” leaves the particular alignment transform open.

| Method family | Representative work | Zero 3D training | Zero GT mesh | Zero pretrained 3D proposals | Perception paradigm | Pose / axisAlignment | 2D Segmenter | Offline vs. Active |
|---|---|---|---|---|---|---|---|---|
| Visual programming | ZSVG3D | Yes | No | No | Programs on detected boxes | Reconstructed scene coordinates | — | Offline proposals |
| Rendered views | SeeGround | Yes | No | No | Point-cloud rendering with proposals | Virtual cameras in scene coordinates | — | Offline cloud, query-selected view |
| RGB-D stitching | VLM-Grounder | Yes | Yes | Yes | Image feedback and projection | Calibrated poses / unspecified | SAM | Active feedback |
| RGB-D tools | TAB-Agent (TAB-Base setup) | Yes | Yes | Yes | Iterative tool calls | Calibrated poses / ScanNet alignment | SAM 3 | Active search |
| RGB-D consensus | E2E-Frozen | Yes | Yes | Yes | Global proposals and camera-relative selection | Calibrated poses / ScanNet alignment | SAM 3 | Offline base scan, conditional revisits |

Published supervised results and zero-shot results under different splits, proposal sources and evaluation protocols are background only. In particular, the 46.4% Acc@0.5 in **TAB paper Table 1** (Wang et al., 2026) is distinct from the 45.20% obtained from released predictions. Only predictions aligned by query can enter our paired tests. Published rates cannot be subtracted from our paired estimates.

## 3. Diagnosing proposal and selection errors

### 3.1 Active baseline

The TAB-Base reproduction corrects cache handling for class names containing slashes and fragile indexing of tool responses. The audited run returned 249 boxes and one missing prediction, counted as a miss. We keep the authors' released predictions separate as TAB-Official. Differences between these runs may reflect model, service and implementation changes.

### 3.2 Viewpoint scarcity and clutter

An earlier exploratory inspection compared 54 multiple-instance TAB-Base failures with zero IoU and 49 successful controls. Only 29/947 inspected failure frames and 27/673 control frames yielded a target box at IoU ≥ 0.5. The failed group contained more competing masks per frame (5.42 vs 3.14). These outcome-selected groups motivate pooling evidence across views. They cannot establish the effect of clutter on an arbitrary query.

### 3.3 Selection with privileged instances

A separate diagnostic projected ground-truth instance points into a first-person view. Requiring at least 30 visible target pixels and one co-visible same-class distractor left 52 of the 54 failures. The model identified 17/52 targets (32.7%, Wilson 95% CI [21.5%, 46.2%]). Uniform guessing with each query's candidate count gives 31.7% in expectation (one-sided Poisson-binomial p = 0.494). Conditioning on failure can induce selection bias. This diagnostic supports testing additional views on the full sample, without estimating general VLM ability or the causal effect of camera alignment. Ground-truth points were confined to this diagnostic.

## 4. Method

![Figure 1. From posed observations to a selected 3D box](figures/fig1_method_architecture.png)

*Figure 1: The frontend groups lifted masks and the backend compares candidates in the camera frame. The diagram illustrates two anchors. The parser accepts up to three. Paired Dev mean latency falls 6.40× and total tokens fall 21.5×. The upper-right hybrid requires both systems and is evaluated separately.*

**Table 2: Frozen pipeline settings for the main path.** The [reproducibility appendix](reproducibility_appendix.md) gives the full manifest and conditional overrides.

| Stage | Parameters | Operation |
|---|---|---|
| Parse | thinking off, 256 tokens | Target, optional synonym and anchors |
| Base scan | `k_frames = 24`, SAM 3 fp16, threshold 0.45 | Lift object masks from posed RGB-D |
| Graph | `max_surface_gap = 0.45 m`, `z_tol = 0.18 m`, `tau_vc = 0.55` | One-sided depth test and average linkage |
| Retention | `base_keep = 10`, `max_clusters = 14`, landmark weight 0.75 | Protect base candidates during expansion |
| Context | 16 anchor frames, up to 12 extra target frames | Landmark evidence and sparse-pool expansion |
| Decision | Direct finalists through 4, otherwise shortlist 2–3 | Verify adaptively from 5 candidates |
| CoreRefine | At most 2 original frames, up to 32 completion views | Bounded geometric update |

### 4.1 Depth-buffered view consensus

We parse the grammatical target, preserve compound nouns and extract segmentable landmarks. For depth pixel $u$ with depth $d$, we lift $dK_d^{-1}\tilde u$ through the depth-to-world pose and the scene alignment, using calibrated color-depth registration for mask membership. We also fuse a colored scene cloud from RGB-D for visualization. The 24 uniformly sampled target frames are the base budget. Fallback scans, landmark views and completion can access additional frames.

For node boxes with lower and upper corners $l_i,h_i$, the minimum AABB surface gap is $g_{ij}=\|\max(0,l_i-h_j,l_j-h_i)\|_2$, with componentwise maxima. We use **`max_surface_gap = 0.45 m`** (legacy configuration key `max_center_gap`). Overlapping boxes have zero gap. The gate applies to individual node pairs.

**Algorithm 1. Depth-Buffered Mutex View-Consensus on the base scan**

```text
Paint each frame's masks large to small over background -1.
Create one node per lifted mask and record its source label and frame.
For each node i and view f
    In its source view use its own local ID.
    Else project up to 256 evenly indexed points through calibration.
    Keep in-frame points passing the depth buffer.
    If visible count v < max(6, floor(0.15 × sampled count)), mark unseen (-2).
    Else take the most frequent foreground ID if its count ≥ floor(0.45 × v).
    Otherwise assign visible background (-1).
For each distinct pair i,j
    Skip shared source frames and gaps above max_surface_gap.
    Count views where both labels ≥ -1 and at least one ≥ 0 as co-visible.
    For positive count, score = equal foreground labels / co-visible views.
Initialize singleton clusters.
Repeat while an eligible merge exists
    Exclude cluster pairs with any source frame in common (mutex).
    Average scores over cross-pairs with positive co-visibility only.
    Require at least one cross-pair with ≥ 2 co-visible views.
    Merge the highest eligible mean above 0.55 minus 1e-6.
Fuse clusters with ≥ 20 points, clean by voxel sampling, SOR and DBSCAN.
Fit min/max boxes and rank by frame count, mean mask score and point count.
If > 6 clusters and ≥ 4 multi-frame clusters, prune single-frame clusters.
```

When a depth map exists, the in-bounds depth projection must have $z_d>0.1$ m and satisfy $d_{\rm obs}\le0.05$ m or $z_d-d_{\rm obs}\le0.18$ m. Missing depth thus permits a vote. Without a depth map only the geometric projection filter applies. Repeated projected pixels count separately. Smaller masks overwrite larger ones in the label map. Even duplicate detections from the same frame remain mutually exclusive throughout clustering. The extra overlap merge is off (`dedup_iou = 0`), so a fragmented instance can survive as several candidates.

Strict cleaning uses 0.02 m voxels, statistical outlier removal (SOR, 20 neighbors, 1.5 standard deviations) and DBSCAN (0.10 m radius, minimum 10 points) when support permits. We use the largest valid component if it has at least 15 points. An empty scan can trigger relaxed segmentation and a 64-frame coarse search. With at most five base candidates, complementary views can add up to three novel candidates. Single-view additions require mean score ≥ 0.50. Expansion protects the ranked base prefix and respects the overall cap. If no candidates remain, active rescue can search the recorded views.

### 4.2 Camera-Heading-Up selection and bounded box completion

**Coordinates.** Let $f$ be the normalized horizontal projection of the aligned color camera's forward axis, $r=(f_y,-f_x)$ and $c$ the camera position. A point at horizontal position $p$ maps to $((p-c)\cdot r,(p-c)\cdot f)$. For a nearly vertical optical axis we use projected camera up, then $(0,1)$ if needed. The heading-up bird's-eye view (BEV) places forward at the top. A numbered first-person frame, an unmasked gallery and a table of bidirectional ranks, distances, dimensions, heights and landmark relations share the same candidate IDs.

**Decision rule.** A single candidate wins directly. Two to four candidates all proceed to the finalist judge (`direct_2` through `direct_4`). For larger pools, Pass 1 ranks up to three IDs. We pad to two when needed and show Pass 2 the finalists in ID order, with wide-context crops, a focused BEV, global ranks and pairwise comparisons. The recorded Pass 1 confidence values are `high`, `medium`, `direct_*` and `none`. Only `high` and `medium` are observed model ratings. The prompt reserves high confidence for an unmistakable target. The parser also accepts `low`, absent in all three frozen runs and R1. Direct and skipped paths use bookkeeping labels, and `none` is a recorded value.

With `dual_view_verify` enabled and at least five clusters, skip the additional check only if `dual_view_always` is false and the high-confidence Pass 1 pick agrees with a valid single-view decision. Otherwise, if a complementary frame exists, screen from that camera independently. Two valid, different picks trigger a two-way decision using both camera images. Agreement or an unavailable alternative leaves the first decision in place.

**Stage 3 (CoreRefine).** For a selected cluster supported by at most two frames, project up to 64 seed points into additional views (`z_tol = 0.25 m`). Re-segment up to 32 selected views. A mask must cover at least 35% of visible seeds, or at least three and 25%, and pass extent and support checks. Require accepted views to cover at least 42% of those selected and at least three usable clouds. With four or more usable clouds, vote in 0.04 m voxels, retaining voxels supported by at least $\max(2,\operatorname{round}(0.28n))$ views or supported by the original cloud when sufficiently populated. Clean the fused points and fit a new AABB $B'$.

For initial box $B$, let $V$ be volume, $A$ horizontal area and $s$ side lengths. Replace $B$ by $B'$ only if all support checks pass and
$$
0.90\le V(B')/V(B)\le 2.5,\quad A(B')/A(B)\le 2.2,\quad
s'_j\ge0.85s_j\ \forall j,\quad R(B')\ge0.80.
$$
Here $R$ is the fraction of original points inside the new box padded by 0.08 m. For fewer than 15 points it is the indicator of box IoU ≥ 0.30. These bounds use `vol_ratio ∈ [0.90, 2.5]`, `max_xy_ratio = 2.2` and `no_floor_ground = True`. Keep the original on rejection. Active rescue after a failed search is a separate path.

### 4.3 Diagnostic Complementarity Probe: Dual-Paradigm Geometric Overlap

We compare the active box $T$ with the consensus box $E$ offline. For valid boxes define $u=\operatorname{IoU}(T,E)$. Geo-Refine returns $T$ for $u<0.30$, the componentwise mean of centers and sizes for $0.30\le u<0.50$, and $E$ for $u\ge0.50$. Use the sole valid box when only one exists and score two invalid boxes as a miss. This Dev-only probe requires both predictions. Serial time sums their latencies and ideal concurrent time is bounded below by $\max(T_{\rm tab},T_{\rm e2e})$ before overhead. No Holdout-250 validation is available.

## 5. Experiments

### 5.1 Evaluation protocols and inference settings

**Splits.** ScanRefer Dev-250 contains 92 unique and 158 multiple queries from 115 scenes. Holdout-250 has 99 unique and 151 multiple queries from 26 scenes disjoint from Dev. Nr3D-250 covers 99 scenes, with **210 queries** in scenes overlapping ScanRefer Dev-115 and **40 queries** in **18 completely unseen scenes** relative to Dev. These latter scenes also occur in Holdout. “Unseen” refers only to the named splits.

**Inference confound (DA-C1).** TAB-Base and E2E-Frozen use the same `qwen3.5-35b-a3b` API model. TAB-Base exports `TAB_THINKING=0`, `TAB_IMG_MAX_SIDE=640`, `TAB_API_MAX_TOKENS=1024`. E2E-Frozen exports `TAB_THINKING=1`, `TAB_IMG_MAX_SIDE=1024`, `TAB_API_MAX_TOKENS=4096` for main reasoning. Parsing overrides thinking/max tokens to 0/256. Single-cluster verification specifies 0/128 when enabled and is gated off here. Temperature and multi-image exports also differ (appendix). The completed R1 control applies the TAB-Base thinking, resolution, token and forced multi-image settings to the consensus pipeline and records exclusive stage timings and peak VRAM. R1 fixes temperature at zero. The baseline launcher leaves it unset. R1 therefore tests the joint budget change without isolating each setting. R7 separately tests clustering and frame coverage on base scans. Both controls were independently recomputed. Only R2 (local `Qwen/Qwen3-VL-32B-Instruct`) awaits 80 GB cloud execution.

**Scoring.** Accuracy at threshold $t$ is the fraction with 3D box IoU ≥ $t$. Missing predictions count as zero. Oracle recall at $t$ uses the best candidate in the specified pool. We recompute box IoUs in float64. Stored pre-refine and oracle scores retain their archived precision. For ReferIt3D-Mesh-ID, let $G_i$ be the ordered, axis-aligned scene instance boxes, $c$ a box center and $m=\max_i\operatorname{IoU}(B,G_i)$. For prediction $B$ assign
$$
\hat i(B)=
\begin{cases}
-1 & \text{invalid prediction or empty scene list},\\
\min\arg\max_i\operatorname{IoU}(B,G_i) & m>0,\\
\min\arg\min_i\|c(B)-c(G_i)\|_2 & m=0.
\end{cases}
$$
A valid box has six finite center and size coordinates, positive side lengths and finite positive volume. A match requires equality with the target object ID. Strict comparisons retain the first tied index. The evaluator alone accesses the mesh for this metric. A closest-center match can occur even at zero IoU.

**Uncertainty.** Binary paired tests use exact two-sided McNemar p-values on discordant queries. We bootstrap whole scenes with replacement, retaining paired observations within scenes, for 95% intervals. Continuous paired tests use scene-level sign flips. Resampling uses 10,000 replicates and seed 42. McNemar and the approximate 80% power minimum detectable effects (MDEs, two-sided α = 0.05, observed discordance) ignore within-scene dependence. Suite A reports two Holm families. Other p-values are nominal. We have no independent repeat-run estimate of API variance.

### 5.2 Paired Dev-250 results, costs and R1 stage profiling

**Table 3: Same-query Dev-250 results.** TAB-Official uses released predictions from Qwen3-VL-32B-Instruct. Latencies are seconds per query. A dash denotes unavailable measurements.

| System | Acc@0.5 | Acc@0.25 | mIoU | unique@0.5 | multiple@0.5 | Mean / median / p95 |
|---|---|---|---|---|---|---|
| TAB-Official | 45.20% | 71.20% | 0.4213 | 56.52% | 38.61% | — |
| TAB-Base | 41.20% | 65.20% | 0.3977 | 57.61% | 31.65% | 563.1 / 513.6 / 988.4 |
| E2E-Frozen (v6.3) | 42.40% | 58.00% | 0.3547 | 51.09% | 37.34% | 88.0 / 64.8 / 223.8 |
| R1 (aligned: t=0, 640px, 1024) | 36.00% | 52.80% | 0.3154 | 47.83% | 29.11% | 20.62 / 21.05 / 31.79 |

**Table 4: Paired Dev differences (first minus second).** Entries are hit counts or means. Wins/losses count discordant queries. Differences use unrounded rates. Intervals are scene-bootstrap 95% CIs. We use paired scene sign flips for mIoU and exact McNemar tests for binary endpoints.

| Comparison | Endpoint | First / second | Difference | Wins/losses | 95% CI | p | MDE |
|---|---|---|---|---|---|---|---|
| E2E-Frozen vs TAB-Base | Acc@0.5 | 106 / 103 | +1.20pp | +34/-31 | [-5.91, +8.16]pp | 0.8043 | 9.03pp |
| E2E-Frozen vs TAB-Base | multiple@0.5 | 59 / 50 | +5.70pp | +27/-18 | [-3.27, +14.10]pp | 0.2327 | 11.89pp |
| E2E-Frozen vs TAB-Base | unique@0.5 | 47 / 53 | -6.52pp | +7/-13 | [-16.87, +3.92]pp | 0.2632 | 13.62pp |
| E2E-Frozen vs TAB-Base | Acc@0.25 | 145 / 163 | -7.20pp | +22/-40 | [-14.13, -0.41]pp | 0.0300 | 8.82pp |
| E2E-Frozen vs TAB-Base | mIoU | 0.3547 / 0.3977 | -0.0430 | — | [-0.0825, -0.0054] | 0.0253 | — |
| R1 vs TAB-Base | Acc@0.5 | 90 / 103 | -5.20pp | +28/-41 | [-12.77, +2.11]pp | 0.1480 | 9.31pp |
| R1 vs TAB-Base | multiple@0.5 | 46 / 50 | -2.53pp | +20/-24 | [-11.43, +5.73]pp | 0.6516 | 11.76pp |
| R1 vs TAB-Base | unique@0.5 | 44 / 53 | -9.78pp | +8/-17 | [-22.45, +2.17]pp | 0.1078 | 15.23pp |
| R1 vs TAB-Base | Acc@0.25 | 132 / 163 | -12.40pp | +20/-51 | [-19.68, -5.56]pp | 0.0003 | 9.44pp |
| R1 vs TAB-Base | mIoU | 0.3154 / 0.3977 | -0.0823 | — | [-0.1224, -0.0436] | 0.0001 | — |
| R1 vs E2E-Frozen | Acc@0.5 | 90 / 106 | -6.40pp | +6/-22 | [-10.89, -2.09]pp | 0.0037 | 5.93pp |
| R1 vs E2E-Frozen | multiple@0.5 | 46 / 59 | -8.23pp | +4/-17 | [-13.92, -2.76]pp | 0.0072 | 8.13pp |
| R1 vs E2E-Frozen | unique@0.5 | 44 / 47 | -3.26pp | +2/-5 | [-9.78, +2.41]pp | 0.4531 | 8.06pp |
| R1 vs E2E-Frozen | Acc@0.25 | 132 / 145 | -5.20pp | +11/-24 | [-10.04, -0.41]pp | 0.0410 | 6.63pp |
| R1 vs E2E-Frozen | mIoU | 0.3154 / 0.3547 | -0.0393 | — | [-0.0687, -0.0101] | 0.0093 | — |

For E2E-Frozen vs TAB-Base at 0.5, three net additional hits mask 65 changed outcomes. The sample has insufficient power to establish superiority at the observed difference. Both subgroup intervals cross zero. **Acc@0.25 and mIoU deteriorate significantly** at nominal α = 0.05. Against TAB-Official, the Acc@0.5 difference is -2.80pp (+30/-37, CI [-9.69, +3.81]pp, p = 0.4638). This comparison also changes the backbone.

R1 loses 16 net hits against E2E-Frozen, 13 on multiple queries. Against TAB-Base the -5.20pp estimate at 0.5 remains uncertain (p = 0.1480). R1 vs TAB-Official gives -9.20pp at 0.5 (+27/-50, CI [-16.81, -1.98]pp, p = 0.0117).

**Table 5: Chronological development history.** Comparable indicates full Dev coverage. Partial and smoke evaluations cover different query subsets.

| Version | n | Acc@0.5 | Acc@0.25 | mIoU | Mean s/query | Comparable |
|---|---:|---:|---:|---:|---:|---|
| v2.1 | 250 | 33.20% | 46.40% | 0.2904 | 34.4 | Yes |
| v3.1 [partial, n=151] | 151 | 23.84% | 49.01% | 0.2649 | 46.6 | No |
| v4.3 | 250 | 38.80% | 54.00% | 0.3357 | 52.7 | Yes |
| v5.2 | 250 | 39.20% | 56.00% | 0.3433 | 64.2 | Yes |
| v6.0 | 250 | 38.00% | 52.40% | 0.3203 | 75.1 | Yes |
| v6.1 | 250 | 40.00% | 54.40% | 0.3297 | 66.5 | Yes |
| v6.2 | 250 | 37.20% | 54.80% | 0.3288 | 67.4 | Yes |
| v6.3 | 250 | 42.40% | 58.00% | 0.3547 | 88.0 | Yes |
| v6.4 [smoke, n=16] | 16 | 43.75% | 43.75% | 0.3173 | 134.5 | No |

At 0.5, v6.2 vs TAB-Official gives -8.00pp (+25/-45, CI [-15.13, -0.90]pp, p = 0.0225). The subsequent v6.3 vs v6.2 comparison gives +5.20pp (+16/-3, CI [+1.71, +8.79]pp, p = 0.0044). Selecting v6.3 after repeated Dev inspection creates winner's-curse risk. These tests do not correct for development decisions.

**Table 6: Recorded usage and price sensitivity for 250 queries per run.** Each C column gives weighted input-token equivalents followed by the savings factor relative to TAB-Base (Dev). Holdout and Nr3D ratios are cross-split accounting references only. Compute-sum adds query durations. Wall-clock spans run start to successful exit.

| Run | Calls | T_in | T_out | T_total | C(r=1) | C(r=4) | C(r=6) | Compute-sum h | Wall-clock h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TAB-Base (Dev) | 68,143 | 103,023,026 | 1,317,957 | 104,340,983 | 104,340,983 / 1.00× | 108,294,854 / 1.00× | 110,930,768 / 1.00× | 39.1023 | — |
| E2E-Frozen (Dev) | 834 | 1,923,839 | 2,925,265 | 4,849,104 | 4,849,104 / 21.52× | 13,624,899 / 7.95× | 19,475,429 / 5.70× | 6.1126 | 6.6539 |
| R1 (Dev, aligned) | 890 | 1,615,618 | 65,909 | 1,681,527 | 1,681,527 / 62.05× | 1,879,254 / 57.63× | 2,011,072 / 55.16× | 1.4319 | — |
| E2E-Frozen (Holdout) | 804 | 1,826,484 | 2,570,769 | 4,397,253 | 4,397,253 / 23.73× | 12,109,560 / 8.94× | 17,251,098 / 6.43× | 4.0939 | 4.8169 |
| E2E-Frozen (Nr3D) | 899 | 2,113,570 | 3,230,187 | 5,343,757 | 5,343,757 / 19.53× | 15,034,318 / 7.20× | 21,494,692 / 5.16× | 5.8744 | 6.4653 |

On paired Dev, the ratio of mean latencies is **6.40×** and the ratio of medians is **7.93×**. E2E-Frozen uses **81.7× fewer calls** (834 vs 68,143) and **53.6× fewer input tokens** (1.92M vs 103.02M), but **2.22× more output/thinking tokens** (2.93M vs 1.32M). Total use falls **21.52×** (4.85M vs 104.34M). With `C(r) = T_in + r * T_out`, where $r$ is the output/input unit price ratio, savings fall to **7.95×** at $r=4$ and **5.70×** at $r=6$. These are usage scenarios. Separate reasoning counts, failed-attempt charges and invoices are unavailable.

**R1 profiling.** R1 uses 890 calls, slightly more than E2E-Frozen's 834, yet consumes only 65,909 output tokens (20.00× fewer than TAB-Base). At 20.62 s/q, R1 is 27.31× faster than TAB-Base and 4.27× faster than E2E-Frozen. The log lacks dated run bounds, so 1.4319 h measures summed query time only.

**Table 7: R1 exclusive stage times on Dev-250.** Shares divide each mean by the mean query total. The residual covers unattributed time. Total quantiles come from per-query totals. Peak VRAM per query on an RTX 3090 (24 GB) averaged **2,063.9 MB** and reached **3,057.7 MB**.

| Stage | Mean (s) | Share | p50 (s) | p95 (s) |
|---|---:|---:|---:|---:|
| SAM 3 | 10.800 | 52.38% | 10.922 | 18.693 |
| Reasoning API | 3.949 | 19.15% | 4.505 | 6.667 |
| Unattributed | 3.026 | 14.68% | 2.403 | 7.375 |
| Fusion / BEV | 1.148 | 5.57% | 1.127 | 2.150 |
| Parsing API | 0.705 | 3.42% | 0.700 | 0.820 |
| VC clustering | 0.660 | 3.20% | 0.327 | 2.443 |
| CoreRefine | 0.330 | 1.60% | 0.000 | 1.684 |
| Query total | 20.619 | 100.00% | 21.047 | 31.791 |

SAM 3 accounts for over half the aligned run (Figure 6a). Historical runs lack equivalent profiles. R1 retains an Oracle@0.5 hit on 49/92 unique and 84/158 multiple queries, compared with 48/92 and 84/158 for E2E-Frozen (Table 11). With the same multiple oracle count, conditional pre-refine accuracy falls from 58/84 (69.0%) to 45/84 (53.6%). Across Dev, `pass1_conf=high` falls from 91 to 34 and `dual_view_triggered` rises from 104 to 149, with 79 disagreements in R1. These shifts implicate the selection step. Equal aggregate oracle counts alone cannot establish identical candidate sets.

### 5.3 Suite A and R7 matched-mask component ablation and frame scaling

**Table 8: Paired Suite A contrasts on Dev-250.** A2 measures oracle recall at 0.5, A1 and A0 measure accuracy at 0.5. The first condition minus the second defines each change. Holm-3 and Holm-7 use the families specified below. The separate completion contrast belongs to neither family.

| Contrast | First vs second | Change | Scene-bootstrap 95% CI | Wins/losses | Raw p | Holm-3 | Holm-7 |
|---|---|---|---|---|---|---|---|
| A2 VC vs AABB-Union | 50.40% vs 39.20% | +11.20pp | [+5.66, +16.87]pp | +39/-11 | 0.0000902 | 0.00027 | 0.00063 |
| A1 `hbev_notbl vs world_notbl` | 33.60% vs 30.80% | +2.80pp | [-0.90, +6.55]pp | +14/-7 | 0.1892 | — | 0.3785 |
| A1 `world_tbl vs world_notbl` | 35.60% vs 30.80% | +4.80pp | [+0.81, +8.54]pp | +20/-8 | 0.0357 | — | 0.1428 |
| A1 `hbev_tbl vs world_tbl` | 38.40% vs 35.60% | +2.80pp | [-0.81, +6.30]pp | +15/-8 | 0.2100 | — | 0.3785 |
| A1 `hbev_tbl vs hbev_notbl` | 38.40% vs 33.60% | +4.80pp | [+0.41, +9.16]pp | +22/-10 | 0.0501 | — | 0.1503 |
| A1 `hbev_tbl vs world_notbl` | 38.40% vs 30.80% | +7.60pp | [+2.98, +12.10]pp | +27/-8 | 0.0019 | 0.0038 | 0.0113 |
| A0 dual vs single view, pre-refine | 41.60% vs 38.80% | +2.80pp | [+0.81, +5.31]pp | +7/-0 | 0.0156 | 0.0156 | 0.0781 |
| A0 CoreRefine vs pre-refine dual | 42.40% vs 41.60% | +0.80pp | [+0.00, +2.05]pp | +2/-0 | 0.5000 | — | — |

**A2.** On identical 24-frame SAM 3 masks, the top-14 oracle improves under view consensus. Mean oracle IoU rises from 0.3818 to 0.4408. The methods return different mean cluster counts (5.956 vs 6.604), so the common cap leaves a potential candidate-count effect. A2 evaluates clustering as a whole.

**A1.** The 2×2 design crosses world versus heading-up BEV with absence versus presence of a metric table on a frozen pool. Averaging each factor's two simple effects gives a pooled table effect of +4.80pp (CI [+1.49, +8.11]pp, scene sign-flip p = 0.0089) and a pooled heading-up effect of +2.80pp (CI [+0.20, +5.36]pp, p = 0.0643). The bootstrap interval and permutation test use different reference distributions. The difference of the two heading effects is +0.00pp (CI [-5.11, +5.04]pp). We observe no clear interaction. The wide interval allows meaningful interaction in either direction.

**A0 and multiplicity.** On the frozen selection path, dual-view verification adds seven hits before completion. The audit uses the recorded pre-refine miss for the missing single-view score on the empty pool at index 57. All three Holm-Bonferroni adjusted p-values in `primary_3_confirmatory` are below 0.05. In `displayed_7_family`, adding all four A1 simple effects leaves only A2 and A1 combined below 0.05. Evidence for dual-view verification depends on the family. The three experiments use different controls and their effects cannot be summed.

![Figure 2. Clustering, spatial representation and verification](figures/fig2_suite_a_causal_ablations.png)

*Figure 2: (a) Same-mask oracle recall at 0.5 and 0.25. (b) The frozen-pool factorial comparison for all 250 and 179 directional queries, with interaction +0.00pp, CI [-5.11, +5.04]pp. (c) Single-view and dual-view decisions before completion, then CoreRefine. Displayed p-values are unadjusted.*

**R7 matched masks.** We reran the 24-frame base scan with cached parses, sharing masks across five clustering variants. There was no fallback or frame expansion. Eight queries produced no masks and count as misses. For each query, `eq_min` truncates every ranked list to the shortest available list under the common cap. This removes the advantage of returning more candidates.

**Table 9: R7 component ablation on Dev-250 at 24 frames.** The first four rates are Oracle@0.5. Clusters are mean counts per query. The last two columns give VC-Full minus each comparator in pp, with scene-bootstrap 95% CI and nominal exact McNemar p.

| Variant | Top-14 | `eq_min` | `at_k5` | `at_k10` | Clusters | Top-14 Δ [CI], p | `eq_min` Δ [CI], p |
|---|---:|---:|---:|---:|---:|---|---|
| `aabb_union` | 39.20% | 38.80% | 36.00% | 39.20% | 6.304 | +10.80 [+5.23, +16.55], 0.00027 | +9.20 [+3.57, +14.94], 0.0022 |
| `vc_containment` | 48.00% | 46.80% | 42.40% | 47.20% | 9.348 | +2.00 [-1.20, +5.58], 0.2668 | +1.20 [-1.65, +4.33], 0.5488 |
| `vc_no_depth` | 49.20% | 46.40% | 44.00% | 48.40% | 9.516 | +0.80 [-1.81, +3.61], 0.7539 | +1.60 [-0.77, +4.22], 0.2891 |
| `vc_no_mutex` | 49.60% | 47.60% | 45.20% | 49.60% | 8.716 | +0.40 [-1.26, +2.21], 1.0000 | +0.40 [-1.65, +2.50], 1.0000 |
| `vc_full` | 50.00% | 48.00% | 45.60% | 49.60% | 9.400 | — | — |

VC-Full gains **+10.80pp** over AABB-Union at top-14 (+40/-13, p = 0.00027). With counts equalized, it retains **+9.20pp** (+38/-15, p = 0.0022). The strongest evidence favors the consensus graph as a whole. Removing the same-frame exclusion or depth buffer, or substituting containment scoring, costs 0.40–2.00pp at top-14. All three contrasts favor VC-Full under both budgets, but their intervals include zero. The data cannot resolve their individual contributions.

**Table 10: R7 frame scaling on Dev-250 (`k_frames ∈ {12, 24, 48}`).** Each budget uses a separate base scan. The two methods share masks within a budget. All overlap measures use the best top-14 proposal, except `eq_min`, which equalizes the two list lengths per query. Masks and clusters are means per query.

| Frames | Variant | Oracle@0.5 | Oracle@0.25 | mIoU | unique@0.5 | multiple@0.5 | `eq_min`@0.5 | Masks | Clusters |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | `vc_full` | 37.60% | 59.60% | 0.3557 | 35.87% | 38.61% | 36.40% | 23.008 | 6.180 |
| 12 | `aabb_union` | 32.80% | 59.20% | 0.3304 | 36.96% | 30.38% | 31.60% | 23.008 | 5.860 |
| 24 | `vc_full` | 46.80% | 72.80% | 0.4323 | 43.48% | 48.73% | 44.40% | 45.220 | 9.932 |
| 24 | `aabb_union` | 37.60% | 63.20% | 0.3760 | 43.48% | 34.18% | 37.20% | 45.220 | 6.528 |
| 48 | `vc_full` | 54.80% | 79.20% | 0.4803 | 58.70% | 52.53% | 53.60% | 91.088 | 14.052 |
| 48 | `aabb_union` | 42.40% | 68.40% | 0.4073 | 57.61% | 33.54% | 42.00% | 91.088 | 7.536 |

**Paired VC-Full transitions.** At IoU 0.5, 24 vs 12 frames adds +9.20pp (+36/-13, CI [+3.73, +14.47]pp, p = 0.0014), 48 vs 24 adds +8.00pp (+33/-13, CI [+2.39, +13.77]pp, p = 0.0045) and 48 vs 12 adds +17.20pp (+52/-9, CI [+11.24, +23.22]pp, p = 1.80 × 10⁻⁸). At IoU 0.25 the corresponding gains are +13.20pp, +6.40pp and +19.60pp (all p < 0.002). The separate 24-frame sweep and component runs yield 117 and 125 VC-Full hits at 0.5, respectively. Both measure base scans. The full E2E-Frozen pipeline can revisit frames and retains 132 oracle hits (Table 11).

**Coverage and instance separation.** More frames improve consensus coverage at both thresholds. On multiple queries, AABB-Union changes little from 24 to 48 frames (34.18% to 33.54%), while VC-Full reaches 52.53% (+18.99pp vs AABB-Union, +36/-6, CI [+10.94, +27.21]pp, p = 2.83 × 10⁻⁶). This supports the hypothesis that cross-view agreement reduces erroneous merges in denser scans. Oracle gains measure available proposals and leave the final selection problem open.

![Figure 6. R1 stage profiling and R7 frontend controls](figures/fig6_r1_and_r7_controls.png)

*Figure 6: (a) R1 exclusive mean stage times and shares of query time, with mean and maximum per-query peak VRAM. Speed and token ratios use TAB-Base. (b) R7 Oracle@0.5 on identical 24-frame masks at top-14 and equal per-query candidate counts. Labels compare VC-Full with AABB-Union using nominal exact McNemar tests. (c) Separate base-scan sweep at 12, 24 and 48 frames. Solid and dashed curves show VC-Full and AABB-Union, respectively. Endpoint labels give 48-frame recall.*

### 5.4 Where localization fails

**Table 11: E2E-Frozen pre-refine outcomes and subsequent threshold crossings at 0.5.** Conditional accuracy divides pre-refine hits by retained oracle hits. Backend misses, top-14 losses, coarse extents, misses below 0.25 and empty pools are mutually exclusive. The final two columns describe updates to the same queries.

| Split and group | Pre hits / oracle | Backend misses | Top-14 loss | Coarse extent | Below 0.25 | Empty | CoreRefine rescues | Final hits / all |
|---|---|---:|---:|---:|---:|---:|---|---|
| Dev unique | 46/48 (95.8%) | 2 | 0 | 24 | 20 | 0 | +1 (idx = 101) | 47/92 |
| Dev multiple | 58/84 (69.0%) | 26 | 6 | 34 | 33 | 1 | +1 (idx = 1) | 59/158 |
| Holdout unique | 45/51 (88.2%) | 6 | 0 | 27 | 20 | 1 | 0 | 45/99 |
| Holdout multiple | 50/73 (68.5%) | 23 | 2 | 38 | 38 | 0 | +1 (idx = 88) | 51/151 |

A backend miss has a retained oracle hit but a failed pre-refine selection. Thus 58 + 26 = 84 on Dev multiple and 50 + 23 = 73 on Holdout multiple. Top-14 loss means a raw oracle hit vanished after retention. Among the remaining nonempty misses, coarse extent means best IoU in [0.25, 0.50), and below 0.25 means even the loose criterion failed. The latter group and empty pools limit loose-threshold recall. Coarse boxes can still pass at 0.25. We cannot attribute the paired deficit to frame count alone.

CoreRefine moves Dev from 104 to 106 hits and Holdout from 95 to 96, with no downward crossings on either split. Separately, active search `rescue_triggered / succeeded` counts are Dev 1/0, Holdout 1/0 and Nr3D 4/3. Success here records a recovered prediction. No paired run disables active rescue, so its effect on accuracy is unknown.

![Figure 3. Dev time and pre-refine error partitions](figures/fig3_scanrefer_pareto_and_errors.png)

*Figure 3: (a) Dev Acc@0.5 against log-scaled mean latency, including aligned R1 (thinking off, 640px, 36.00% at 20.62 s/q) and E2E-Frozen (42.40% at 88.0 s/q), with summed times for hybrids and separate released and TAB paper Table 1 reference lines. The frontier joins displayed observations only. (b) Mutually exclusive pre-refine outcomes. Gray combines misses below 0.25 and empty pools. Labels give pre-refine hits divided by oracle hits. Each “+1 ref” marks one subsequent CoreRefine rescue.*

### 5.5 Suite B. Scene-disjoint ScanRefer Holdout-250

**Table 12: Unpaired E2E-Frozen splits and scene dependence of Acc@0.5.** ICC is the one-way ANOVA intraclass correlation. DEFF is the design effect and N_eff the effective query count.

| Split | Scenes | Acc@0.5 | Acc@0.25 | mIoU | unique@0.5 | multiple@0.5 | ICC | DEFF | N_eff |
|---|---:|---|---|---|---|---|---:|---:|---:|
| Dev | 115 | 42.40% | 58.00% | 0.3547 | 51.09% | 37.34% | -0.012 | 1.00 | 250.0 |
| Holdout | 26 | 38.40% | 58.40% | 0.3477 | 45.45% | 33.77% | 0.158 | 2.36 | 106.0 |

We use $\mathrm{DEFF}=1+(\bar m-1)\max(0,\mathrm{ICC})$ with mean queries per scene $\bar m$ and $N_{\rm eff}=n/\mathrm{DEFF}$. The primary comparison independently resamples scenes within each split. Holdout minus Dev is **-4.00pp** (96 vs 106 hits, 95% CI [-14.83, +7.65]pp, centered two-sided bootstrap **p = 0.4806**). The earlier i.i.d. result (z = -0.911, p = 0.3621) ignores scene clustering. The wide interval leaves substantial degradation plausible.

Of the holdout scenes, 18 also occur in Nr3D (42.86%, n = 182 queries). The eight unseen in both Dev and Nr3D score 26.47% (n = 68). Overlap minus unseen is +16.39pp query-weighted (CI [-0.85, +33.56]pp, scene permutation p = 0.1260) and +16.84pp scene-weighted (43.48% vs 26.65%, CI [+0.37, +33.68]pp, scene permutation p = 0.0959). Permuting whole-scene labels preserves group sizes and assumes exchangeability. Bootstrap intervals quantify sampling variation within the observed groups. With only eight scenes in the smaller group, both estimates are imprecise and overlap is observational.

One `no_clusters` case counts as a miss. Four transient read timeouts recovered through automatic retries. Mean latency was 59.0 s/query versus 88.0 on Dev. Holdout wall-clock exceeded summed query durations by about 43.4 minutes. Fewer calls and output tokens, scene reuse and service variability could affect elapsed time. The logs cannot allocate the difference to individual stages or retries. No paired TAB-Base run exists here.

### 5.6 Suite C. Nr3D transfer without retuning

**Table 13: Nr3D instance identification and localization.** Match columns use ReferIt3D-Mesh-ID. IoU columns use the target box directly. The last two columns describe E2E-Frozen proposals and parsed explicit anchors.

| Group | n | Official match | Frozen match | Official IoU≥0.5 | Frozen IoU≥0.5 | Raw pool >14 | Explicit anchors |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 250 | 68.00% | 58.40% | 31.60% | 23.20% | — | — |
| Easy | 136 | 72.06% | 72.06% | 30.88% | 27.94% | 4.4% | 75.0% |
| Hard | 114 | 63.16% | 42.11% | 32.46% | 17.54% | 16.7% | 77.2% |
| View-dependent | 96 | 62.50% | 56.25% | 33.33% | 27.08% | 8.3% | 76.0% |
| View-independent | 154 | 71.43% | 59.74% | 30.52% | 20.78% | 11.0% | 76.0% |
| Dev overlap | 210 | 68.57% | 58.10% | 31.90% | 22.86% | — | — |
| Unseen relative to Dev | 40 | 65.00% | 60.00% | 30.00% | 25.00% | — | — |

E2E-Frozen matches 146/250 instances (Wilson 95% CI [52.21%, 64.34%]) versus 170/250 for TAB-Official. Acc@0.25 is 44.40% vs 57.20% and mIoU is 0.2486 vs 0.3196. The 58 IoU≥0.5 hits and 146 instance matches are marginal counts. We lack per-query mesh decisions for a new paired test. The alignment audit found `duplicate_official_keys = 2`. It uses the last exact key and falls back to the first normalized key.

The hard group's `raw_gt_14_trunc_rate` is 16.7%, nearly four times the easy group's 4.4%. This measures raw count above the cap, without showing which target was lost. The instance-match gap relative to TAB-Official is larger for view-independent than view-dependent queries (-11.69pp vs -6.25pp). Raw overflow is also more frequent (11.0% vs 8.3%). Both groups have nonempty anchor lists throughout, including defaults, and approximately 76% contain explicit anchors. These fields measure presence only. They cannot establish correct landmark detection or explain the gap causally.

![Figure 4. Nr3D identification and recorded API usage](figures/fig4_nr3d_and_cost_ledger.png)

*Figure 4: (a) Official instance match with Wilson 95% error bars. “No Observed Drop (n=40)” compares 60.0% on unseen queries (CI [44.60%, 73.65%]) with 58.1% on Dev-overlap queries. This small sample cannot establish equivalence. (b) VLM calls on a log scale. (c) Grouped log-scale bars for Input vs Output/Thinking tokens. Only Dev has paired TAB-Base usage.*

### 5.7 Negative VLM Arbitration Lessons

An earlier Dev probe asked a VLM to arbitrate 116 low-overlap pairs from TAB-Base and v2.1. Within this subset the marginal hit-rate ratio favored TAB-Base by **4.1:1**. The geometric policy kept TAB-Base on these pairs and achieved 45.60% overall. Substituting a box-only judge reduced overall accuracy to 43.60%. Requiring crop evidence against the incumbent before switching yielded 44.00%.

Under this asymmetry, even a modest rate of switching away from correct active predictions can erase the gain from fixing rarer errors. A visually plausible crop also gives limited evidence about depth extent. The uncalibrated judge had no explicit estimate of the conditional risk of switching. This explanation is a hypothesis about v2.1. The same arbitration experiment has not been run for v6.3.

### 5.8 Diagnostic Dual-Paradigm Geometric Overlap Probe

**Table 14: Offline Dev-only policy changes with TAB-Base and v6.3.** The first three rows change only the high-overlap branch. The last averages all valid pairs.

| Policy | High-overlap choice | Acc@0.5 | Acc@0.25 | mIoU |
|---|---|---:|---:|---:|
| `standard_e2e` | E2E | 46.80% | 66.40% | 0.3994 |
| `swap_tab` | TAB | 42.00% | 65.60% | 0.3999 |
| `swap_avg` | Mean | 44.00% | 66.40% | 0.4023 |
| `always_avg` | Mean | 35.60% | 56.40% | 0.3415 |

With the standard policy, the high, middle and low branches contribute 84/123, 8/21 and 25/104 hits respectively. Neither of the two unavailable pairs scores a hit. For thresholds (0.20, 0.40), (0.25, 0.45), (0.30, 0.50), (0.35, 0.55) and (0.40, 0.60), v6.3 Acc@0.5 is respectively 46.40%, 46.80%, 46.80%, 45.60% and 46.00%. The preferred policy depends on the metric.

At (0.30, 0.50), Geo-Refine vs TAB-Base gives +5.60pp for v6.3 (117/250, +17/-3, CI [+2.02, +9.47]pp, exact McNemar p = 0.0026) and +4.40pp for v2.1 (114/250, +13/-2, CI [+1.22, +8.30]pp, p = 0.0074). Both hybrids score 64.13% (59/92) on unique queries. They share 57 hits, with v2.1-only indices [24, 52] and v6.3-only indices [28, 137]. The tests are exploratory given the Dev policy sweep. The probe has no Holdout validation.

### 5.9 Qualitative visualization

The chair description uses “furthest to the left” and the desk description adopts the viewpoint of someone entering the room. Keeping camera forward at the top makes the relevant left/right ordering easier to inspect. These examples illustrate the coordinate change. Table 8 estimates its average effect.

![Figure 5. A chair and a desk in first-person and overhead views](figures/fig5_qualitative_heading_bev.png)

*Figure 5: ScanRefer q011 (chair, top) and q010 (desk, bottom). Left shows the first-person view. The world BEV (center) selects #3 in both cases. The heading-up BEV (right) selects the target #2, with E2E IoUs of 0.731 and 0.575 respectively.*

## 6. Limitations and broader impact

### 6.1 Limitations and pending control

R1 clarifies the inference trade-off (DA-C1). The consensus pipeline replaces many low-budget calls with fewer calls and spends more on each main decision in E2E-Frozen. Reducing that budget preserves the latency advantage but lowers accuracy, especially on multiple queries. Jointly changing thinking, resolution and token limits leaves their separate effects unresolved. TAB-Official also uses a different backbone. **Only R2** remains prepared and pending 80 GB cloud execution. It will evaluate local `Qwen/Qwen3-VL-32B-Instruct` through vLLM on Dev and Nr3D.

R7 shows that the consensus advantage survives equal candidate counts and that 24 frames limit base-scan coverage. The widening multiple-query gap is consistent with fewer erroneous merges, although the sweep does not count merge errors directly. Neither control fully explains lower Dev Acc@0.25 or poor box tightness on hard Nr3D queries. Holdout and Nr3D lack paired TAB-Base baselines. Holdout contains only 26 scenes (DEFF = 2.36), and repeated Dev selection may favor optimistic estimates.

### 6.2 Broader Impact, Stakeholders, and Deployment Safeguards

People issuing instructions, residents captured by indoor cameras and operators of embodied systems face different risks. The evaluations lack non-English instructions. Language-specific parsing and camera-relative conventions require validation with speakers before multilingual use. Static scans assume that observations at different times describe the same scene. Moving people or furniture can invalidate that assumption. Calibrated RGB-D poses and `axisAlignment` are prerequisites here. Gravity alone does not establish the evaluated reference frame.

Thin, flat tabletops can yield partial boxes. Windows flush with a wall can lose depth support or merge into the wall. Both errors can mislead a robot about clearance. An embodied interface should enforce an explicit abstention contract. On `no_clusters`, return no target and inhibit the requested action until new observations or human confirmation resolve the failure. Even a returned box needs an independent clearance check before motion.

Residential RGB may expose occupants, possessions and readable documents. Collection and remote processing should require appropriate consent, data minimization, access controls, retention limits and a deletion process. Prefer local processing where possible, redact identifying content before sharing, and release only artifacts allowed by the data licenses.

## 7. Conclusion

E2E-Frozen reduced mean latency **6.40×** on paired Dev-250. At IoU 0.5, 42.40% versus 41.20% (+1.20pp, CI [-5.91, +8.16]pp, p = 0.8043) leaves the direction of the accuracy effect unresolved. Significant losses at IoU 0.25 and in mean IoU make box quality a priority.

The completed, independently recomputed R1 and R7 controls locate two limits. **Selection depends on the inference budget.** Replacing 68,143 non-thinking calls with fewer high-resolution reasoning calls trades computation per decision for accuracy. At TAB-Base's main limits (`TAB_THINKING=0`, 640px, 1024 max tokens), R1 takes 20.62 s/q (27.31× faster) and uses 1.68M tokens (62.05× fewer total, 20.00× fewer output). Its 36.00% Acc@0.5 is -5.20pp vs TAB-Base (p = 0.1480) and -6.40pp vs E2E-Frozen (p = 0.0037), including -8.23pp on multiple queries (p = 0.0072).

**Proposal coverage depends on the views available.** R7's top-14 consensus gain (+10.80pp, p = 0.00027) persists with equal counts (48.00% vs 38.80%, +9.20pp, p = 0.0022). Across 12/24/48 frames, consensus Oracle@0.5 reaches 37.60%, 46.80% and 54.80%, and Oracle@0.25 reaches 59.60%, 72.80% and 79.20%. The 48-frame multiple result (52.53% vs 33.54%, +18.99pp) suggests consensus helps preserve separate instances in dense scans. Development selection and a small clustered holdout limit generalization. Only R2, the local Qwen3-VL-32B-Instruct comparison, awaits 80 GB cloud execution.

## References

1. Achlioptas, P., Abdelreheem, A., Xia, F., Elhoseiny, M., & Guibas, L. (2020). ReferIt3D: Neural Listeners for Fine-Grained 3D Object Identification in Real-World Scenes. *ECCV 2020*.
2. Bai, S., et al. (2025). Qwen3-VL Technical Report. *arXiv preprint*.
3. Carion, N., et al. (2025). SAM 3: Segment Anything with Concepts. *arXiv preprint*.
4. Chen, B., Xu, Z., Kirmani, S., Ichter, B., Sadigh, D., Guibas, L., & Xia, F. (2024). SpatialVLM: Endowing Vision-Language Models with Spatial Reasoning Capabilities. *CVPR 2024*.
5. Chen, D. Z., Chang, A. X., & Nießner, M. (2020). ScanRefer: 3D Object Localization in RGB-D Scans using Natural Language. *ECCV 2020*.
6. Chen, S., Guhur, P.-L., Tapaswi, M., Schmid, C., & Laptev, I. (2022). Language Conditioned Spatial Relation Reasoning for 3D Object Grounding. *NeurIPS 2022*.
7. Dai, A., Chang, A. X., Savva, M., Halber, M., Funkhouser, T., & Nießner, M. (2017). ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes. *CVPR 2017*.
8. Fang, J., et al. (2024). Transcrib3D: 3D Referring Expression Resolution through Large Language Models. *IROS 2024*.
9. Gu, Q., et al. (2024). ConceptGraphs: Open-Vocabulary 3D Scene Graphs for Perception and Planning. *ICRA 2024*.
10. Jain, A., Gkanatsios, N., Mediratta, I., & Fragkiadaki, K. (2022). Bottom Up Top Down Detection Transformers for Language Grounding in Images and Point Clouds. *ECCV 2022*.
11. Kirillov, A., et al. (2023). Segment Anything. *ICCV 2023*.
12. Li, R., Li, S., Kong, L., Yang, X., & Liang, J. (2025). SeeGround: See and Ground for Zero-Shot Open-Vocabulary 3D Visual Grounding. *CVPR 2025*.
13. Takmaz, A., Fedele, E., Sumner, R. W., Pollefeys, M., Tombari, F., & Engelmann, F. (2023). OpenMask3D: Open-Vocabulary 3D Instance Segmentation. *NeurIPS 2023*.
14. Wang, H., Lin, Z., Xu, Z., & Huang, L. (2026). Think, Act, Build: An Agentic Framework with Vision Language Models for Zero-Shot 3D Visual Grounding. *EMNLP 2026* (`arXiv:2604.00528`).
15. Werby, A., Huang, C., Büchner, M., Valada, A., & Burgard, W. (2024). HOV-SG: Hierarchical Open-Vocabulary 3D Scene Graphs for Language-Grounded Robot Navigation. *RSS 2024*.
16. Xu, R., Huang, Z., Wang, T., Chen, Y., Pang, J., & Lin, D. (2024). VLM-Grounder: A VLM Agent for Zero-Shot 3D Visual Grounding. *CoRL 2024*.
17. Yan, M., Zhang, J., Zhu, Y., & Wang, H. (2024). MaskClustering: View Consensus based Mask Graph Clustering for Open-Vocabulary 3D Instance Segmentation. *CVPR 2024*.
18. Yang, J., et al. (2024). LLM-Grounder: Open-Vocabulary 3D Visual Grounding with Large Language Model as an Agent. *ICRA 2024*.
19. Yang, J., Yang, S., Gupta, A. W., Han, R., Fei-Fei, L., & Xie, S. (2025). Thinking in Space: How Multimodal Large Language Models See, Remember, and Recall Spaces. *CVPR 2025*.
20. Yuan, Z., Ren, J., Feng, C.-M., Zhao, H., Cui, S., & Li, Z. (2024). Visual Programming for Zero-shot Open-Vocabulary 3D Visual Grounding. *CVPR 2024*.
21. Zhang, S., et al. (2024). Agent3D-Zero: An Agent for Zero-shot 3D Understanding. *ECCV 2024*.
22. Zhou, Q.-Y., Park, J., & Koltun, V. (2018). Open3D: A Modern Library for 3D Data Processing. *arXiv:1801.09847*.
