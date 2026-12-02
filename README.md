# TAB-Agent Reproduction & Dual-Bottleneck Diagnostic Study

Reproduction, upstream bug fixes, and systematic failure-attribution experiments for **TAB-Agent (Think, Act, Build, EMNLP 2026)** on the ScanRefer val refined 250 benchmark.

## Key Findings

1. **Reproducible Baseline & Upstream Bug Fixes**:
   - ScanRefer val refined 250: mean 3D IoU **0.3977**, acc@0.25 **65.2%**, acc@0.5 **41.2%** (paper: 0.4213 / 71.2% / 45.2%).
   - `unique` (n=92): acc@0.5 **57.6%** (beats paper 56.5%). `multiple` (n=158): acc@0.5 **31.6%** (vs paper 38.6%, 54 zero-IoU failures).
   - Fixed upstream category-name slash escaping, `chat_history` bbox parser offset, downstream disambiguation linkage, cache key resolution mismatch, and `axisAlignment` coordinate projection bugs.
2. **Dual Bottleneck in Multi-Instance Training-Free 3D Grounding**:
   - **Frontend Perception & Aggregation Bottleneck**: Across 1,620 frames (54 failed queries + 49 successful control queries), good frames (IoU ≥ 0.5) are universally sparse (**3.06%** vs **4.01%**) and cheap frame-selection heuristics collapse to random (**5.1%**); failed queries exhibit markedly higher same-class clutter (**5.42 vs 3.14** masks/frame).
   - **Backend Single-View 2D VLM Spatial Disambiguation Ceiling**: Even when supplying **perfect 3D GT instances** rendered onto the best full-frame view (52/54 valid), single-view 2D VLM accuracy is **32.7% (17/52)** vs exact random expectation `mean(1/n_cand) = 31.7%` (Poisson-binomial exact one-sided **p = 0.494**).

## Repository Layout

- `TAB-Agent/`: Modified TAB-Agent codebase (API mode, SAM3 GPU batching, bug fixes, disambiguation & candidate-level diagnostics).
- `TAB-API-复现/`: Early API reproduction scripts and setup guide.
- `tab_cloud/`: AutoDL RTX 3090 evaluation suite, 14 experiment groups, raw JSONL logs, statistical tests (`analyze_bleedstop.py`), and verified reports:
  - `tab_cloud/汇报版-优化工作.md` (Executive summary)
  - `tab_cloud/技术报告-优化实验.md` (Full technical report)
  - `tab_cloud/bleedstop_archive/` (Verified control group, full-scale B2, fixed Hybrid tracking, and archived logs)
- `DSH_HANDOFF.md`: Migration and research context handoff.

## Environment & Credentials

All remote SSH and API credentials are read exclusively from environment variables (`TAB_SSH_HOST`, `TAB_SSH_PORT`, `TAB_SSH_USER`, `TAB_SSH_PASSWORD`, `DASHSCOPE_API_KEY`, `DASHSCOPE_BASE_URL`). No keys or passwords are stored in this repository.
