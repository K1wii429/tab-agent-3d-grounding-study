# -*- coding: utf-8 -*-
"""Generate publication-quality 300 DPI figures (PNG + PDF) for the revised main-conference paper.

Figures 1-4 and 6 use only the revision audit for measured results. The paper's
published reference line and the qualitative examples are external context.
"""
import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT_PATH = os.path.join(ROOT, 'tab_cloud', 'e2e_results', 'audit_r1_revision.json')
VERSIONS = ('v2.1', 'v4.3', 'v5.2', 'v6.3')

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.9,
    'axes.labelsize': 10.0,
    'axes.titlesize': 10.8,
    'xtick.labelsize': 8.9,
    'ytick.labelsize': 8.9,
    'legend.fontsize': 8.2,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_SLATE = '#64748B'
C_SKY = '#60A5FA'
C_AMBER = '#F59E0B'
C_ORANGE = '#EA580C'
C_BLUE = '#1D4ED8'
C_NAVY = '#1E3A8A'
C_TEAL = '#0F766E'
C_PURPLE = '#6D28D9'
C_RED = '#DC2626'
C_GREEN = '#15803D'
C_GRID = '#E2E8F0'


def style_ax(ax, grid_axis='y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linestyle='--', linewidth=0.7, alpha=0.9, zorder=0)
        ax.set_axisbelow(True)


def save_both(fig, stem):
    os.makedirs(OUT_DIR, exist_ok=True)
    png_p = os.path.join(OUT_DIR, f'{stem}.png')
    pdf_p = os.path.join(OUT_DIR, f'{stem}.pdf')
    fig.savefig(png_p, dpi=300, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(pdf_p, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    print(f'[saved] {png_p} & .pdf')


def load_audit():
    with open(AUDIT_PATH, encoding='utf-8') as src:
        audit = json.load(src)
    if audit['schema_version'] != '1.0':
        raise ValueError(f"Unsupported audit schema: {audit['schema_version']!r}")
    return audit


def positive(value, field):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{field} must be positive, got {value!r}')
    return value


def pct(ratio):
    if not isinstance(ratio, (int, float)) or not 0 <= ratio <= 1:
        raise ValueError(f'Expected a fraction in [0, 1], got {ratio!r}')
    return 100.0 * ratio


def dev_runs(audit):
    base = audit['paired_statistics']['v6.3 vs TAB-Base']['acc50']
    n = positive(base['n'], 'paired Dev n')
    hours = positive(audit['token_accounting']['dev_base']['compute_sum_h'], 'Base hours')
    base_seconds = hours * 3600 / n
    history = {row['version']: row for row in audit['version_history']['versions']}
    runs = {}
    for version in VERSIONS:
        row = history[version]
        if not row['comparable_to_full250'] or row['n'] != n:
            raise ValueError(f'{version} does not cover the paired Dev split')
        runs[version] = (positive(row['mean_elapsed_s'], version), pct(row['acc50']))
    return base_seconds, runs


def dev_costs(audit):
    ledger = audit['token_accounting']
    base, dev = ledger['dev_base'], ledger['dev_v63']
    calls = positive(base['calls'], 'Base calls') / positive(dev['calls'], 'Dev calls')
    savings = dev['savings_factor']
    total = positive(base['total_tokens'], 'Base tokens') / positive(dev['total_tokens'], 'Dev tokens')
    if not math.isclose(total, positive(savings['1'], 'token savings')):
        raise ValueError('Paired Dev total token ratio disagrees with savings_factor[1]')
    return (calls, total, positive(savings['4'], 'C(r=4)'),
            positive(dev['output_ratio_vs_base'], 'output ratio'))


def suite_contrasts(suite):
    backend = suite['a1_backend_2x2']
    return (suite['a2_clustering']['vc_vs_aabb']['acc50'],
            backend['contrasts']['hbev_tbl vs world_notbl']['acc50'],
            suite['a0_dual_view']['dv_vs_sv']['acc50'])


def interaction_text(suite):
    interaction = suite['a1_backend_2x2']['interaction']
    lo, hi = interaction['ci95_pp']
    return f"{interaction['interaction_pp']:+.2f}pp, CI [{lo:+.2f}, {hi:+.2f}]pp"


def gain_text(stats):
    return (f"{stats['diff_pp']:+.2f}pp (+{stats['b_wins']}/-{stats['c_wins']}, "
            f"p={stats['mcnemar_exact_p']:.4f})")


# -------------------------------------------------------------------------
# Figure 1: Paradigm Decoupling & Two-Module Training-Free Architecture
# -------------------------------------------------------------------------
def make_fig1(audit, geo_p):
    pair = audit['paired_statistics']['v6.3 vs TAB-Base']
    dev, mult = pair['acc50'], pair['multiple50']
    base_s, runs = dev_runs(audit)
    speedup = base_s / runs['v6.3'][0]
    base_calls = audit['token_accounting']['dev_base']['calls']
    calls, tokens, _, _ = dev_costs(audit)
    suite = audit['suite_a']
    a2, a1, a0 = suite_contrasts(suite)
    geo = audit['geo_refine']['v6.3']['strategies']['standard_e2e']
    holdout = audit['cluster_diagnostics']['holdout']
    nr = audit['nr3d']['E2E-Frozen']
    easy = nr['easy']['official_match']
    tie = ' tie' if easy == audit['nr3d']['TAB-Official']['easy']['official_match'] else ''

    fig, ax = plt.subplots(figsize=(14.4, 5.9))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 45)
    ax.axis('off')

    def box(x, y, w, h, fc, ec, lw=1.4, title=None, title_color='#0F172A', title_size=9.3,
            lines=None, line_size=7.8, line_color='#334155', pad=0.25):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad={pad},rounding_size=0.8',
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(p)
        if title:
            ty = y + h - 2.1 if lines else y + h / 2.0
            ax.text(x + w / 2.0, ty, title, ha='center', va='center',
                    fontsize=title_size, fontweight='bold', color=title_color, zorder=3)
        if lines:
            text_body = '\n'.join(lines)
            by = y + (h - 3.3) / 2.0
            ax.text(x + w / 2.0, by, text_body, ha='center', va='center',
                    fontsize=line_size, color=line_color, linespacing=1.42, zorder=3)

    def arrow(x0, y0, x1, y1, color='#475569', lw=1.6, ls='-'):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, linestyle=ls,
                                    mutation_scale=13, shrinkA=0, shrinkB=0),
                    zorder=4)

    # Left: Dual Bottleneck Diagnosis
    outer_l = FancyBboxPatch((1.0, 2.2), 32.0, 40.5, boxstyle='round,pad=0.3,rounding_size=1.2',
                             facecolor='#FFF7ED', edgecolor='#EA580C', linewidth=1.3, linestyle='--', zorder=1)
    ax.add_patch(outer_l)
    ax.text(17.0, 40.8, 'Diagnosed Dual Bottleneck (Active Agents)', ha='center', va='center',
            fontsize=9.9, fontweight='bold', color='#9A3412', zorder=3)

    box(2.5, 31.8, 29.0, 6.4, '#FFFFFF', '#94A3B8', title='Input: Posed RGB-D Stream + Query',
        title_size=9.1,
        lines=['Training-free, no GT mesh or proposals',
               f"TAB-Base (Dev-{dev['n']}): {base_s:.1f} s/q, {base_calls:,} VLM calls"],
        line_size=7.7)

    box(2.5, 18.2, 29.0, 10.6, '#FEE2E2', C_RED, title='Frontend: Clutter & Viewpoint Sparsity',
        title_color='#991B1B', title_size=9.1,
        lines=['Sparse co-visible views of targets and anchors',
               'Similar instances compete within each frame',
               'Cross-view tracking can fragment object IDs'],
        line_size=7.6)

    box(2.5, 4.0, 29.0, 11.0, '#FEF2F2', C_RED, title='Backend: 2D Perspective Disambiguation',
        title_color='#991B1B', title_size=9.1,
        lines=['Perspective overlays can obscure depth',
               'and camera-relative left/right relations',
               f"TAB-Base multiple@0.5: {mult['b_pct']:.2f}% ({mult['b_hits']}/{mult['n']})"],
        line_size=7.6)

    arrow(17.0, 31.6, 17.0, 29.1, '#64748B', 1.4)
    arrow(17.0, 18.0, 17.0, 15.3, C_RED, 1.3)

    # Top Right: Module A
    outer_tr = FancyBboxPatch((36.6, 23.6), 70.0, 19.1, boxstyle='round,pad=0.3,rounding_size=1.2',
                              facecolor='#EFF6FF', edgecolor=C_BLUE, linewidth=1.4, zorder=1)
    ax.add_patch(outer_tr)
    ax.text(71.6, 40.8, 'Module A: Depth-Buffered View-Consensus 3D Frontend (Zero 3D Training)',
            ha='center', va='center', fontsize=10.0, fontweight='bold', color='#1E3A8A', zorder=3)

    box(38.4, 25.8, 20.6, 12.2, '#FFFFFF', C_BLUE, title='24-Frame SAM3 + Depth',
        title_color='#1E40AF',
        lines=['Zero-think parse: target + 2 anchors', 'SAM3 fp16 (thresh=0.45) on 24 frames', 'One-sided depth occlusion visibility', 'Pure RGB-D cloud fusion (zero .ply)'],
        line_size=7.7)
    box(61.6, 25.8, 21.8, 12.2, '#FFFFFF', C_BLUE, title='Mutex View-Consensus Graph',
        title_color='#1E40AF',
        lines=['VC graph (tau=0.55, gap<=0.45m)', 'Hard same-frame mutex constraint', 'SOR + DBSCAN + M2 monotonic slots',
               f"[A2] Oracle@0.5 {a2['diff_pp']:+.2f}pp (p={a2['mcnemar_exact_p']:.4f})"],
        line_size=7.7)
    box(86.0, 25.8, 18.8, 12.2, '#DBEAFE', '#1E40AF', lw=1.7, title='Optional Dual-Hybrid',
        title_color='#1E3A8A',
        lines=['Geo-Refine (v6.3) + TAB-Base', 'IoU ≥ 0.50: E2E, [0.3, 0.5): avg',
               f"Dev-{dev['n']} Acc@0.5 vs TAB-Base",
               f"{dev['b_pct']:.2f}% → {pct(geo['acc50']):.2f}% ({geo_p})"],
        line_size=7.7)

    arrow(32.0, 23.6, 38.1, 31.6, C_BLUE, 1.8)
    arrow(59.3, 31.9, 61.3, 31.9, C_BLUE, 1.6)
    arrow(83.7, 31.9, 85.7, 31.9, '#64748B', 1.4, ls='--')

    # Bottom Right: Module B
    outer_br = FancyBboxPatch((36.6, 2.2), 70.0, 19.1, boxstyle='round,pad=0.3,rounding_size=1.2',
                              facecolor='#F0FDFA', edgecolor=C_TEAL, linewidth=1.4, zorder=1)
    ax.add_patch(outer_br)
    ax.text(71.6, 19.4, 'Module B: Egocentric Heading-Up Visual + Spatial Harness & Adaptive Verification',
            ha='center', va='center', fontsize=10.0, fontweight='bold', color='#134E4A', zorder=3)

    box(38.4, 4.4, 20.6, 12.2, '#FFFFFF', C_TEAL, title='Synchronized 3-View Input',
        title_color='#115E59',
        lines=['Img 1: Best co-visible 1st-person', 'Img 2: Heading-Up RGB-D BEV', '  (Image Left = Camera Left)', 'Img 3: Unmasked true-color gallery'],
        line_size=7.7)
    box(61.6, 4.4, 21.8, 12.2, '#FFFFFF', C_TEAL, title='Metric Table + Adaptive Dual',
        title_color='#115E59',
        lines=['L/R and depth ranks + 3D dimensions',
               f"[A1] Total gain {a1['diff_pp']:+.2f}pp",
               f"Interaction {interaction_text(suite)}",
               f"[A0] Dual view {a0['diff_pp']:+.2f}pp (+{a0['b_wins']}/-{a0['c_wins']})",
               'Conservative Stage-3 CoreRefine'],
        line_size=7.7)
    box(86.0, 4.4, 18.8, 12.2, '#CCFBF1', '#115E59', lw=1.8, title='E2E-Frozen (Standalone)',
        title_color='#134E4A',
        lines=[f"Dev: {dev['a_pct']:.2f}% (mult {mult['diff_pp']:+.2f}pp)",
               f'{speedup:.2f}x faster | {calls:.1f}x fewer calls',
               f"Holdout ({holdout['n_scenes']} unseen): {pct(holdout['acc50']):.2f}%",
               f"Nr3D: {pct(nr['overall']['official_match']):.2f}% (easy {pct(easy):.1f}%{tie})"],
        line_size=7.4)

    ax.text(95.4, 3.15, f'Paired Dev: {tokens:.1f}x fewer total tokens',
            ha='center', va='center', fontsize=7.5, fontweight='bold', color='#115E59')

    arrow(32.0, 9.5, 38.1, 10.5, C_TEAL, 1.8)
    arrow(59.3, 10.5, 61.3, 10.5, C_TEAL, 1.6)
    arrow(83.7, 10.5, 85.7, 10.5, C_TEAL, 1.6)

    # Vertical link from Module A clustering to Module B
    arrow(72.5, 25.5, 72.5, 21.6, '#475569', 1.5)
    ax.text(73.4, 22.6, 'Coherent 3D proposals & fused RGB-D cloud', fontsize=7.8, color='#334155', va='center')

    save_both(fig, 'fig1_method_architecture')


# -------------------------------------------------------------------------
# Figure 2: Suite A Full-250 Causal Ablations (Frontend, 2x2 Backend, Dual-View)
# -------------------------------------------------------------------------
def make_fig2(audit):
    suite = audit['suite_a']
    a2, a1, a0 = suite_contrasts(suite)
    clustering = suite['a2_clustering']
    methods = [clustering[key] for key in ('AABB-Union', 'View-Consensus')]
    cells = suite['a1_backend_2x2']['cells']
    backend = [cells[key] for key in ('world_notbl', 'hbev_notbl', 'world_tbl', 'hbev_tbl')]
    dual = suite['a0_dual_view']
    views = [dual[key] for key in ('single_view_pre', 'dual_view_pre', 'dual_view_core_refine')]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.9), gridspec_kw={'width_ratios': [0.92, 1.38, 1.0]})
    fig.subplots_adjust(left=0.05, right=0.99, wspace=0.28)

    # Panel (a): Matched-Mask Frontend Clustering (A2)
    style_ax(ax1, 'y')
    labels_a = ['AABB-Union\n(IoU >= 0.25)', 'View-Consensus\n(Ours)']
    x_a = np.arange(2)
    w_a = 0.33
    o50 = [pct(row['oracle50']) for row in methods]
    o25 = [pct(row['oracle25']) for row in methods]
    b1 = ax1.bar(x_a - w_a / 2, o50, w_a, label='Oracle@0.5', color=C_BLUE, edgecolor='white')
    b2 = ax1.bar(x_a + w_a / 2, o25, w_a, label='Oracle@0.25', color=C_SKY, edgecolor='white')
    for rect, val in list(zip(b1, o50)) + list(zip(b2, o25)):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f'{val:.1f}%',
                 ha='center', va='bottom', fontsize=8.3, fontweight='bold', color='#0F172A')
    ax1.text(0.5, 0.815, gain_text(a2) + ' @0.5', transform=ax1.transAxes,
             ha='center', va='center', fontsize=8.0, fontweight='bold', color=C_NAVY,
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#EFF6FF', edgecolor=C_BLUE))
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=8.8)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel('Candidate Pool Oracle Recall (%)')
    ax1.set_title(f"(a) [A2] Same-Mask Clustering (n={a2['n']})", fontweight='bold', pad=10)
    ax1.legend(loc='upper center', ncol=2, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    # Panel (b): Matched-Pool 2x2 Backend Ablation (A1)
    style_ax(ax2, 'y')
    arms = ['World BEV\nNo Table', 'Heading-Up\nNo Table', 'World BEV\n+ 3D Table', 'Heading-Up\n+ 3D Table']
    all50 = [pct(row['acc50']) for row in backend]
    dir50 = [pct(row['dir_acc50']) for row in backend]
    x_b = np.arange(4)
    w_b = 0.36
    ba = ax2.bar(x_b - w_b / 2, all50, w_b, label=f"All queries (n={a1['n']})",
                 color=C_NAVY, edgecolor='white')
    bd = ax2.bar(x_b + w_b / 2, dir50, w_b, label=f"Directional (n={backend[0]['n_dir']})",
                 color=C_TEAL, edgecolor='white')
    for rect, val in list(zip(ba, all50)) + list(zip(bd, dir50)):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.8, f'{val:.1f}',
                 ha='center', va='bottom', fontsize=7.9, fontweight='bold', color='#1E293B')
    ax2.text(1.5, 48, f'Total gain: {gain_text(a1)}\n2x2 Interaction: {interaction_text(suite)}',
             ha='center', va='center', fontsize=7.9, fontweight='bold', color='#1E3A8A',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#EFF6FF', edgecolor=C_BLUE))
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(arms, fontsize=8.3)
    ax2.set_ylim(0, 62)
    ax2.set_ylabel('Acc@0.5 (%)')
    ax2.set_title('(b) [A1] Frozen-Pool 2x2 Spatial Harness', fontweight='bold', pad=10)
    ax2.legend(loc='upper center', ncol=2, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    # Panel (c): Matched-Pool Adaptive Dual-View + CoreRefine (A0)
    style_ax(ax3, 'y')
    stages = ['SingleView\n(pre-core)', 'DualView\n(pre-core)', 'DualView +\nCoreRefine']
    vals_c = [pct(row['acc50']) for row in views]
    mious_c = [pct(row['miou']) for row in views]
    cols_c = [C_SLATE, C_TEAL, C_BLUE]
    bc = ax3.bar(np.arange(3), vals_c, 0.52, color=cols_c, edgecolor='white')
    for rect, val, mi in zip(bc, vals_c, mious_c):
        ax3.text(rect.get_x() + rect.get_width() / 2, val + 0.6, f'{val:.1f}%\n(mIoU {mi:.2f}%)',
                 ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#0F172A')
    ax3.text(0.5, 0.9, gain_text(a0) + '\nDual vs single, pre-refine', transform=ax3.transAxes,
             ha='center', va='center', fontsize=8.0, fontweight='bold', color=C_GREEN,
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#F0FDF4', edgecolor=C_GREEN))
    ax3.set_xticks(np.arange(3))
    ax3.set_xticklabels(stages, fontsize=8.6)
    ax3.set_ylim(0, 62)
    ax3.set_ylabel('Acc@0.5 (%)')
    ax3.set_title(f"(c) [A0] Adaptive Dual-View (n={a0['n']})", fontweight='bold', pad=10)

    save_both(fig, 'fig2_suite_a_causal_ablations')


# Figure 3: ScanRefer latency and mutually exclusive pre-refinement outcomes
def pre_refine_bar(row):
    n = positive(row['n'], 'refinement n')
    oracle = row['oracle50']
    counts = [row['hit_pre'], row['be_or_ref_miss_pre'], row['topk_truncated'],
              row['tightness_025_050'], row['frontend_miss_lt025'] + row['zero_cluster']]
    if any(count < 0 for count in counts):
        raise ValueError(f'Negative pre-refine count: {counts}')
    assert sum(counts) == n, f'Pre-refine buckets {counts} do not sum to n={n}'
    assert counts[0] + counts[1] == oracle, f'Hit and backend miss disagree with oracle50={oracle}'
    shares = [pct(count / n) for count in counts]
    assert math.isclose(sum(shares), 100.0, abs_tol=1e-9), shares
    label = f'Pre {pct(counts[0] / oracle):.1f}%' if oracle else 'Pre N/A'
    rescued = row['core_refine_cross_threshold_rescues']
    if rescued > 0:
        label += f'\n(+{rescued} ref)'
    return counts, shares, label


def plot_pareto(ax, audit):
    style_ax(ax, 'both')
    paired = audit['paired_statistics']
    base = paired['v6.3 vs TAB-Base']['acc50']
    released = paired['v6.3 vs TAB-Official']['acc50']['b_pct']
    base_s, runs = dev_runs(audit)
    base_point = (base_s, base['b_pct'])
    # The hybrid runs both pipelines. Its latency is an additive estimate.
    hybrids = {}
    for version in ('v2.1', 'v6.3'):
        geo = audit['geo_refine'][version]['strategies']['standard_e2e']
        hybrids[version] = (base_s + runs[version][0], pct(geo['acc50']))

    r1 = audit['r1_confound_and_profiler']
    if not r1['coverage']['comparable_to_full250'] or r1['metrics']['n'] != base['n']:
        raise ValueError('R1 does not cover the paired Dev split')
    aligned = (positive(r1['token_accounting']['mean_elapsed_s'], 'R1 latency'),
               pct(r1['metrics']['acc50']))
    points = [*runs.values(), aligned, base_point, *hybrids.values()]
    frontier = []
    for point in sorted(points, key=lambda p: (p[0], -p[1])):
        if not frontier or point[1] > frontier[-1][1]:
            frontier.append(point)
    ax.set_xscale('log')
    ax.set_xlim(min(t for t, _ in points) * 0.50, max(t for t, _ in points) * 2.1)
    # Published Table 1 reference requested separately from the audited release.
    paper = 46.4
    accuracies = [a for _, a in points] + [released, paper]
    ax.set_ylim(min(accuracies) - 3, max(accuracies) + 3)
    ax.axhline(released, color=C_RED, linestyle='--', lw=1.2,
               label=f'TAB-Official released ({released:.2f}%)')
    ax.axhline(paper, color='#F87171', linestyle=':', lw=1.4,
               label=f'TAB-Official paper ({paper:.1f}%)')
    ax.plot(*zip(*frontier), color=C_TEAL, linestyle='-.', lw=1.4, label='Pareto frontier')
    ax.scatter(*zip(*(runs[v] for v in VERSIONS[:-1])), color=C_SKY, edgecolor=C_NAVY, s=65, zorder=4,
               label='Standalone E2E')

    def mark(point, text, offset, color, marker, size):
        ax.scatter(*point, s=size, marker=marker, color=color, edgecolor='#0F172A', zorder=5)
        ax.annotate(text, point, xytext=offset, textcoords='offset points', ha='center',
                    va='center', fontsize=8.2, fontweight='bold', color=color,
                    arrowprops=dict(arrowstyle='-', color=color, lw=1, shrinkB=6),
                    bbox=dict(facecolor='white', edgecolor='none', pad=1.0), zorder=6)

    cfg = r1['config_overrides']
    mark(aligned, f"R1 (t={cfg['TAB_THINKING']}, {cfg['TAB_IMG_MAX_SIDE']}px)\n"
         f"{aligned[1]:.2f}%, {aligned[0]:.2f}s", (-12, 36), C_PURPLE, 'P', 110)
    for version, offset in [('v2.1', (0, -20)), ('v4.3', (-16, 22)), ('v5.2', (0, -28))]:
        point = runs[version]
        ax.annotate(f'{version}\n{point[1]:.1f}%', point, xytext=offset,
                    textcoords='offset points', ha='center', va='center', fontsize=8.2,
                    arrowprops=dict(arrowstyle='-', color=C_SLATE, shrinkB=5))
    t, acc = runs['v6.3']
    mark((t, acc), f'E2E-Frozen (v6.3)\n{acc:.2f}%, {t:.1f}s\n{base_s/t:.2f}x faster',
         (58, -32), C_BLUE, '*', 165)
    mark(base_point, f"TAB-Base\n{base['b_pct']:.2f}%, {base_s:.1f}s",
         (-26, -32), '#475569', 's', 95)
    for version, offset, color in [('v2.1', (36, -23), '#B45309'), ('v6.3', (-50, 20), C_TEAL)]:
        point = hybrids[version]
        mark(point, f'Geo-Refine ({version})\n{point[1]:.2f}%', offset, color, 'D', 88)

    ax.set_xlabel('Mean latency (s/query, log scale) · Geo-Refine uses summed latencies')
    ax.set_ylabel('ScanRefer Acc@0.5 (%)')
    ax.set_title(f"(a) Accuracy–Latency Pareto Frontier (Dev-{base['n']})", fontweight='bold', pad=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False)


def make_fig3(audit):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.4))
    fig.subplots_adjust(left=0.055, right=0.99, wspace=0.19, bottom=0.21)
    plot_pareto(ax1, audit)
    style_ax(ax2)
    names, bars = [], []
    for i, (split, key, title) in enumerate([('dev', 'dev_v63', 'Dev'), ('holdout', 'holdout_e2e', 'Holdout')]):
        diag = audit['cluster_diagnostics'][split]
        scenes = 'scenes' if split == 'dev' else 'unseen'
        ax2.text(0.5 + 2*i, 116, f"{title}-{diag['n_queries']} ({diag['n_scenes']} {scenes})",
                 ha='center', va='bottom', fontsize=8.5, fontweight='bold', color=C_NAVY if not i else C_PURPLE)
        for group in ('unique', 'multiple'):
            row = audit['refinement'][key][group]
            names.append(f"{group.capitalize()}\n(n={row['n']})")
            bars.append(pre_refine_bar(row))

    categories = [
        ('Hit@0.5 (Pre-Refine)', C_BLUE),
        ('Backend Miss (Pre, Oracle>=0.5)', C_RED),
        ('Top-14 Truncated (Raw>=0.5)', C_ORANGE),
        ('Coarse Extent (0.25<=Oracle<0.5)', C_AMBER),
        ('Frontend Miss / Zero Cl. (<0.25)', '#94A3B8'),
    ]
    x = np.arange(len(bars))
    bottom = np.zeros(len(bars))
    for k, (label, color) in enumerate(categories):
        heights = [shares[k] for _, shares, _ in bars]
        ax2.bar(x, heights, 0.62, bottom=bottom, label=label, color=color, edgecolor='white')
        for i, height in enumerate(heights):
            if height >= 6:
                ax2.text(i, bottom[i] + height / 2, f'{height:.1f}% ({bars[i][0][k]})',
                         ha='center', va='center', fontsize=7.5, fontweight='bold',
                         color='white' if k < 2 else '#0F172A')
        bottom += heights

    ax2.axvline(1.5, color=C_SLATE, linestyle='--', lw=1)
    for i, (_, _, label) in enumerate(bars):
        ax2.text(i, 112, label, ha='center', va='top', fontsize=8, fontweight='bold', color=C_NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_xlabel('Pre = hits / Oracle@0.5     ·     +k ref = additional hits from CoreRefine', fontsize=8.6)
    ax2.set_yticks(np.arange(0, 101, 20))
    ax2.set_ylim(0, 124)
    ax2.set_ylabel('Share of queries (%)')
    ax2.set_title('(b) E2E-Frozen Pre-Refine Outcomes and Conditional Accuracy', fontweight='bold', pad=10)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.8, frameon=False)
    save_both(fig, 'fig3_scanrefer_pareto_and_errors')


# Figure 4: Nr3D transfer and the paired Dev cost ledger
def wilson_bar(row):
    value = row['official_match']
    lo, hi = row['official_match_wilson_ci95']
    if not 0 <= lo <= value <= hi <= 1:
        raise ValueError(f'Invalid Wilson interval [{lo}, {hi}] for {value}')
    return pct(value), (pct(value - lo), pct(hi - value))


def plot_nr3d(ax, audit):
    nr = audit['nr3d']
    groups = [('overall', 'Overall'), ('easy', 'Easy'), ('hard', 'Hard'), ('dep', 'View-dep.'),
              ('indep', 'View-ind.'), ('dev_overlap', 'Dev-ovl.'), ('unseen', 'Unseen')]
    e2e = nr['E2E-Frozen']
    labels = [f"{label}\n(n={e2e[key]['n']})" for key, label in groups]
    style_ax(ax)
    x = np.arange(len(groups))
    width = 0.4
    for model, shift, color in [('TAB-Official', -0.5, C_SLATE), ('E2E-Frozen', 0.5, C_TEAL)]:
        rows = [nr[model][key] for key, _ in groups]
        if any(row['n'] != e2e[key]['n'] for row, (key, _) in zip(rows, groups)):
            raise ValueError(f'Inconsistent Nr3D group sizes for {model}')
        values, errors = zip(*(wilson_bar(row) for row in rows))
        yerr = np.array(errors).T
        centers = x + shift * width
        ax.bar(centers, values, width, label=model, color=color, edgecolor='white',
               yerr=yerr, capsize=2.4, error_kw=dict(ecolor='#0F172A', lw=1, capthick=1))
        for center, value, upper in zip(centers, values, yerr[1]):
            ax.text(center, value + upper + 1.2, f'{value:.1f}', ha='center', va='bottom',
                    fontsize=7.3, color='#0F172A')

    unseen = e2e['unseen']
    if unseen['official_match'] >= e2e['dev_overlap']['official_match']:
        ax.text(0.78, 0.925, f"No Observed Drop\n(Unseen vs Dev, n={unseen['n']})",
                transform=ax.transAxes, ha='center', va='center', fontsize=8, fontweight='bold',
                color=C_BLUE, bbox=dict(boxstyle='round,pad=0.35', facecolor='#EFF6FF', edgecolor=C_BLUE))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.1)
    ax.set_ylim(0, 110)
    ax.set_ylabel('Official match accuracy (%, Wilson 95% CI)')
    scenes = audit['cluster_diagnostics']['dev']['n_scenes']
    ax.set_xlabel(f'Dev overlap and unseen refer to ScanRefer Dev-{scenes} scenes', fontsize=8.8)
    ax.set_title(f"(a) Nr3D Transfer ({e2e['overall']['n']} queries, {nr['n_scenes']} scenes)",
                 fontweight='bold', pad=10)
    ax.legend(loc='upper left', frameon=False)


def make_fig4(audit):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.2),
                                         gridspec_kw={'width_ratios': [1.75, 0.95, 1.29]})
    fig.subplots_adjust(left=0.05, right=0.99, wspace=0.26, bottom=0.19)
    plot_nr3d(ax1, audit)
    ledger = audit['token_accounting']
    keys = ('dev_base', 'dev_v63', 'holdout_e2e', 'nr3d_e2e')
    labels = ['TAB-Base\n(Dev)', 'E2E\n(Dev)', 'E2E\n(Holdout)', 'E2E\n(Nr3D)']
    calls = [positive(ledger[key]['calls'], key) for key in keys]
    fewer, savings, weighted, output = dev_costs(audit)
    x = np.arange(len(keys))
    for ax in (ax2, ax3):
        style_ax(ax)
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.7)

    ax2.bar(x, calls, 0.55, color=[C_SLATE, C_BLUE, C_PURPLE, C_TEAL], edgecolor='white')
    ax2.set_ylim(min(calls) / 5, max(calls) * 3)
    for i, count in enumerate(calls):
        ax2.text(i, count * 1.12, f'{count:,}', ha='center', va='bottom',
                 fontsize=8, fontweight='bold', color='#0F172A')
    ax2.annotate(f'{fewer:.1f}x fewer\n(paired Dev)', xy=(1, calls[1] * 1.65),
                 xytext=(0.65, 0.69), textcoords='axes fraction', ha='center', va='center',
                 fontsize=8.5, fontweight='bold', color=C_BLUE,
                 arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=1.3))
    ax2.set_ylabel('Total VLM calls (log scale)')
    ax2.set_title('(b) VLM Calls', fontweight='bold', pad=10)

    # Side-by-side bars preserve the common baseline on the logarithmic axis.
    width = 0.38
    for field, title, shift, color in [('input_tokens', 'Input Tokens', -0.5, C_NAVY),
                                       ('output_tokens', 'Output/Thinking Tokens', 0.5, C_AMBER)]:
        values = [positive(ledger[key][field], field) / 1e6 for key in keys]
        centers = x + shift * width
        ax3.bar(centers, values, width, label=title, color=color, edgecolor='white')
        for center, value in zip(centers, values):
            ax3.text(center, value * 1.09, f'{value:.1f}M', ha='center', va='bottom',
                     fontsize=7.3, fontweight='bold', color='#0F172A')
    ax3.set_ylim(0.5, 450)
    ax3.set_xlim(-0.58, len(keys) - 0.5)
    ax3.legend(loc='upper center', ncol=2, fontsize=7.6, handlelength=1.25, frameon=False)
    ax3.text(0.64, 0.71, f'Paired Dev: {savings:.1f}x fewer total tokens\n'
             f'C(r=4): {weighted:.1f}x\nOutput: {output:.2f}x TAB-Base',
             transform=ax3.transAxes, ha='center', va='center', fontsize=8.2,
             fontweight='bold', linespacing=1.45, color=C_NAVY,
             bbox=dict(boxstyle='round,pad=0.45', facecolor='#EFF6FF', edgecolor=C_BLUE))
    ax3.set_ylabel('Tokens (millions, log scale)')
    ax3.set_title('(c) Input and Output Tokens', fontweight='bold', pad=10)
    save_both(fig, 'fig4_nr3d_and_cost_ledger')


# -------------------------------------------------------------------------
# Figure 5: Qualitative Case Comparison (Unaligned BEV vs Heading-Up BEV)
# -------------------------------------------------------------------------
def make_fig5():
    cases = [
        {
            'title': 'Case 1 (ScanRefer q011, chair, GT = #2): "the chair is black and pushed into a desk. it is the chair furthest to the left..."',
            'fp': os.path.join(ROOT, 'tab_cloud/b4_results/imgs_full/q011_fp.jpg'),
            'bev': os.path.join(ROOT, 'tab_cloud/b3_results/imgs/q011_bev.jpg'),
            'hbev': os.path.join(ROOT, 'tab_cloud/b4_results/imgs_full/q011_hbev.jpg'),
            'cap1': ('First-Person RGB\n(Single-View B2-v2: Pick #1)', False),
            'cap2': ('Unaligned World BEV\n(B3: Pick #3, 180-deg flip error)', False),
            'cap3': ('Camera-Heading-Up BEV\n(B4/B6: Pick #2 | E2E IoU 0.731)', True),
        },
        {
            'title': 'Case 2 (ScanRefer q010, desk, GT = #2): "the object is a desk. if you enter the room it would be located on the right side..."',
            'fp': os.path.join(ROOT, 'tab_cloud/b4_results/imgs_full/q010_fp.jpg'),
            'bev': os.path.join(ROOT, 'tab_cloud/b3_results/imgs/q010_bev.jpg'),
            'hbev': os.path.join(ROOT, 'tab_cloud/b4_results/imgs_full/q010_hbev.jpg'),
            'cap1': ('First-Person RGB\n(Co-Visible Candidates 1..3)', None),
            'cap2': ('Unaligned World BEV\n(B3: Pick #3, Left/Right error)', False),
            'cap3': ('Camera-Heading-Up BEV\n(B4/B6: Pick #2 | E2E IoU 0.575)', True),
        },
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 9.2))
    fig.subplots_adjust(hspace=0.40, wspace=0.08, top=0.91, bottom=0.03, left=0.02, right=0.98)

    for r_i, case in enumerate(cases):
        imgs = [Image.open(case['fp']), Image.open(case['bev']), Image.open(case['hbev'])]
        caps = [case['cap1'], case['cap2'], case['cap3']]
        pos_l = axes[r_i, 0].get_position()
        pos_r = axes[r_i, 2].get_position()
        fig.text((pos_l.x0 + pos_r.x1) / 2.0, pos_l.y1 + 0.056, case['title'],
                 ha='center', va='bottom', fontsize=9.6, fontweight='bold', color='#0F172A',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#F1F5F9', edgecolor='#CBD5E1'))

        for c_i in range(3):
            ax = axes[r_i, c_i]
            ax.imshow(imgs[c_i])
            ax.set_xticks([])
            ax.set_yticks([])
            lbl, status = caps[c_i]
            if status is True:
                ec, lw, tag, tc = C_GREEN, 2.8, '[CORRECT] ' + lbl, '#14532D'
            elif status is False:
                ec, lw, tag, tc = C_RED, 2.2, '[WRONG] ' + lbl, '#7F1D1D'
            else:
                ec, lw, tag, tc = '#64748B', 1.5, lbl, '#1E293B'
            for sp in ax.spines.values():
                sp.set_edgecolor(ec)
                sp.set_linewidth(lw)
            ax.set_title(tag, fontsize=8.8, fontweight='bold', color=tc, pad=6, linespacing=1.25)

    save_both(fig, 'fig5_qualitative_heading_bev')


# Figure 6: Aligned inference and base-scan controls
def plot_r1_profile(ax, r1):
    labels = {
        't_sam3_s': 'SAM 3', 't_reason_api_s': 'Reasoning API',
        'unattributed_s': 'Unattributed', 't_fusion_bev_s': 'Fusion / BEV',
        't_parse_api_s': 'Parsing API', 't_vc_cluster_s': 'VC clustering',
        't_core_refine_s': 'CoreRefine',
    }
    stages = r1['stage_timings']
    usage = r1['token_accounting']
    total = positive(stages['query_total_s']['mean'], 'query total')
    if set(stages) != (set(labels) | {'query_total_s'}):
        raise ValueError('Unexpected R1 stage inventory')
    keys = sorted(labels, key=lambda key: stages[key]['mean'], reverse=True)
    means = [positive(stages[key]['mean'], key) for key in keys]
    shares = [positive(stages[key]['share_pct'], key) for key in keys]
    if not (math.isclose(total, usage['mean_elapsed_s']) and
            math.isclose(sum(means), total) and math.isclose(sum(shares), 100.0) and
            all(math.isclose(p, 100 * t / total) for t, p in zip(means, shares))):
        raise ValueError('R1 exclusive times or shares disagree with query total')
    mem = r1['peak_vram_mb']
    vmean = positive(mem['mean'], 'mean VRAM') / 1024
    vmax = positive(mem['max'], 'maximum VRAM') / 1024
    if vmean > vmax:
        raise ValueError('R1 mean peak VRAM exceeds maximum')
    speed = positive(usage['speedup_vs_base_mean'], 'R1 speedup')
    tokens = positive(usage['savings_factor']['1'], 'R1 token savings')

    style_ax(ax, 'x')
    y = np.arange(len(keys))
    ax.barh(y, means, height=0.62, color=[C_SLATE if k == 'unattributed_s' else C_BLUE for k in keys])
    ax.set_yticks(y)
    ax.set_yticklabels([labels[key] for key in keys])
    ax.set_ylim(len(keys) - 0.4, -2.1)
    ax.set_xlim(0, max(means) * 1.48)
    for i, (mean, share) in enumerate(zip(means, shares)):
        ax.annotate(f'{mean:.2f}s ({share:.1f}%)', (mean, i), xytext=(4, 0),
                    textcoords='offset points', va='center', fontsize=8.3, color=C_NAVY)
    ax.text(0.98, 0.97, f'Total: {total:.2f} s/q | VRAM: {vmean:.2f} GB mean / {vmax:.2f} GB max\n'
            f'{speed:.1f}x faster | {tokens:.1f}x fewer tokens vs TAB-Base',
            transform=ax.transAxes, ha='right', va='top', linespacing=1.5, fontsize=8.1,
            color=C_NAVY, bbox=dict(boxstyle='round,pad=0.45', fc='#EFF6FF', ec='#BFDBFE'))
    ax.set_xlabel('Mean exclusive time (s/query)')
    ax.set_title('(a) R1 Exclusive Stage Latency & Peak VRAM', fontweight='bold', pad=10)


def plot_r7_components(ax, components, frames):
    variants = components['variants']
    names = {'aabb_union': 'AABB-Union', 'vc_containment': 'VC-Contain',
             'vc_no_depth': 'VC-NoDepth', 'vc_no_mutex': 'VC-NoMutex', 'vc_full': 'VC-Full'}
    x = np.arange(len(names))
    width = 0.38
    style_ax(ax)
    contrasts = components['paired_vs_vc_full']['aabb_union']
    if any(variants[name]['eq_min']['oracle50'] > variants[name]['top14']['oracle50']
           for name in names):
        raise ValueError('R7 equalized recall exceeds top-14 recall')
    notes = []
    peak = 0
    for key, shift, color, label, prefix in [
            ('top14', -0.5, C_BLUE, 'Top-14 Oracle@0.5', 'Top-14'),
            ('eq_min', 0.5, C_TEAL, 'Equalized-k (eq_min) Oracle@0.5', 'eq_min')]:
        values = [pct(variants[name][key]['oracle50']) for name in names]
        stats = contrasts[key]['oracle50']
        diff, p = stats['diff_pp'], stats['mcnemar_exact_p']
        expected = pct(variants['vc_full'][key]['oracle50']) - pct(variants['aabb_union'][key]['oracle50'])
        if not math.isclose(diff, expected, abs_tol=1e-9) or not 0 <= p <= 1:
            raise ValueError(f'Invalid R7 contrast for {key}')
        notes.append(f'{prefix}: {diff:+.2f}pp (p={p:.4f})')
        centers = x + shift * width
        ax.bar(centers, values, width, color=color, edgecolor='white', label=label)
        peak = max(peak, max(values))
        for center, value in zip(centers, values):
            ax.annotate(f'{value:.1f}', (center, value), xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8, color=color, fontweight='bold')
    ax.set_ylim(0, peak * 1.45)
    ax.text(0.5, 0.95, 'VC-Full vs AABB-Union\n' + '\n'.join(notes), transform=ax.transAxes,
            ha='center', va='top', fontsize=8.5, linespacing=1.4, color=C_NAVY,
            bbox=dict(boxstyle='round,pad=0.4', fc='#F0FDFA', ec='#99F6E4'))
    ax.set_xticks(x)
    ax.set_xticklabels(list(names.values()), fontsize=8, rotation=15, ha='right')
    ax.set_ylabel('Oracle@0.5 (%)')
    ax.set_title(f'(b) R7 Matched-Mask Component Ablation (k={frames})', fontweight='bold', pad=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.19), frameon=False)


def plot_r7_scaling(ax, by_k):
    frames = sorted(map(int, by_k))
    if len(frames) != 3 or frames[0] <= 0:
        raise ValueError('Expected three positive R7 frame budgets')
    style_ax(ax)
    metrics = [('oracle50', 'Oracle@0.5', C_BLUE, 'o'),
               ('oracle25', 'Oracle@0.25', C_TEAL, 's'),
               ('multiple50', 'multiple@0.5', C_ORANGE, '^')]
    endpoints = []
    for variant, method, line in [('vc_full', 'VC-Full', '-'), ('aabb_union', 'AABB-Union', '--')]:
        rows = [by_k[str(k)][variant] for k in frames]
        for row in rows:
            if not 0 <= row['eq_min50'] <= row['oracle50'] <= row['oracle25'] <= 1:
                raise ValueError(f'Inconsistent R7 oracle recalls for {method}')
        for key, metric, color, marker in metrics:
            values = [pct(row[key]) for row in rows]
            ax.plot(frames, values, color=color, ls=line, marker=marker, lw=1.8, ms=6,
                    markerfacecolor=color if line == '-' else 'white',
                    label=f'{method} · {metric}')
            endpoints.append((values[-1], color))
    span = frames[-1] - frames[0]
    ax.set_xlim(frames[0] - 0.06 * span, frames[-1] + 0.22 * span)
    ax.margins(y=0.12)
    # Separate close endpoints in display space while keeping leaders attached.
    low, high = ax.get_ylim()
    points_per_unit = ax.bbox.height * 72 / ax.figure.dpi / (high - low)
    previous = -math.inf
    for value, color in sorted(endpoints):
        y = (value - low) * points_per_unit
        label_y = max(y, previous + 13)
        ax.annotate(f'{value:.2f}%', (frames[-1], value), xytext=(12, label_y - y),
                    textcoords='offset points', va='center', fontsize=8.2, color=color,
                    fontweight='bold', arrowprops=dict(arrowstyle='-', color=color, lw=0.8))
        previous = label_y
    ax.set_xticks(frames)
    ax.set_xlabel('Base frames per query (k)')
    ax.set_ylabel('Oracle recall (%)')
    ax.set_title('(c) R7 Frame Budget Scaling', fontweight='bold', pad=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False,
              fontsize=7.7, columnspacing=1.1)


def make_fig6(audit):
    r7 = audit['r7_frontend_ablation']
    frames = audit['configuration_diff']['identical']['k_frames']
    if str(frames) not in r7['k_scale']['by_k']:
        raise ValueError('R7 frame sweep omits the component base budget')
    if not any(path.endswith(f'/components_k{frames}.jsonl') for path in audit['sources']):
        raise ValueError('R7 component source does not match the base frame budget')
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.6),
                             gridspec_kw={'width_ratios': [1, 1.12, 1.12]})
    fig.subplots_adjust(left=0.075, right=0.99, wspace=0.25, bottom=0.26, top=0.89)
    plot_r1_profile(axes[0], audit['r1_confound_and_profiler'])
    plot_r7_components(axes[1], r7['components'], frames)
    plot_r7_scaling(axes[2], r7['k_scale']['by_k'])
    save_both(fig, 'fig6_r1_and_r7_controls')


def main():
    audit = load_audit()
    # The hybrid needs its own paired test. The standalone v6.3 p-value
    # cannot be substituted, and marginal hit counts do not determine it.
    comparison = 'Geo-Refine (v6.3) vs TAB-Base'
    missing = None
    try:
        p = audit['paired_statistics'][comparison]['acc50']['mcnemar_exact_p']
        if not isinstance(p, (float, int)) or not 0 <= p <= 1:
            raise ValueError(f'Invalid paired p-value for {comparison}: {p!r}')
        geo_p = f'p={p:.4f}'
    except KeyError as exc:
        # Keep the other panels inspectable, but fail the publication build.
        missing = exc
        geo_p = 'paired p unavailable'
        print(f'Missing paired test: {comparison} ({exc}). Figure 1 is a draft.')

    make_fig1(audit, geo_p)
    make_fig2(audit)
    make_fig3(audit)
    make_fig4(audit)
    make_fig5()
    make_fig6(audit)
    if missing is not None:
        raise KeyError(f'paired_statistics.{comparison}.acc50.mcnemar_exact_p') from missing
    print('ALL_FIGURES_REGENERATED_OK')


if __name__ == '__main__':
    main()
