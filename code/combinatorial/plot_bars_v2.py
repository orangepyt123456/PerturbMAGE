import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

R = Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
with (R / 'metrics/summary.tsv').open() as f:
    summ = list(csv.DictReader(f, delimiter='\t'))

order = ['No_perturb', 'Train_mean', 'Additive', 'Agent', 'Post', 'Full', 'GEARS', 'Scouter', 'biolord']
display = {
    'No_perturb': 'No perturb',
    'Train_mean': 'Train mean',
    'Additive': 'Additive',
    'Agent': 'Agent',
    'Post': 'Post',
    'Full': 'Full',
    'GEARS': 'GEARS',
    'Scouter': 'Scouter',
    'biolord': 'biolord',
}
colors = {
    'No_perturb': '#9aa3ad',
    'Train_mean': '#c5ccd4',
    'Additive': '#6f747b',
    'Agent': '#3276a8',
    'Post': '#df9346',
    'Full': '#1a857b',
    'GEARS': '#9a68b0',
    'Scouter': '#cf668e',
    'biolord': '#6d84bd',
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#222222',
    'axes.linewidth': 0.9,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'savefig.facecolor': 'white',
})

specs = [
    ('random', 0, 'Random split'),
    ('combination', 0, '0 unseen of 2'),
    ('combination', 1, '1 unseen of 2'),
    ('combination', 2, '2 unseen of 2'),
]

metrics = [
    ('nMSE', 'DE20 nonself nMSE'),
    ('de20_pearson', 'DE20 nonself Pearson r'),
]

def draw_panel(ax, rr, title, show_legend=True, legend_ncol=3, legend_fs=8.0):
    present = [m for m in order if m in rr]
    n_m = len(present)
    bar_w = 0.088
    centers = np.array([0.0, 1.12])
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    max_top = 1.0
    right_top = 0.0
    for c_idx, (mk, _) in enumerate(metrics):
        cx = centers[c_idx]
        for j, m in enumerate(present):
            val = float(rr[m][mk])
            sd = float(rr[m][mk + '_sd'])
            x = cx + offsets[j]
            if np.isfinite(val):
                yerr = sd if np.isfinite(sd) else 0.0
                ax.bar(
                    x, val, width=bar_w,
                    color=colors[m],
                    edgecolor='#1a1a1a', linewidth=0.72,
                    zorder=3,
                )
                if yerr > 0:
                    ax.errorbar(
                        x, val, yerr=yerr,
                        fmt='none', ecolor='#1a1a1a',
                        elinewidth=0.82, capsize=2.0, capthick=0.82,
                        zorder=4,
                    )
                top = val + yerr
                if top > max_top:
                    max_top = top
                if c_idx == 1 and top > right_top:
                    right_top = top
            else:
                ax.text(
                    x, 0.015, 'NA',
                    ha='center', va='bottom', fontsize=6.5,
                    color='#555555', rotation=90, zorder=5,
                )

    ax.axhline(1.0, color='#888888', linestyle='--', linewidth=0.8, zorder=1)
    ax.grid(axis='y', color='#dcdcdc', linestyle='-', linewidth=0.6, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)

    ax.set_xticks(centers)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=10, fontweight='medium')
    ax.set_ylabel('Score', fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight='bold', pad=8)

    # Ensure upper-right legend has clean clearance above right cluster
    y_upper = max(max_top * 1.15, right_top * 1.38, 1.32)
    ax.set_ylim(0, y_upper)
    ax.set_xlim(centers[0] - (n_m / 2.0 + 0.9) * bar_w, centers[1] + (n_m / 2.0 + 1.0) * bar_w)
    ax.tick_params(axis='both', length=3.5, width=0.85)

    if show_legend:
        handles = [
            Patch(facecolor=colors[m], edgecolor='#1a1a1a', linewidth=0.72, label=display[m])
            for m in present
        ]
        ax.legend(
            handles=handles,
            loc='upper right',
            ncol=legend_ncol,
            frameon=True,
            facecolor='white',
            edgecolor='#cccccc',
            framealpha=0.95,
            fontsize=legend_fs,
            handlelength=1.15,
            handleheight=0.85,
            columnspacing=0.9,
            handletextpad=0.45,
            borderpad=0.45,
        )

# 1. Individual figures
for p, u, label in specs:
    rr = {r['method']: r for r in summ if (r['protocol'], int(r['unseen'])) == (p, u)}
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout='constrained')
    draw_panel(ax, rr, f'Norman K562 · {label}', show_legend=True, legend_ncol=3, legend_fs=8.0)
    fig.text(
        0.5, -0.025,
        'Bars: mean across 3 splits (common covered conditions); error bars: SD of split means. No perturb Pearson is NA.',
        ha='center', fontsize=7.8, color='#444444',
    )
    for ext in ['png', 'pdf']:
        fig.savefig(R / 'figures' / f'benchmark_{p}_{u}_bar_v2.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

# 2. Combined 2x2 overview figure
fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), layout='constrained')
for ax, (p, u, label), tag in zip(axes.flat, specs, ['a', 'b', 'c', 'd']):
    rr = {r['method']: r for r in summ if (r['protocol'], int(r['unseen'])) == (p, u)}
    draw_panel(ax, rr, f'({tag}) {label}', show_legend=True, legend_ncol=3, legend_fs=7.5)
fig.suptitle('Norman K562 Combinatorial Perturbation Benchmark', fontsize=13, fontweight='bold')
for ext in ['png', 'pdf']:
    fig.savefig(R / 'figures' / f'benchmark_norman_4panel_bar_v2.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
print('PLOT_BARS_V2_DONE')
