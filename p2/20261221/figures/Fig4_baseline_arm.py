from pathlib import Path
import csv

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

import draw

ROOT = Path(__file__).resolve().parents[1]
SCALES = ('30M', '100M', '300M', '650M')
X = list(range(len(SCALES)))
ARM_COLORS = {'bilinear': draw.K, 'mined': draw.U, 'pool': draw.T, 'fullpool': draw.O}
ARMS = ('bilinear', 'mined', 'pool', 'fullpool')


def load_rows():
    with (ROOT / 'data/p2_87_baseline.csv').open() as handle:
        return list(csv.DictReader(handle))


def fig4_baseline_arm():
    rows = load_rows()
    lookup = {(r['scale'], r['metric'], r['comparison']): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.1))
    fig.subplots_adjust(left=.085, right=.985, bottom=.075, top=.915, wspace=.28, hspace=.38)
    ax_ap, ax_f1 = axes[0]
    ax_c, ax_d = axes[1]
    for ax, metric, ylabel in ((ax_ap, 'AP', 'Candidate AP'), (ax_f1, 'F1', 'Pair F1')):
        ref = lookup[('100M', metric, 'mined_minus_bilinear')]
        for arm, color in ARM_COLORS.items():
            for budget, style, marker, fill in (('2B', (0, (3, 2)), 'o', 'white'), ('5.9B', '-', 's', color)):
                vals = [float(lookup[(s, metric, 'mined_minus_bilinear')][f'cell_{budget}_{arm}']) for s in SCALES]
                ax.plot(X, vals, ls=style, color=color, lw=1.25, marker=marker, ms=4.4,
                        mfc=fill, mec=color, mew=.85)
        ax.set(xticks=X, xticklabels=SCALES, xlabel='Model size', ylabel=ylabel)
        ax.grid(axis='y', lw=.6, color='#ECF0F3')
    ax_ap.set_ylim(0.18, 0.70)
    ax_f1.set_ylim(0.46, 0.69)
    handles = [Line2D([], [], color=ARM_COLORS[a], lw=1.25, marker='s', ms=4.2, label=a) for a in ARMS]
    handles += [Line2D([], [], color=draw.G, lw=1.25, ls=(0, (3, 2)), marker='o', mfc='white', label='2B'),
                Line2D([], [], color=draw.G, lw=1.25, marker='s', label='5.9B')]
    ax_ap.legend(handles=handles, ncol=3, fontsize=5.9, loc='upper left', handlelength=2.0,
                 columnspacing=.75, labelspacing=.25)
    for ax, metric, title in ((ax_c, 'AP', 'c   AP interaction vs bilinear'), (ax_d, 'F1', 'd   Pair F1 interaction vs bilinear')):
        draw.forest(ax, SCALES, (-.03, .085), [-.03, 0, .03, .06, .09], 'Improved arm minus bilinear')
        for scale_i, scale in enumerate(SCALES):
            for offset, arm, color in ((0.18, 'mined', draw.U), (0.0, 'pool', draw.T), (-0.18, 'fullpool', draw.O)):
                row = lookup[(scale, metric, f'{arm}_minus_bilinear')]
                mean, lo, hi = float(row['interaction']), float(row['ci_low']), float(row['ci_high'])
                ax.plot([lo, hi], [scale_i + offset] * 2, color=color, lw=1.25, solid_capstyle='round')
                ax.plot(mean, scale_i + offset, 'o', color=color, ms=4.0, mfc='white' if arm == 'mined' else color,
                        mec=color, mew=.85)
        ax.set_title(title, fontsize=9.0, loc='left', pad=4)
        ax.legend([Line2D([], [], color=ARM_COLORS[a], marker='o', mfc='white' if a == 'mined' else ARM_COLORS[a], lw=1.25)
                   for a in ('mined', 'pool', 'fullpool')],
                  ['mined MLP', 'equal-count pool MLP', 'full-pool MLP'], fontsize=6.4, loc='lower right')
    for ax, tag, label in ((ax_ap, 'a', 'Candidate ranking by readout and budget'),
                           (ax_f1, 'b', 'Decoded pair F1 by readout and budget')):
        ax.text(-0.17, 1.035, tag, transform=ax.transAxes, fontsize=12, fontweight='bold', va='center')
        ax.text(-0.075, 1.035, label, transform=ax.transAxes, fontsize=9.0, fontweight='bold', va='center')
    fig.text(.085, .022, 'Bilinear probe: P2.20/P2.28 architecture (bilinear W plus distance embedding), fixed 3 epochs on arm A mined manifests. Interaction = (5.9B improved − 5.9B bilinear) − (2B improved − 2B bilinear).', fontsize=6.3, color=draw.G)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(ROOT / f'figures/Fig4_baseline_arm.{ext}', dpi=350, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    fig4_baseline_arm()
