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
ARM_COLORS = {'mined': draw.U, 'pool': draw.T, 'fullpool': draw.O}


def load_rows():
    with (ROOT / 'data/p2_86_full_pool.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    return rows


def fig4_fullpool_arm():
    rows = load_rows()
    lookup = {(r['scale'], r['metric'], r['comparison']): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.1))
    fig.subplots_adjust(left=.085, right=.985, bottom=.075, top=.915, wspace=.28, hspace=.38)
    ax_ap, ax_f1 = axes[0]
    ax_c, ax_d = axes[1]
    for ax, metric, ylabel in ((ax_ap, 'AP', 'Candidate AP'), (ax_f1, 'F1', 'Pair F1')):
        ref = lookup[('100M', metric, 'fullpool_minus_pool')]
        for arm, color in ARM_COLORS.items():
            for budget, style, marker, fill in (('2B', (0, (3, 2)), 'o', 'white'), ('5.9B', '-', 's', color)):
                vals = [float(lookup[(s, metric, 'fullpool_minus_pool')][f'{budget}_{arm}']) for s in SCALES]
                ax.plot(X, vals, ls=style, color=color, lw=1.3, marker=marker, ms=4.6,
                        mfc=fill, mec=color, mew=.9)
        ax.set(xticks=X, xticklabels=SCALES, xlabel='Model size', ylabel=ylabel)
        ax.grid(axis='y', lw=.6, color='#ECF0F3')
    ax_ap.set_ylim(0.22, 0.70)
    ax_f1.set_ylim(0.50, 0.69)
    handles = [Line2D([], [], color=ARM_COLORS[a], lw=1.3, marker='s', ms=4.5, label=a) for a in ('mined', 'pool', 'fullpool')]
    handles += [Line2D([], [], color=draw.K, lw=1.3, ls=(0, (3, 2)), marker='o', mfc='white', label='2B'),
                Line2D([], [], color=draw.K, lw=1.3, marker='s', label='5.9B')]
    ax_ap.legend(handles=handles, ncol=2, fontsize=6.3, loc='upper left', handlelength=2.3,
                 columnspacing=.9, labelspacing=.3)
    for ax, metric, title in ((ax_c, 'AP', 'c   AP interaction'), (ax_d, 'F1', 'd   Pair F1 interaction')):
        draw.forest(ax, SCALES, (-.065, .045), [-.06, -.03, 0, .03], 'Full-pool minus comparator')
        for scale_i, scale in enumerate(SCALES):
            for offset, comparison, color, fill in ((0.14, 'fullpool_minus_mined', draw.K, 'white'),
                                                    (-0.14, 'fullpool_minus_pool', draw.G, draw.G)):
                row = lookup[(scale, metric, comparison)]
                mean, lo, hi = float(row['interaction']), float(row['ci_low']), float(row['ci_high'])
                ax.plot([lo, hi], [scale_i + offset] * 2, color=color, lw=1.3, solid_capstyle='round')
                ax.plot(mean, scale_i + offset, 'o', color=color, ms=4.6, mfc=fill, mec=color, mew=.9)
        ax.set_title(title, fontsize=9.0, loc='left', pad=4)
        ax.legend([Line2D([], [], color=draw.K, marker='o', mfc='white', lw=1.3),
                   Line2D([], [], color=draw.G, marker='o', lw=1.3)],
                  ['vs mined', 'vs equal-count pool'], fontsize=6.5, loc='lower right')
    for ax, tag, label in ((ax_ap, 'a', 'Candidate ranking by arm and budget'),
                           (ax_f1, 'b', 'Decoded pair F1 by arm and budget')):
        ax.text(-0.17, 1.035, tag, transform=ax.transAxes, fontsize=12, fontweight='bold', va='center')
        ax.text(-0.075, 1.035, label, transform=ax.transAxes, fontsize=9.2, fontweight='bold', va='center')
    fig.text(.085, .022, 'One encoder seed per cell; frozen P2.84/P2.85 teacher, pools, splits and pair manifests. Full-pool arm uses all teacher-pool negatives (714,284 negatives on 900 training RNAs).', fontsize=6.6, color=draw.G)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(ROOT / f'figures/Fig4_fullpool_arm.{ext}', dpi=350, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    fig4_fullpool_arm()
