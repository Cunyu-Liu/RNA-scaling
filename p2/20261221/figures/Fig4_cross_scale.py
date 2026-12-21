from pathlib import Path
import json
import csv

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

import draw

ROOT = Path(__file__).resolve().parents[1]
SCALES = ('30M', '100M', '300M', '650M')
X = list(range(len(SCALES)))


def load_rows():
    with (ROOT / 'data/p2_85_cross_scale.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for row in rows:
        out[(row['scale'], row['metric'])] = {k: (row[k] if k in ('scale', 'metric') else float(row[k]))
                                              for k in row}
    return out


def fig4_cross_scale():
    data = load_rows()
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.15),
                             gridspec_kw={'width_ratios': [1.0, 1.0, 1.15]})
    fig.subplots_adjust(left=.055, right=.99, bottom=.20, top=.79, wspace=.33)
    a, b, c = axes
    for ax, metric, ylabel in ((a, 'AP', 'Candidate AP'), (b, 'F1', 'Pair F1')):
        for arm, color in (('mined', draw.U), ('pool', draw.T)):
            for budget, style, fill in (('2B', (0, (3, 2)), 'white'), ('5.9B', '-', color)):
                vals = [data[(s, metric)][f'{budget}_{arm}'] for s in SCALES]
                ax.plot(X, vals, ls=style, color=color, lw=1.25, marker='o' if arm == 'mined' else 's',
                        ms=4.6, mfc=fill, mec=color, mew=.9, label=f'{budget} {arm}')
        ax.set(xticks=X, xticklabels=SCALES, xlabel='Model size', ylabel=ylabel)
        ax.grid(axis='y', lw=.6, color='#ECF0F3')
    a.set_ylim(0.22, 0.60)
    b.set_ylim(0.50, 0.66)
    a.legend(ncol=2, fontsize=6.0, loc='upper left', handlelength=2.2, columnspacing=.9, labelspacing=.25)
    fig.text(.012, .935, 'a', fontsize=12, fontweight='bold', va='center')
    fig.text(.043, .935, 'Ranking and decoded F1 by size', fontsize=9.4, fontweight='bold', va='center')
    fig.text(.352, .935, 'b', fontsize=12, fontweight='bold', va='center')
    fig.text(.383, .935, 'Same readout, same axes', fontsize=9.4, fontweight='bold', va='center')
    fig.text(.695, .935, 'c', fontsize=12, fontweight='bold', va='center')
    fig.text(.726, .935, 'Readout interaction', fontsize=9.4, fontweight='bold', va='center')
    draw.forest(c, SCALES, (-.07, .06), [-.06, -.03, 0, .03, .06], 'Interaction (pool − mined)')
    for scale_i, scale in enumerate(SCALES):
        for offset, metric, color, label in ((0.16, 'AP', draw.T, 'AP'), (-0.16, 'F1', draw.U, 'Pair F1')):
            row = data[(scale, metric)]
            mean, lo, hi = row['interaction'], row['ci_low'], row['ci_high']
            c.plot([lo, hi], [scale_i + offset] * 2, color=color, lw=1.35, solid_capstyle='round')
            c.plot(mean, scale_i + offset, 'o', color=color, ms=5.0, mfc='white' if metric == 'AP' else color,
                   mec=color, mew=1.0)
    c.legend([Line2D([], [], color=draw.T, marker='o', mfc='white', lw=1.35),
              Line2D([], [], color=draw.U, marker='o', lw=1.35)],
             ['AP', 'Pair F1'], loc='lower right', fontsize=7.0)
    c.set_ylim(len(SCALES) - .5, -.5)
    fig.text(.055, .035, 'One encoder seed per size and budget; shared frozen teacher, candidate pools and training manifests across all scales.', fontsize=7.0, color=draw.G)
    fig.text(.695, .035, 'Historical development panel; paired RNA 95% CI.', fontsize=7.0, color=draw.G)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(ROOT / f'figures/Fig4_cross_scale.{ext}', dpi=350, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    fig4_cross_scale()
