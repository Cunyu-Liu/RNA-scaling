from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

import draw

ROOT = Path(__file__).resolve().parents[1]


def fig4_interaction():
    report = json.loads((ROOT / 'data/p2_84_summary.json').read_text())
    if not report.get('development_panel_only'):
        raise ValueError('P2.84 summary is not marked as development-only')
    ap, f1 = report['metrics']['AP'], report['metrics']['F1']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={'width_ratios': [1, 1.08]})
    fig.subplots_adjust(left=.09, right=.985, bottom=.19, top=.80, wspace=.34)
    a, b = axes
    fig.text(.008, .94, 'a', fontsize=12, fontweight='bold', va='center')
    fig.text(.041, .94, 'Pre-training budget and candidate ranking', fontsize=9.7, fontweight='bold', va='center')
    fig.text(.535, .94, 'b', fontsize=12, fontweight='bold', va='center')
    fig.text(.568, .94, 'Change in the readout effect', fontsize=9.7, fontweight='bold', va='center')
    for arm, color, marker in [('mined', draw.U, 'o'), ('pool', draw.T, 's')]:
        values = [ap['absolute'][f'{budget}_{arm}'] for budget in ('2B', '5.9B')]
        a.plot([0, 1], values, color=color, marker=marker, ms=5.5, lw=1.25, mec='white', mew=.55)
        for x, value in enumerate(values):
            a.annotate(f'{value:.3f}', (x, value), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=7.6, color=color)
    a.set(xticks=[0, 1], xticklabels=['2B nt', '5.9B nt'], xlabel='Nominal pre-training budget',
          ylabel='Candidate AP', xlim=(-.25, 1.25))
    a.grid(axis='y', lw=.65, color='#ECF0F3')
    a.legend([Line2D([], [], color=draw.U, marker='o', lw=1.25), Line2D([], [], color=draw.T, marker='s', lw=1.25)],
             ['Mined negatives', 'Matched pool negatives'], loc='lower left', fontsize=7.5)
    draw.forest(b, ['AP', 'Pair F1'], (-.08, .08), [-.08, -.04, 0, .04, .08], 'Interaction difference')
    for i, (metric, result, color) in enumerate([('AP', ap, draw.T), ('F1', f1, draw.U)]):
        draw.dot(b, i, [result['interaction']['mean'], *result['interaction']['ci95']], color)
        value = result['interaction']['mean']
        b.annotate(f'{value:+.4f}', (value, i), xytext=(6, 0), textcoords='offset points', va='center', fontsize=7.7, color=color)
    fig.text(.09, .845, '100M, encoder seed 17. Shared teacher and candidates; three head seeds.', fontsize=7.45, color=draw.G)
    fig.text(.568, .845, 'Historical development panel; paired RNA 95% CI.', fontsize=7.45, color=draw.G)
    fig.text(.09, .035, 'Interaction = (5.9B pool − mined) − (2B pool − mined). Positive values favor pool negatives more at 5.9B.', fontsize=7.2, color=draw.G)
    draw.save(fig, '4_interaction')


if __name__ == '__main__':
    fig4_interaction()
