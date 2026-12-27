#!/usr/bin/env python3
"""Overlay EQPA (|+>^n, v1 without Sharing) test PPL for three LR schedules on one figure per model.

    python make_lr_compare.py [csv_dir]
(2026-12-01 layout: default reads results/fig2_main + results/lr_schedule, writes figures/lr_schedule)

Reads v1_fig2_<model>_results.csv (linear, no warm-up), v1-cos3_... and v1-cos10_... (warm-up + cosine).
Writes v1-lr_fig2_<model>_eqpa.png/.pdf. Top: test PPL; bottom: PPL minus linear (differences are
~1e-4, too small to see in the top panel). Needs only matplotlib. No training.
"""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent.parent.parent
D = Path(sys.argv[1]) if len(sys.argv) > 1 else None
FIG = D if D else PROJECT / 'figures' / 'lr_schedule'
FIG.mkdir(parents=True, exist_ok=True)
def csv_dir(ver):
    return D if D else PROJECT / 'results' / ('fig2_main' if ver == 'v1' else 'lr_schedule')
SCHED = [('v1', 'linear, no warm-up', '#2a9d8f', '^', '-'),
         ('v1-cos3', '3% warm-up + cosine', '#e76f51', 'o', '--'),
         ('v1-cos10', '10% warm-up + cosine', '#264653', 's', ':')]
for stem, label in (('gpt2', 'GPT-2'), ('gemma-2-2b', 'Gemma-2-2b')):
    data = {}
    for ver, *_ in SCHED:
        rows = [r for r in csv.DictReader(open(csv_dir(ver) / '{}_fig2_{}_results.csv'.format(ver, stem), encoding='utf-8'))
                if r['method'] == 'eqpa']
        data[ver] = sorted((int(r['trainable_parameters']), float(r['test_ppl'])) for r in rows)
    base = dict(data['v1'])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(4.6, 4.8), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    for ver, name, colour, marker, ls in SCHED:
        xs, ys = zip(*data[ver])
        kw = dict(marker=marker, color=colour, mec='#333', mew=0.6, lw=1.2, ms=6, ls=ls, alpha=0.85, label=name)
        ax.plot(xs, ys, **kw)
        bx.plot(xs, [y - base[x] for x, y in data[ver]], **kw)
    ax.set_xscale('log')
    ax.set_ylabel('Testing perplexity')
    ax.set_title('{}, Wikitext-2, EQPA |+⟩ⁿ, without Sharing'.format(label))
    ax.legend(frameon=True, fontsize=8)
    bx.axhline(0, color='#999', lw=0.8)
    bx.set_ylabel('Δ PPL vs linear', fontsize=9)
    bx.set_xlabel('# Trainable Parameters')
    for a in (ax, bx):
        a.grid(True, which='both', alpha=0.25, lw=0.5)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / 'v1-lr_fig2_{}_eqpa.{}'.format(stem, ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(stem, {v: [round(y, 4) for _, y in data[v]] for v in data})
