#!/usr/bin/env python3
"""Bar chart: test PPL of QPA-circuit vs EQPA-circuit, without sharing and with sharing s = 0..1 (GPT-2, r4, 3 epochs).

    python tools/plot_compare_bar.py [results/qpa_sharing_vs_eqpa_gpt2.csv] [--out results/qpa_sharing_vs_eqpa_gpt2]
"""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent.parent
args = sys.argv[1:]
out = here / 'results' / 'qpa_sharing_vs_eqpa_gpt2'
if '--out' in args:
    k = args.index('--out'); out = Path(args[k + 1]); del args[k:k + 2]
src = Path(args[0]) if args else here / 'results' / 'qpa_sharing_vs_eqpa_gpt2.csv'
rows = list(csv.DictReader(src.open()))

def get(n, method, s=''):
    for r in rows:
        if r['n_mlp'] == str(n) and r['method'] == method and r['sharing'] == s:
            return float(r['test_ppl_ep3']), int(r['trainable_parameters'])
    return None

BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
panels = [(2048, 7, ['', '0', '0.5', '0.75', '1']), (256, 10, ['', '0.5', '0.75'])]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [5, 3]})
w = 0.38
for ax, (n, q, groups) in zip(axes, panels):
    vals = []
    for g_i, s in enumerate(groups):
        qpa = get(n, 'qpa_v1') if s == '' else get(n, 'qpa_share', s)
        eq = get(n, 'eqpa_v1') if s == '' else get(n, 'eqpa_v2', s)
        for off, item, color in ((-w / 2, qpa, BLUE), (w / 2, eq, ORANGE)):
            if item is None:
                continue
            ppl, params = item
            vals.append(ppl)
            ax.bar(g_i + off, ppl, width=w - 0.03, color=color, edgecolor='white', linewidth=1)
            ax.text(g_i + off, ppl + 0.0006, '{:.4f}'.format(ppl), ha='center', va='bottom', fontsize=7.5, color=INK, rotation=90, bbox=dict(facecolor='white', edgecolor='none', pad=0.5), zorder=3)
    lora = get(2048, 'lora_r4')[0]
    lo = min(vals + [lora]) - 0.008
    hi = max(vals + [lora]) + 0.008
    ax.set_ylim(lo, hi)
    ax.axhline(lora, color=INK2, ls='--', lw=1.2, zorder=0)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(['no sharing\n(QPA / EQPA v1)' if s == '' else 'sharing s = {}'.format(s) for s in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_title('n_mlp = {} ({} qubits)'.format(n, q), color=INK, fontsize=11)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel('test perplexity (lower is better)')
lora = get(2048, 'lora_r4')[0]
handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Line2D([], [], color=INK2, ls='--', lw=1.2)]
fig.legend(handles, ['QPA circuit (RY+CNOT, |0>)', 'EQPA circuit (E1 RZZ+RX, |+>)', 'LoRA r4 ({:.4f}, 204,100 params)'.format(lora)], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.suptitle('GPT-2, WikiText-2, rank 4, 3 epochs  (y-axis does not start at 0)', y=0.925, fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.9))
for ext in ('png', 'pdf'):
    fig.savefig('{}.{}'.format(out, ext), dpi=200)
print('wrote', out)
