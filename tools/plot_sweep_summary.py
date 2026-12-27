#!/usr/bin/env python3
"""Sweep summary figure for the report (Sec. III C): 2 rows (GPT-2, Gemma-2-2B) x 3 columns
(sharing ratio s, LoRA rank r, circuit depth L). Reads the sweep CSVs in results\\.
    python tools/plot_sweep_summary.py --root . --out figures/sweep_summary
"""
import argparse, csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EQPA, QPA, LORA = '#2a9d8f', '#7b8fc7', '#d1495b'
QPA_PPL = {'gpt2': {256: 1.6239, 512: 1.6017, 1024: 1.5888, 2048: 1.5851, 4096: 1.5771, 8192: 1.5702},
           'gemma-2-2b': {1024: 1.4488, 4096: 1.4333, 8192: 1.4265, 16258: 1.4265, 32768: 1.4264, 65536: 1.4241}}
LORA_R4 = {'gpt2': 1.5821, 'gemma-2-2b': 1.4188}
BEST_R = {'gpt2': 4, 'gemma-2-2b': 16}
NAME = {'gpt2': 'GPT-2', 'gemma-2-2b': 'Gemma-2-2B'}
RANK_NMLP = {'gpt2': 2048, 'gemma-2-2b': 8192}

def rows(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path('.'))
p.add_argument('--out', type=Path, default=Path('figures/sweep_summary'))
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
R = a.root / 'results'

plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9})
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4))
for i, m in enumerate(('gpt2', 'gemma-2-2b')):
    # (a) sharing ratio: Delta PPL vs QPA, one line per chunk size
    d = rows(R / 'sharing_sweep' / 'v2-sweep_fig2_{}_results.csv'.format(m))
    nm = sorted({int(r['n_mlp']) for r in d})
    cmap = plt.get_cmap('viridis')
    for k, n in enumerate(nm):
        pts = sorted((float(r['sharing']), float(r['test_ppl'])) for r in d if int(r['n_mlp']) == n)
        q = int([r for r in d if int(r['n_mlp']) == n][0]['qubits'])
        ax[i, 0].plot([s for s, _ in pts], [v - QPA_PPL[m][n] for _, v in pts], 'o-', ms=2.5, lw=1,
                      color=cmap(k / (len(nm) - 1) * 0.85), label=r'$n_{{\rm mlp}}$={} ($n$={})'.format(n, q))
    ax[i, 0].axhline(0, color=QPA, ls='--', lw=1)
    ax[i, 0].set_xlabel('sharing ratio $s$'); ax[i, 0].set_ylabel(r'PPL$_{\rm EQPA}-$PPL$_{\rm QPA}$')
    ax[i, 0].legend(fontsize=5.5, ncol=2, loc='upper center', frameon=False, handlelength=1.2, columnspacing=0.8)
    lo, hi = ax[i, 0].get_ylim(); ax[i, 0].set_ylim(lo, hi + 0.6 * (hi - lo))
    # (b) LoRA rank
    d = sorted(rows(R / 'rank_sweep' / 'v2-rank_fig2_{}_results.csv'.format(m)), key=lambda r: int(r['rank']))
    rr = [int(r['rank']) for r in d]; pp = [float(r['test_ppl']) for r in d]
    top = 1.612 if m == 'gpt2' else max(pp) + 0.002
    ax[i, 1].plot([r for r, v in zip(rr, pp) if v <= top], [v for v in pp if v <= top], 'o-', ms=3, lw=1.2, color=EQPA, label='EQPA ($s$=0.75)')
    for r, v in zip(rr, pp):
        if v > top:
            ax[i, 1].annotate('{:.2f}'.format(v), (r, top), xytext=(0, -10), textcoords='offset points',
                              ha='center', fontsize=6, color=EQPA)
            ax[i, 1].plot(r, top, marker='^', color=EQPA, ms=4)
    j = rr.index(BEST_R[m])
    ax[i, 1].plot(rr[j], pp[j], marker='^', mfc='none', mec=LORA, ms=8, mew=1.2)
    ax[i, 1].axhline(QPA_PPL[m][RANK_NMLP[m]], color=QPA, ls='--', lw=1, label='QPA ($r$=4)')
    ax[i, 1].axhline(LORA_R4[m], color=LORA, ls=':', lw=1, label='LoRA $r$=4')
    ax[i, 1].set_xscale('log', base=2); ax[i, 1].set_xticks(rr); ax[i, 1].set_xticklabels(rr)
    ax[i, 1].set_ylim(top=top + 0.002 if m == 'gpt2' else None)
    ax[i, 1].set_xlabel('LoRA rank $r$'); ax[i, 1].set_ylabel('test PPL')
    ax[i, 1].legend(fontsize=6, frameon=False, loc='center right' if m == 'gpt2' else 'upper center')
    # (c) depth
    d = sorted(rows(R / 'L_sweep' / 'v2-L_report_{}_results.csv'.format(m)), key=lambda r: int(r['depth_L']))
    LL = [int(r['depth_L']) for r in d]; pp = [float(r['test_ppl']) for r in d]
    ax[i, 2].plot(LL, pp, 'o-', ms=3, lw=1.2, color=EQPA, label='EQPA ($r$={}, $s$=0.75)'.format(BEST_R[m]))
    j = LL.index(8); ax[i, 2].plot(8, pp[j], marker='^', mfc='none', mec=LORA, ms=8, mew=1.2)
    ax[i, 2].axhline(QPA_PPL[m][RANK_NMLP[m]], color=QPA, ls='--', lw=1, label='QPA ($L$=8)')
    ax[i, 2].set_xscale('log', base=2); ax[i, 2].set_xticks(LL); ax[i, 2].set_xticklabels(LL)
    ax[i, 2].set_xlabel('circuit depth $L$'); ax[i, 2].set_ylabel('test PPL')
    ax[i, 2].legend(fontsize=6, frameon=False, loc='center right')
    for c, t in enumerate(('sharing', 'rank', 'depth')):
        ax[i, c].set_title('({}) {}: {}'.format('abcdef'[3 * i + c], NAME[m], t))
        ax[i, c].grid(alpha=0.25, lw=0.5)
fig.tight_layout(pad=0.4, w_pad=0.8, h_pad=0.8)
for ext in ('pdf', 'png'):
    fig.savefig(a.out / 'sweep_summary.{}'.format(ext), dpi=200)
print('wrote', a.out)
