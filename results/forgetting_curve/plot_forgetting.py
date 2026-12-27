"""Forgetting / learning curves for Gemma-2-2b MetaMathQA IFT (LoRA vs QPA vs EQPA).
Usage: python plot_forgetting.py  (run inside results\\forgetting_curve)"""
import json, csv, math
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parent / 'forgetting_results' / 'runs'
OUT = Path(__file__).resolve().parent / 'plots'; OUT.mkdir(exist_ok=True)
F = ['hellaswag', 'winogrande', 'arc-challenge']; T = F + ['gsm8k']
NAME = {'hellaswag': 'HellaSwag', 'winogrande': 'WinoGrande', 'arc-challenge': 'ARC-Challenge', 'gsm8k': 'GSM8K'}
M = {'lora': ('LoRA', '#d1495b', 'o'), 'qpa': ('QPA', '#7b8fc7', 's'), 'eqpa': ('EQPA', '#2a9d8f', '^')}  # 2026-12-16: Fig. 2 colours
base = json.load(open(R / 'eval_base' / 'summary.json'))['benchmarks']
data = {}
for a in M:
    ev = json.load(open(R / f'eval_{a}' / 'epoch_metrics.json'))
    tr = json.load(open(R / f'ift_metamath_{a}' / 'epoch_metrics.json'))
    data[a] = [dict(epoch=e['epoch'], tokens=e['training_tokens_seen'] / 1e9,
                    test_loss=t['test']['loss'],
                    **{k: e['benchmarks'][k]['accuracy'] for k in T}) for e, t in zip(ev, tr)]
fmean = lambda r: sum(r[k] for k in F) / 3
b_f = fmean(base := {k: base[k]['accuracy'] for k in T})
with open(OUT / 'forgetting_metamath_gemma2.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['method', 'epoch', 'tokens_B', 'heldout_loss', *T, 'forget_mean3'])
    w.writerow(['base', 0, 0, '', *[base[k] for k in T], b_f])
    for a, rows in data.items():
        for r in rows:
            w.writerow([a, r['epoch'], r['tokens'], r['test_loss'], *[r[k] for k in T], fmean(r)])
se = lambda p, n: math.sqrt(p * (1 - p) / n)
N = {'hellaswag': 10042, 'winogrande': 1267, 'arc-challenge': 1172, 'gsm8k': 1319}
# Fig 1: per-benchmark accuracy vs epoch
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
for i, k in enumerate(T):
    x = ax[i]; x.axhline(base[k], color='k', ls='--', lw=1, label='base')
    x.axhspan(base[k] - se(base[k], N[k]), base[k] + se(base[k], N[k]), color='k', alpha=0.08)
    for a, (lab, c, m) in M.items():
        x.plot([0] + [r['epoch'] for r in data[a]], [base[k]] + [r[k] for r in data[a]], color=c, marker=m, ms=4, label=lab)
    x.set_title(NAME[k] + (' (learning)' if k == 'gsm8k' else ' (forgetting)')); x.set_xlabel('epoch'); x.grid(alpha=.3)
ax[0].set_ylabel('accuracy'); ax[0].legend(fontsize=8)
fig.suptitle('Gemma-2-2b, MetaMathQA IFT, 26 blocks x 7 proj (~21.5M params each), LR 1e-5')
fig.tight_layout(); [fig.savefig(OUT / f'fig_forgetting_per_task.{e}', dpi=200, bbox_inches='tight') for e in ('png', 'pdf')]
# Fig 2: learning vs forgetting (paper-style)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (lab, c, m) in M.items():
    ep = [0] + [r['epoch'] for r in data[a]]
    ax[0].plot(ep, [b_f] + [fmean(r) for r in data[a]], color=c, marker=m, ms=4, label=lab)
    ax[1].plot([base['gsm8k']] + [r['gsm8k'] for r in data[a]], [b_f] + [fmean(r) for r in data[a]], color=c, marker=m, ms=4, label=lab)
ax[0].axhline(b_f, color='k', ls='--', lw=1, label='base'); ax[0].set_xlabel('epoch'); ax[0].set_ylabel('mean acc (HellaSwag, WinoGrande, ARC-C)')
ax[0].set_title('Forgetting curve'); ax[1].set_xlabel('GSM8K accuracy (learning)'); ax[1].set_ylabel('mean forgetting-task accuracy')
ax[1].scatter([base['gsm8k']], [b_f], color='k', zorder=5, label='base'); ax[1].set_title('Learn vs forget (epoch 0 -> 16)')
for x in ax: x.grid(alpha=.3); x.legend(fontsize=8)
fig.tight_layout(); [fig.savefig(OUT / f'fig_learn_vs_forget.{e}', dpi=200, bbox_inches='tight') for e in ('png', 'pdf')]
print('saved to', OUT)
