#!/usr/bin/env python3
"""EQPA v2 rank sweep (s = 0.75, linear LR): test PPL vs LoRA rank r = 1..64. No training.

    python tools/plot_rank_sweep.py [out_dir]      (default: png/pdf -> <project>/figures/rank_sweep, csv -> <project>/results/rank_sweep)

Reads <model>/results/outputs/eqpa_v2_s0.75_n<N>[_r<r>]/ and, for reference, results/fig2_main/v1_fig2_<model>_results.csv
(LoRA r1..32 dashed red; QPA at the same n_mlp, rank 4, dashed blue line).
Writes v2-rank_fig2_<model>_eqpa.png/.pdf and v2-rank_fig2_<model>_results.csv.
Note: QPA/EQPA generate the LoRA weights, so trainable parameters barely change with r (only the qubit count grows),
hence the x axis is r, not # parameters. Points above the y range are drawn at the top edge with their value.
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
PROJECT = HERE.parent.parent.parent
# 2026-12-01 layout: png/pdf -> figures/rank_sweep, csv -> results/rank_sweep (argv[1] puts both in one folder)
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / 'figures' / 'rank_sweep'
CSV_OUT = OUT if len(sys.argv) > 1 else PROJECT / 'results' / 'rank_sweep'
OUT.mkdir(parents=True, exist_ok=True); CSV_OUT.mkdir(parents=True, exist_ok=True)
CFG = {'gpt2': ('GPT-2', 2048), 'gemma-2-2b': ('Gemma-2-2b', 8192)}
BEST = {'gpt2': 4, 'gemma-2-2b': 16}   # 2026-12-16: rank used later (L sweep, Gemma Fig. 2), marked like L=8 in the L sweep
FIELDS = ['run', 'rank', 'sharing', 'n_mlp', 'qubits', 'trainable_parameters', 'test_loss', 'test_ppl', 'ppl_per_epoch', 'train_hours']

for stem, (label, n_mlp) in CFG.items():
    rows = []
    for sp in sorted((HERE / stem / 'results' / 'outputs').glob('eqpa_v2_*/summary.json')):
        s = json.loads(sp.read_text(encoding='utf-8'))
        if s.get('status') != 'COMPLETE':
            continue
        c = json.loads((sp.parent / 'run_config.json').read_text(encoding='utf-8'))
        ep = json.loads((sp.parent / 'epoch_metrics.json').read_text(encoding='utf-8'))
        rows.append(dict(run=sp.parent.name, rank=int(c['rank']), sharing=c['sharing'], n_mlp=int(c['chunk_size']),
                         qubits=c.get('qubits'), trainable_parameters=int(c['trainable_parameters']),
                         test_loss=s['final_test_loss'], test_ppl=s['final_test_perplexity'],
                         ppl_per_epoch=' / '.join('{:.4f}'.format(e['test']['perplexity']) for e in ep),
                         train_hours=round(s['total_training_seconds'] / 3600, 3)))
    if not rows:
        print(stem, 'no runs'); continue
    rows.sort(key=lambda r: r['rank'])
    with open(CSV_OUT / 'v2-rank_fig2_{}_results.csv'.format(stem), 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    v1 = list(csv.DictReader(open(PROJECT / 'results' / 'fig2_main' / 'v1_fig2_{}_results.csv'.format(stem), encoding='utf-8')))
    lora = sorted((int(r['rank']), float(r['test_ppl'])) for r in v1 if r['method'] == 'lora')
    qpa = [float(r['test_ppl']) for r in v1 if r['method'] == 'qpa' and int(r['n_mlp']) == n_mlp][0]

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ys_all = [r['test_ppl'] for r in rows] + [y for _, y in lora] + [qpa]
    lo = min(ys_all); hi_ok = max(y for y in ys_all if y - lo < 0.3)   # values > lo + 0.3 are drawn at the top edge
    ytop = hi_ok + 0.08 * (hi_ok - lo) + 0.001
    xr = [r['rank'] for r in rows]; yr = [min(r['test_ppl'], ytop) for r in rows]
    ax.plot(xr, yr, marker='^', color='#2a9d8f', mec='#333', mew=0.6, lw=1.4, ms=7,
            label='EQPA v2 (s = 0.75, n_mlp = {})'.format(n_mlp))
    rb = [r for r in rows if r['rank'] == BEST[stem]][0]
    ax.plot([rb['rank']], [rb['test_ppl']], marker='^', ms=11, mfc='none', mec='#c1121f', mew=1.4, ls='none',
            label='r = {} (used in later experiments)'.format(BEST[stem]))
    for r in rows:
        if r['test_ppl'] > ytop:
            ax.annotate('{:.2f}'.format(r['test_ppl']), (r['rank'], ytop), textcoords='offset points', xytext=(0, -14),
                        ha='center', fontsize=7, color='#b5452a')
    lx, ly = zip(*lora)
    ax.plot(lx, ly, marker='o', mfc='none', color='#d1495b', ls='--', lw=1.0, ms=5, label='LoRA (v1)')
    ax.axhline(qpa, color='#7b8fc7', ls='--', lw=1.0, label='QPA r4, n_mlp = {}'.format(n_mlp))
    ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(['1', '2', '4', '8', '16', '32', '64'])
    ax.set_ylim(lo - 0.1 * (ytop - lo), ytop)
    ax.set_xlabel('LoRA rank r'); ax.set_ylabel('Testing perplexity')
    ax.set_title('{}, Wikitext-2, EQPA rank sweep'.format(label), fontsize=10)
    ax.grid(True, which='both', alpha=0.25, lw=0.5); ax.legend(frameon=True, fontsize=7)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / 'v2-rank_fig2_{}_eqpa.{}'.format(stem, ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(stem, [(r['rank'], round(r['test_ppl'], 4), r['ppl_per_epoch']) for r in rows])
