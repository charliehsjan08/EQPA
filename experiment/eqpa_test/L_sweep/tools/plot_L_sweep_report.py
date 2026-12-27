#!/usr/bin/env python3
"""Report version of the EQPA depth (L) sweep figure (2026-12-03). Does NOT overwrite plot_L_sweep.py outputs.

    python tools/plot_L_sweep_report.py

Only complete runs, GPT-2 up to L = 64 and Gemma-2-2b up to L = 32 (Charlie's choice for the report).
GPT-2: r = 4, s = 0.75, n_mlp = 2048.  Gemma-2-2b: r = 16, s = 0.75, n_mlp = 8192.  L = 8 from ../rank_sweep.
Writes figures/L_sweep/v2-L_report_<model>_eqpa.png/.pdf and results/L_sweep/v2-L_report_<model>_results.csv.
"""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
PROJECT = HERE.parent.parent.parent
OUT = PROJECT / 'figures' / 'L_sweep'
CSV_OUT = PROJECT / 'results' / 'L_sweep'
OUT.mkdir(parents=True, exist_ok=True); CSV_OUT.mkdir(parents=True, exist_ok=True)
# label, rank, sharing, n_mlp, epochs, max L
CFG = {'gpt2': ('GPT-2', 4, 0.75, 2048, 3, 64), 'gemma-2-2b': ('Gemma-2-2b', 16, 0.75, 8192, 5, 32)}
FIELDS = ['run', 'depth_L', 'rank', 'sharing', 'n_mlp', 'qubits', 'quantum_parameters', 'trainable_parameters',
          'test_ppl', 'ppl_per_epoch', 'train_hours', 'source']


def load(root, source, rank, s, n, total):
    rows = []
    for cp in sorted(Path(root).glob('eqpa_v2_*/run_config.json')):
        c = json.loads(cp.read_text(encoding='utf-8'))
        if (int(c['rank']), round(float(c['sharing']), 6), int(c['chunk_size'])) != (rank, s, n):
            continue
        em = cp.parent / 'epoch_metrics.json'
        if not em.exists() or not em.read_text(encoding='utf-8').strip():
            continue
        ep = json.loads(em.read_text(encoding='utf-8'))
        if len(ep) < total:          # complete runs only
            continue
        rows.append(dict(run=cp.parent.name, depth_L=int(c['qnn_depth']), rank=rank, sharing=s, n_mlp=n,
                         qubits=c.get('qubits'), quantum_parameters=c.get('quantum_parameters'),
                         trainable_parameters=c.get('trainable_parameters'), test_ppl=ep[-1]['test']['perplexity'],
                         ppl_per_epoch=' / '.join('{:.4f}'.format(e['test']['perplexity']) for e in ep),
                         train_hours=round(sum(e['training']['seconds'] for e in ep) / 3600, 3), source=source))
    return rows


for stem, (label, rank, s, n, total, max_l) in CFG.items():
    rows = [r for r in load(HERE.parent / 'rank_sweep' / stem / 'results' / 'outputs', 'rank_sweep', rank, s, n, total)
            if r['depth_L'] == 8]
    rows += [r for r in load(HERE / stem / 'results' / 'outputs', 'L_sweep', rank, s, n, total)
             if r['depth_L'] != 8 and r['depth_L'] <= max_l]
    rows.sort(key=lambda r: r['depth_L'])
    with open(CSV_OUT / 'v2-L_report_{}_results.csv'.format(stem), 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    v1 = list(csv.DictReader(open(PROJECT / 'results' / 'fig2_main' / 'v1_fig2_{}_results.csv'.format(stem), encoding='utf-8')))
    qpa = [float(r['test_ppl']) for r in v1 if r['method'] == 'qpa' and int(r['n_mlp']) == n]
    lora = [float(r['test_ppl']) for r in v1 if r['method'] == 'lora' and int(r['rank']) == rank]

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    Ls = [r['depth_L'] for r in rows]; P = [r['test_ppl'] for r in rows]
    ax.plot(Ls, P, marker='^', color='#2a9d8f', mec='#333', mew=0.6, lw=1.4, ms=7,
            label='EQPA (r = {}, s = {:g}, n_mlp = {})'.format(rank, s, n))
    i8 = Ls.index(8)
    ax.plot([8], [P[i8]], marker='^', ms=11, mfc='none', mec='#c1121f', mew=1.4, ls='none', label='L = 8 (used in main results)')
    if qpa:
        ax.axhline(qpa[0], color='#7b8fc7', ls='--', lw=1.0, label='QPA (L = 8, r = 4, n_mlp = {})'.format(n))
    if lora:
        ax.axhline(lora[0], color='#d1495b', ls='--', lw=1.0, label='LoRA r{}'.format(rank))
    ticks = [t for t in [1, 2, 4, 8, 16, 32, 64] if t <= max_l]
    ax.set_xscale('log', base=2); ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel('circuit layers L'); ax.set_ylabel('Testing perplexity')
    ax.set_title('{}, Wikitext-2, EQPA depth sweep'.format(label), fontsize=10)
    ax.grid(True, which='both', alpha=0.25, lw=0.5); ax.legend(frameon=True, fontsize=7)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / 'v2-L_report_{}_eqpa.{}'.format(stem, ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    for r in rows:
        print(stem, r['depth_L'], r['qubits'], r['quantum_parameters'], r['trainable_parameters'],
              round(r['test_ppl'], 4), r['train_hours'])
