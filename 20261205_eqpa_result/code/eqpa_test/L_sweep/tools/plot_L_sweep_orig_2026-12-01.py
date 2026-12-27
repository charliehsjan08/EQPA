#!/usr/bin/env python3
"""EQPA v2 L (circuit depth) sweep: test PPL vs L = 1..256 at the best rank / sharing / n_mlp. No training.

    python tools/plot_L_sweep.py [out_dir]      (default: png/pdf -> <project>/figures/L_sweep, csv -> <project>/results/L_sweep)

GPT-2: r = 4, s = 0.75, n_mlp = 2048.  Gemma-2-2b: r = 16, s = 0.75, n_mlp = 8192.
L = 8 comes from ../rank_sweep (same settings), L >= 16 from <model>/results/outputs.
Reference lines: QPA (L = 8, r = 4, same n_mlp) and LoRA at the same rank (v1 CSV).
Writes v2-L_fig2_<model>_eqpa.png/.pdf and v2-L_fig2_<model>_results.csv.
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
PROJECT = HERE.parent.parent.parent
# 2026-12-01 layout: png/pdf -> figures/L_sweep, csv -> results/L_sweep (argv[1] puts both in one folder)
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / 'figures' / 'L_sweep'
CSV_OUT = OUT if len(sys.argv) > 1 else PROJECT / 'results' / 'L_sweep'
OUT.mkdir(parents=True, exist_ok=True); CSV_OUT.mkdir(parents=True, exist_ok=True)
CFG = {'gpt2': ('GPT-2', 4, 0.75, 2048), 'gemma-2-2b': ('Gemma-2-2b', 16, 0.75, 8192)}
FIELDS = ['run', 'depth_L', 'rank', 'sharing', 'n_mlp', 'qubits', 'quantum_parameters', 'trainable_parameters',
          'test_loss', 'test_ppl', 'ppl_per_epoch', 'train_hours', 'source']


def load(root, source, rank, s, n):
    rows = []
    for sp in sorted(Path(root).glob('eqpa_v2_*/summary.json')):
        S = json.loads(sp.read_text(encoding='utf-8'))
        if S.get('status') != 'COMPLETE':
            continue
        c = json.loads((sp.parent / 'run_config.json').read_text(encoding='utf-8'))
        if (int(c['rank']), round(float(c['sharing']), 6), int(c['chunk_size'])) != (rank, s, n):
            continue
        ep = json.loads((sp.parent / 'epoch_metrics.json').read_text(encoding='utf-8'))
        rows.append(dict(run=sp.parent.name, depth_L=int(c['qnn_depth']), rank=rank, sharing=s, n_mlp=n,
                         qubits=c.get('qubits'), quantum_parameters=c.get('quantum_parameters'),
                         trainable_parameters=int(c['trainable_parameters']), test_loss=S['final_test_loss'],
                         test_ppl=S['final_test_perplexity'],
                         ppl_per_epoch=' / '.join('{:.4f}'.format(e['test']['perplexity']) for e in ep),
                         train_hours=round(S['total_training_seconds'] / 3600, 3), source=source))
    return rows


for stem, (label, rank, s, n) in CFG.items():
    rows = load(HERE.parent / 'rank_sweep' / stem / 'results' / 'outputs', 'rank_sweep', rank, s, n)
    rows = [r for r in rows if r['depth_L'] == 8] + [
        r for r in load(HERE / stem / 'results' / 'outputs', 'L_sweep', rank, s, n) if r['depth_L'] != 8]
    if not rows:
        print(stem, 'no runs'); continue
    rows.sort(key=lambda r: r['depth_L'])
    with open(CSV_OUT / 'v2-L_fig2_{}_results.csv'.format(stem), 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    v1 = list(csv.DictReader(open(PROJECT / 'results' / 'fig2_main' / 'v1_fig2_{}_results.csv'.format(stem), encoding='utf-8')))
    qpa = [float(r['test_ppl']) for r in v1 if r['method'] == 'qpa' and int(r['n_mlp']) == n][0]
    lora = [float(r['test_ppl']) for r in v1 if r['method'] == 'lora' and int(r['rank']) == rank]

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.plot([r['depth_L'] for r in rows], [r['test_ppl'] for r in rows], marker='^', color='#f4a261', mec='#333',
            mew=0.6, lw=1.4, ms=7, label='EQPA v2 (r = {}, s = {:g}, n_mlp = {})'.format(rank, s, n))
    ax.axhline(qpa, color='#7b8fc7', ls='--', lw=1.0, label='QPA (L = 8, r = 4, n_mlp = {})'.format(n))
    if lora:
        ax.axhline(lora[0], color='#d1495b', ls='--', lw=1.0, label='LoRA r{}'.format(rank))
    ticks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    ax.set_xscale('log', base=2); ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel('circuit layers L'); ax.set_ylabel('Testing perplexity')
    ax.set_title('{}, Wikitext-2, EQPA depth sweep'.format(label), fontsize=10)
    ax.grid(True, which='both', alpha=0.25, lw=0.5); ax.legend(frameon=True, fontsize=7)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / 'v2-L_fig2_{}_eqpa.{}'.format(stem, ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(stem, [(r['depth_L'], round(r['test_ppl'], 4)) for r in rows])
