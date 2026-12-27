#!/usr/bin/env python3
"""EQPA v2 L (circuit depth) sweep: test PPL vs L = 1..128. No training.

    python tools/plot_L_sweep.py [out_dir]   (default: png/pdf -> <project>/figures/L_sweep, csv -> <project>/results/L_sweep)

GPT-2: r = 4, s = 0.75, n_mlp = 2048 (3 epochs).  Gemma-2-2b: r = 16, s = 0.75, n_mlp = 8192 (5 epochs).
L = 8 comes from ../rank_sweep (same settings); other L from <model>/results/outputs.
2026-12-03: the jobs hit the 36 h limit and were NOT resubmitted (Charlie's decision). Runs that did not
finish are included with the epochs they completed (read from epoch_metrics.json; summary.json may be
missing). L = 256 is excluded. Two curves per model:
  * last completed epoch (filled marker = all epochs done, open marker = truncated, label k/E)
  * every L compared at the same epoch (COMMON_EPOCH = 2), the fair comparison across L.
Reference lines: QPA (L = 8, r = 4, same n_mlp, final epoch) and LoRA at the same rank (v1 CSV).
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
PROJECT = HERE.parent.parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / 'figures' / 'L_sweep'
CSV_OUT = OUT if len(sys.argv) > 1 else PROJECT / 'results' / 'L_sweep'
OUT.mkdir(parents=True, exist_ok=True); CSV_OUT.mkdir(parents=True, exist_ok=True)
# label, rank, sharing, n_mlp, total epochs
CFG = {'gpt2': ('GPT-2', 4, 0.75, 2048, 3), 'gemma-2-2b': ('Gemma-2-2b', 16, 0.75, 8192, 5)}
MAX_L = 128
COMMON_EPOCH = 2
FIELDS = ['run', 'depth_L', 'rank', 'sharing', 'n_mlp', 'qubits', 'quantum_parameters', 'trainable_parameters',
          'epochs_done', 'epochs_total', 'complete', 'test_ppl_last', 'test_ppl_epoch{}'.format(COMMON_EPOCH),
          'ppl_per_epoch', 'quantum_grad_norm_per_epoch', 'train_hours', 'source']


def load(root, source, rank, s, n, total):
    rows = []
    for cp in sorted(Path(root).glob('eqpa_v2_*/run_config.json')):
        d = cp.parent
        c = json.loads(cp.read_text(encoding='utf-8'))
        if (int(c['rank']), round(float(c['sharing']), 6), int(c['chunk_size'])) != (rank, s, n):
            continue
        em = d / 'epoch_metrics.json'
        if not em.exists() or not em.read_text(encoding='utf-8').strip():
            continue
        ep = json.loads(em.read_text(encoding='utf-8'))
        if not ep:
            continue
        sp = d / 'summary.json'
        status = json.loads(sp.read_text(encoding='utf-8')).get('status') if sp.exists() else None
        ppl = [e['test']['perplexity'] for e in ep]
        rows.append(dict(
            run=d.name, depth_L=int(c['qnn_depth']), rank=rank, sharing=s, n_mlp=n,
            qubits=c.get('qubits'), quantum_parameters=c.get('quantum_parameters'),
            trainable_parameters=c.get('trainable_parameters'),
            epochs_done=len(ep), epochs_total=total, complete=(status == 'COMPLETE' or len(ep) >= total),
            test_ppl_last=ppl[-1],
            **{'test_ppl_epoch{}'.format(COMMON_EPOCH): ppl[COMMON_EPOCH - 1] if len(ppl) >= COMMON_EPOCH else ''},
            ppl_per_epoch=' / '.join('{:.4f}'.format(p) for p in ppl),
            quantum_grad_norm_per_epoch=' / '.join('{:.3f}'.format(e['training'].get('quantum_gradient_norm', float('nan'))) for e in ep),
            train_hours=round(sum(e['training']['seconds'] for e in ep) / 3600, 3), source=source))
    return rows


for stem, (label, rank, s, n, total) in CFG.items():
    rows = [r for r in load(HERE.parent / 'rank_sweep' / stem / 'results' / 'outputs', 'rank_sweep', rank, s, n, total)
            if r['depth_L'] == 8]
    rows += [r for r in load(HERE / stem / 'results' / 'outputs', 'L_sweep', rank, s, n, total)
             if r['depth_L'] != 8 and r['depth_L'] <= MAX_L]
    if not rows:
        print(stem, 'no runs'); continue
    rows.sort(key=lambda r: r['depth_L'])
    with open(CSV_OUT / 'v2-L_fig2_{}_results.csv'.format(stem), 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    v1 = list(csv.DictReader(open(PROJECT / 'results' / 'fig2_main' / 'v1_fig2_{}_results.csv'.format(stem), encoding='utf-8')))
    qpa = [float(r['test_ppl']) for r in v1 if r['method'] == 'qpa' and int(r['n_mlp']) == n]
    lora = [float(r['test_ppl']) for r in v1 if r['method'] == 'lora' and int(r['rank']) == rank]

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    Ls = [r['depth_L'] for r in rows]
    ax.plot(Ls, [r['test_ppl_last'] for r in rows], color='#f4a261', lw=1.4, zorder=2,
            label='EQPA v2, last completed epoch (r = {}, s = {:g}, n_mlp = {})'.format(rank, s, n))
    for r in rows:
        ax.plot(r['depth_L'], r['test_ppl_last'], marker='^', ms=7, mec='#333', mew=0.8, zorder=3,
                mfc='#f4a261' if r['complete'] else 'white')
        if not r['complete']:
            ax.annotate('{}/{} ep'.format(r['epochs_done'], total), (r['depth_L'], r['test_ppl_last']),
                        textcoords='offset points', xytext=(4, 6), fontsize=7, color='#b5651d')
    e2 = [(r['depth_L'], r['test_ppl_epoch{}'.format(COMMON_EPOCH)]) for r in rows if r['test_ppl_epoch{}'.format(COMMON_EPOCH)] != '']
    if e2:
        ax.plot([a for a, _ in e2], [b for _, b in e2], marker='o', ms=4, color='#6c757d', ls=':', lw=1.1,
                label='EQPA v2, all L at epoch {}'.format(COMMON_EPOCH))
    if qpa:
        ax.axhline(qpa[0], color='#7b8fc7', ls='--', lw=1.0, label='QPA (L = 8, r = 4, n_mlp = {}, final)'.format(n))
    if lora:
        ax.axhline(lora[0], color='#d1495b', ls='--', lw=1.0, label='LoRA r{} (final)'.format(rank))
    ticks = [t for t in [1, 2, 4, 8, 16, 32, 64, 128] if t <= MAX_L]
    ax.set_xscale('log', base=2); ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel('circuit layers L'); ax.set_ylabel('Testing perplexity')
    ax.set_title('{}, Wikitext-2, EQPA depth sweep'.format(label), fontsize=10)
    ax.grid(True, which='both', alpha=0.25, lw=0.5); ax.legend(frameon=True, fontsize=6.5)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / 'v2-L_fig2_{}_eqpa.{}'.format(stem, ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    for r in rows:
        print(stem, 'L={:<4d} {}/{} ep  last {:.4f}  ep{} {}  per-epoch {}  qgrad {}'.format(
            r['depth_L'], r['epochs_done'], total, r['test_ppl_last'], COMMON_EPOCH,
            r['test_ppl_epoch{}'.format(COMMON_EPOCH)], r['ppl_per_epoch'], r['quantum_grad_norm_per_epoch']))
