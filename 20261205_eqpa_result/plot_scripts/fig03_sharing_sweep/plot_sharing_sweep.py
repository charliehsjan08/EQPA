#!/usr/bin/env python3
"""EQPA v2 sharing sweep (linear LR): plot test PPL for s = 0, 0.25, 0.5, 0.67, 0.75, 1 at every n_mlp. No training.

    python tools/plot_sharing_sweep.py            (run on the PC from eqpa_test/sharing_sweep, after download)

Reads, per model (gpt2, gemma-2-2b):
  <model>/results/outputs/eqpa_v2_s<s>_n<n>/          s = 0, 0.25, 0.75, 1 (this sweep)
  ../../eqpa/eqpa_v2/<model>/results/outputs/...       s = 0.5 (finished 2026-11-26/27, same code and settings)
  ../../../results/fig2_main/v1_fig2_<model>_results.csv EQPA v1 (dense MLP, no sharing), dashed reference
Writes png/pdf into figures/sharing_sweep/ and csv into results/sharing_sweep/ (or both into argv[1]): v2-sweep_fig2_<model>_eqpa.png/.pdf and v2-sweep_fig2_<model>_results.csv.
Left: PPL vs # trainable parameters, one line per s, plus v1 LoRA (r 1..32), QPA and EQPA dense (dashed).
Right: PPL vs s, one line per n_mlp; horizontal reference lines in the n_mlp colour: dotted = v1 EQPA dense,
dashed = QPA at that n_mlp; black dashed = LoRA r4 (the rank all QPA/EQPA runs use).
"""
import csv, json, re, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
PROJECT = HERE.parent.parent.parent
# 2026-12-01 layout: png/pdf -> figures/sharing_sweep, csv -> results/sharing_sweep (argv[1] puts both in one folder)
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / 'figures' / 'sharing_sweep'
CSV_OUT = OUT if len(sys.argv) > 1 else PROJECT / 'results' / 'sharing_sweep'
OUT.mkdir(parents=True, exist_ok=True); CSV_OUT.mkdir(parents=True, exist_ok=True)
S_VALUES = [0.0, 0.25, 0.5, 0.67, 0.75, 1.0]
S_COLOUR = {0.0: '#264653', 0.25: '#2a9d8f', 0.5: '#c9a227', 0.67: '#9b5de5', 0.75: '#f4a261', 1.0: '#e76f51'}
LABEL = {'gpt2': 'GPT-2', 'gemma-2-2b': 'Gemma-2-2b'}
FIELDS = ['run', 'sharing', 'n_mlp', 'qubits', 'trainable_parameters', 'test_loss', 'test_ppl', 'train_hours', 'source']


def load(root, source):
    rows = []
    for sp in sorted(Path(root).glob('eqpa_v2_s*_n*/summary.json')):
        s = json.loads(sp.read_text(encoding='utf-8'))
        if s.get('status') != 'COMPLETE':
            continue
        c = json.loads((sp.parent / 'run_config.json').read_text(encoding='utf-8'))
        assert c.get('mapper') == 'sharing', sp
        rows.append(dict(run=sp.parent.name, sharing=float(c['sharing']), n_mlp=int(c['chunk_size']),
                         qubits=c.get('qubits', ''), trainable_parameters=int(c['trainable_parameters']),
                         test_loss=s['final_test_loss'], test_ppl=s['final_test_perplexity'],
                         train_hours=round(s['total_training_seconds'] / 3600, 3), source=source))
    return rows


for stem in ('gpt2', 'gemma-2-2b'):
    rows = load(HERE / stem / 'results' / 'outputs', 'eqpa_test/sharing_sweep')
    rows = [r for r in rows if r['sharing'] != 0.5] + [
        r for r in load(PROJECT / 'experiment' / 'eqpa_fig2' / 'v2_sharing' / stem / 'results' / 'outputs', 'eqpa/eqpa_v2')
        if r['sharing'] == 0.5]
    if not rows:
        print('{}: no runs yet'.format(stem)); continue
    rows.sort(key=lambda r: (r['sharing'], r['n_mlp']))
    with open(CSV_OUT / 'v2-sweep_fig2_{}_results.csv'.format(stem), 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    v1_csv = PROJECT / 'results' / 'fig2_main' / 'v1_fig2_{}_results.csv'.format(stem)
    v1_rows = list(csv.DictReader(open(v1_csv, encoding='utf-8')))
    v1 = sorted((int(r['trainable_parameters']), float(r['test_ppl']), int(r['n_mlp']))
                for r in v1_rows if r['method'] == 'eqpa')
    qpa = sorted((int(r['trainable_parameters']), float(r['test_ppl']), int(r['n_mlp']))
                 for r in v1_rows if r['method'] == 'qpa')
    lora = sorted((int(r['trainable_parameters']), float(r['test_ppl']), int(r['rank']))
                  for r in v1_rows if r['method'] == 'lora')
    lora_r4 = [y for _, y, k in lora if k == 4][0]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    xs, ys, _ = zip(*v1)
    ax.plot(xs, ys, color='#888', ls='--', marker='x', lw=1.0, label='EQPA v1 (dense, no sharing)')
    px, py, _ = zip(*qpa)
    ax.plot(px, py, color='#7b8fc7', ls='--', marker='s', mfc='none', lw=1.0, ms=5, label='QPA (RY+CNOT)')
    px, py, _ = zip(*lora)
    ax.plot(px, py, color='#d1495b', ls='--', marker='o', mfc='none', lw=1.0, ms=5, label='LoRA r1–32')
    for s in S_VALUES:
        pts = sorted((r['trainable_parameters'], r['test_ppl']) for r in rows if r['sharing'] == s)
        if pts:
            px, py = zip(*pts)
            ax.plot(px, py, marker='o', color=S_COLOUR[s], mec='#333', mew=0.6, lw=1.2, ms=5, label='s = {:g}'.format(s))
    ax.set_xscale('log'); ax.set_xlabel('# Trainable Parameters'); ax.set_ylabel('Testing perplexity')
    ax.set_title('{}, Wikitext-2, EQPA sharing sweep'.format(LABEL[stem]), fontsize=10)
    ax.legend(frameon=True, fontsize=7, ncol=2)
    ns = sorted({r['n_mlp'] for r in rows})
    cmap = plt.get_cmap('viridis')
    for k, n in enumerate(ns):
        pts = sorted((r['sharing'], r['test_ppl']) for r in rows if r['n_mlp'] == n)
        colour = cmap(k / max(1, len(ns) - 1))
        px, py = zip(*pts)
        bx.plot(px, py, marker='o', color=colour, mec='#333', mew=0.6, lw=1.2, ms=5, label='n_mlp = {}'.format(n))
        ref = [y for _, y, m in v1 if m == n]
        if ref:
            bx.axhline(ref[0], color=colour, ls=':', lw=0.9)
        ref = [y for _, y, m in qpa if m == n]
        if ref:
            bx.axhline(ref[0], color=colour, ls='--', lw=0.9)
    bx.axhline(lora_r4, color='k', ls='--', lw=1.0)
    from matplotlib.lines import Line2D
    style_handles = ([Line2D([], [], color='#555', ls=':', label='EQPA v1 dense (same n_mlp)'),
                                      Line2D([], [], color='#555', ls='--', label='QPA (same n_mlp)'),
                                      Line2D([], [], color='k', ls='--', label='LoRA r4 (same rank as QPA/EQPA)')])
    bx.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0]); bx.set_xlabel('sharing ratio s'); bx.set_ylabel('Testing perplexity')
    bx.set_title('PPL vs s (colour = n_mlp)', fontsize=10)
    bx.legend(handles=[h for h in bx.get_lines() if h.get_label().startswith('n_mlp')],
              frameon=True, fontsize=7, loc='upper right', ncol=2)
    for a in (ax, bx):
        a.grid(True, which='both', alpha=0.25, lw=0.5)
    fig.legend(handles=list(style_handles), loc='lower right', bbox_to_anchor=(0.98, 0.0), ncol=3, fontsize=8,
               frameon=False, title='right panel, horizontal lines:', title_fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / 'v2-sweep_fig2_{}_eqpa.{}'.format(stem, ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('{}: {} runs -> v2-sweep_fig2_{}_eqpa.png'.format(stem, len(rows), stem))
    for r in rows:
        print('  s={:<5g} n_mlp={:<6d} params {:>9,d}  PPL {:.5f}'.format(r['sharing'], r['n_mlp'], r['trainable_parameters'], r['test_ppl']))
