#!/usr/bin/env python3
"""Plot Fig. 2 (Gemma panel, gemma-2-2b) of arXiv:2410.09846 with EQPA v2 at rank r = 16.

    python tools/plot_fig2_v2.py [outputs_dir] [--rank 16] [--sharing 0.75 0] [--out DIR] [--csv-out DIR]

2026-12-08: EQPA now uses r = 16 (best gemma-2-2b rank of eqpa_test/rank_sweep). One figure per sharing value:
    v2-r16s0.75_fig2_gemma-2-2b_eqpa.png/.pdf + v2-r16s0.75_fig2_gemma-2-2b_results.csv
    v2-r16s0_fig2_gemma-2-2b_eqpa.png/.pdf    + v2-r16s0_fig2_gemma-2-2b_results.csv
LoRA (r = 1..32) and QPA (r = 4, as in the paper): our earlier reruns, read from
baseline/fig2_gemma-2-2b_lora_qpa.csv (not rerun).
EQPA: outputs/eqpa_v2_*/summary.json (status COMPLETE) whose run_config has the chosen rank and sharing;
other runs in outputs/ (e.g. the old r = 4, s = 0.5 ones) are ignored.
Title/legend style = experiment/plot_scripts/make_fig2.py. Needs only matplotlib (works on the PC).
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
BASELINE = HERE / 'baseline' / 'fig2_gemma-2-2b_lora_qpa.csv'
STEM = 'gemma-2-2b'
FIELDS = ['run', 'method', 'sharing', 'rank', 'n_mlp', 'qubits', 'quantum_parameters',
          'trainable_parameters', 'test_loss', 'test_ppl', 'train_hours']

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('root', nargs='?', type=Path, default=HERE / 'outputs', help='folder with eqpa_v2_*/ runs')
p.add_argument('--rank', type=int, default=16)
p.add_argument('--sharing', type=float, nargs='+', default=[0.75, 0.0])
p.add_argument('--out', type=Path, help='figure folder (default: root)')
p.add_argument('--csv-out', type=Path, help='csv folder (default: --out)')
a = p.parse_args()
out = a.out or a.root
csv_out = a.csv_out or out
out.mkdir(parents=True, exist_ok=True)
csv_out.mkdir(parents=True, exist_ok=True)

base = []
with open(BASELINE, newline='', encoding='utf-8') as handle:
    for r in csv.DictReader(handle):
        if r['method'] in ('lora', 'qpa'):
            r = dict(r, sharing='', trainable_parameters=int(r['trainable_parameters']), test_ppl=float(r['test_ppl']))
            base.append(r)
qpa_rank = sorted({int(r['rank']) for r in base if r['method'] == 'qpa'})

eqpa = []
for summary_path in sorted(a.root.glob('eqpa_v2_*/summary.json')):
    run = summary_path.parent
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('status') != 'COMPLETE':
        continue
    c = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
    if c.get('mapper') != 'sharing':
        sys.exit('{} is not an EQPA v2 (sharing) run'.format(run))
    eqpa.append(dict(run=run.name, method='eqpa', sharing=float(c['sharing']), rank=c['rank'],
                     n_mlp=c.get('chunk_size', ''), qubits=c.get('qubits', ''),
                     quantum_parameters=c.get('quantum_parameters', ''),
                     trainable_parameters=c['trainable_parameters'],
                     test_loss=summary['final_test_loss'], test_ppl=summary['final_test_perplexity'],
                     train_hours=round(summary['total_training_seconds'] / 3600, 3)))

STYLE = [  # (method, label, colour, marker) - same colours as make_fig2.py
    ('lora', 'LoRA ($r$=1–32)', '#d1495b', 'o'),
    ('qpa', 'QPA (RY+CNOT, $r$={})'.format(','.join(map(str, qpa_rank))), '#7b8fc7', 's'),
    ('eqpa', 'EQPA (RZZ+RX, $r$={}, ours)'.format(a.rank), '#2a9d8f', '^'),
]

made = 0
for s in a.sharing:
    mine = [r for r in eqpa if r['rank'] == a.rank and abs(r['sharing'] - s) < 1e-9]
    tag = 'v2-r{}s{:g}'.format(a.rank, s)
    if not mine:
        print('{}: no completed EQPA runs with r={} s={:g} under {} - skipped'.format(tag, a.rank, s, a.root))
        continue
    if len(mine) < 6:
        print('{}: only {} of 6 n_mlp finished - plotting what exists'.format(tag, len(mine)))
    rows = base + mine
    order = [m for m, *_ in STYLE]
    rows.sort(key=lambda r: (order.index(r['method']), r['trainable_parameters']))
    with open(csv_out / '{}_fig2_{}_results.csv'.format(tag, STEM), 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for key, label, colour, marker in STYLE:
        pts = sorted((r['trainable_parameters'], r['test_ppl']) for r in rows if r['method'] == key)
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker=marker, color=colour, mfc=colour, mec='#333', mew=0.6, lw=1.2,
                    ms=6, alpha=0.9, label=label)
    ax.set_xscale('log')
    ax.set_xlabel('# Trainable Parameters')
    ax.set_ylabel('Testing perplexity')
    ax.set_title('Gemma-2-2b, Wikitext-2, with Sharing ($s$={:g})'.format(s))
    ax.grid(True, which='both', alpha=0.25, lw=0.5)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / '{}_fig2_{}_eqpa.{}'.format(tag, STEM, ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    made += 1
    print('\n{} -> {}'.format(tag, out / '{}_fig2_{}_eqpa.png'.format(tag, STEM)))
    for r in mine:
        print('  {:28s} n={:>2} params {:>9,d}  PPL {:.5f}  ({} h)'.format(
            r['run'], r['qubits'], r['trainable_parameters'], r['test_ppl'], r['train_hours']))
if not made:
    sys.exit('No figure made.')
