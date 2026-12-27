#!/usr/bin/env python3
"""Plot Fig. 2 (Gemma panel, gemma-2-2b) of arXiv:2410.09846 with EQPA v2.

    python tools/plot_fig2_v2.py [outputs_dir]

LoRA and QPA: our earlier reruns, read from baseline/fig2_gemma-2-2b_lora_qpa.csv (not rerun).
EQPA: the NEW EQPA v2 runs (E1 circuit + MLP sharing) from outputs/eqpa_v2_*/summary.json
(status COMPLETE). The figure itself does not say "v2"; the file names do:
    outputs/fig2_gemma-2-2b_eqpa_v2.png, outputs/fig2_gemma-2-2b_eqpa_v2.pdf, outputs/fig2_gemma-2-2b_results_v2.csv
Needs only matplotlib (works on a laptop after copying outputs/ back).
"""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'outputs'
BASELINE = HERE / 'baseline' / 'fig2_gemma-2-2b_lora_qpa.csv'
STEM = 'fig2_gemma-2-2b'
GROUPS = [  # (method key, label, colour, marker) - same styles as the earlier figure
    ('lora', 'LoRA', '#d1495b', 'o'),
    ('qpa', 'QPA (RY+CNOT)', '#7b8fc7', 's'),
    ('eqpa', 'EQPA (RZZ+RX, ours)', '#2a9d8f', '^'),
]

rows = []
with open(BASELINE, newline='', encoding='utf-8') as handle:
    for r in csv.DictReader(handle):
        if r['method'] in ('lora', 'qpa'):
            rows.append(dict(r, source='baseline (earlier run)', sharing='',
                             trainable_parameters=int(r['trainable_parameters']), test_ppl=float(r['test_ppl'])))

new = 0
for summary_path in sorted(root.glob('eqpa_v2_*/summary.json')):
    run = summary_path.parent
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('status') != 'COMPLETE':
        continue
    config = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
    if config.get('mapper') != 'sharing':
        sys.exit('{} is not an EQPA v2 (sharing) run'.format(run))
    rows.append(dict(run=run.name, method='eqpa', rank=config['rank'],
                     n_mlp=config.get('chunk_size', ''), qubits=config.get('qubits', ''),
                     quantum_parameters=config.get('quantum_parameters', ''),
                     trainable_parameters=config['trainable_parameters'],
                     test_loss=summary['final_test_loss'], test_ppl=summary['final_test_perplexity'],
                     train_hours=round(summary['total_training_seconds'] / 3600, 3),
                     source='EQPA v2 (this package)', sharing=config.get('sharing')))
    new += 1

if not new:
    sys.exit('No completed EQPA v2 runs under {}'.format(root))
sharings = sorted({r['sharing'] for r in rows if r['method'] == 'eqpa'})
if len(sharings) > 1:
    print('Note: EQPA v2 runs with several sharing values {}; all are drawn as one curve. '
          'Move the extra runs out of outputs/ to plot one value.'.format(sharings))

fields = ['run', 'method', 'source', 'sharing', 'rank', 'n_mlp', 'qubits', 'quantum_parameters',
          'trainable_parameters', 'test_loss', 'test_ppl', 'train_hours']
with open(root / '{}_results_v2.csv'.format(STEM), 'w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: (r['method'], r['trainable_parameters'])))

fig, ax = plt.subplots(figsize=(4.2, 3.4))
for key, label, colour, marker in GROUPS:
    points = sorted((r['trainable_parameters'], r['test_ppl']) for r in rows if r['method'] == key)
    if points:
        xs, ys = zip(*points)
        ax.plot(xs, ys, marker=marker, color=colour, mfc=colour, mec='#333', mew=0.6, lw=1.2,
                ms=6, alpha=0.9, label=label)
ax.set_xscale('log')
ax.set_xlabel('# Trainable Parameters')
ax.set_ylabel('Testing perplexity')
ax.set_title('Gemma-2 (gemma-2-2b), WikiText-2 (our reruns)')
ax.grid(True, which='both', alpha=0.25, lw=0.5)
ax.legend(frameon=True, fontsize=8)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(root / '{}_eqpa_v2.{}'.format(STEM, ext), dpi=200, bbox_inches='tight')
print('Wrote {} and {}_eqpa_v2.png/.pdf ({} EQPA v2 runs + {} baseline rows)'.format(
    root / '{}_results_v2.csv'.format(STEM), STEM, new, len(rows) - new))
for r in sorted(rows, key=lambda r: (r['method'], r['trainable_parameters'])):
    print('{:5s} params {:>9,d}  PPL {:.5f}  ({})'.format(r['method'], r['trainable_parameters'], r['test_ppl'], r['run']))
