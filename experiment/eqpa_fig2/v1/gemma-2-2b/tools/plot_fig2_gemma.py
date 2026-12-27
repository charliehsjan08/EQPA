#!/usr/bin/env python3
"""Plot Fig. 2 (second panel, Gemma) of arXiv:2410.09846 from our own runs, with EQPA added.

    python tools/plot_fig2_gemma.py [outputs_dir]

Reads every outputs/<run>/summary.json (status COMPLETE) and run_config.json, and writes
outputs/fig2_gemma-2-2b_eqpa_v1.png, outputs/fig2_gemma-2-2b_eqpa_v1.pdf and outputs/fig2_gemma-2-2b_results_v1.csv.
Only our reruns are plotted; no numbers are taken from the paper.
Needs only matplotlib (works on a laptop after copying outputs/ back).
"""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'outputs'
GROUPS = [  # (method key, label, colour, marker) - LoRA/QPA styled like the paper's figure
    ('lora', 'LoRA', '#d1495b', 'o'),
    ('qpa', 'QPA (RY+CNOT)', '#7b8fc7', 's'),
    ('eqpa', 'EQPA (RZZ+RX, |+⟩ⁿ, ours)', '#2a9d8f', '^'),
    ('eqpa0', 'EQPA (RZZ+RX, |0⟩ⁿ, ours)', '#9b5de5', 'D'),
]

rows = []
for summary_path in sorted(root.glob('*/summary.json')):
    run = summary_path.parent
    if run.name.startswith(('quick', 'smoke')):
        continue
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('status') != 'COMPLETE':
        continue
    config = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
    method = 'lora' if config['adapter_method'] == 'lora' else (
        ('eqpa0' if config.get('init_state') == 'zero' else 'eqpa') if config.get('ansatz') == 'E1' else 'qpa')
    rows.append(dict(run=run.name, method=method, rank=config['rank'],
                     n_mlp=config.get('chunk_size', ''), qubits=config.get('qubits', ''),
                     quantum_parameters=config.get('quantum_parameters', ''),
                     trainable_parameters=config['trainable_parameters'],
                     test_loss=summary['final_test_loss'], test_ppl=summary['final_test_perplexity'],
                     train_hours=round(summary['total_training_seconds'] / 3600, 3)))

if not rows:
    sys.exit('No completed runs under {}'.format(root))

with open(root / 'fig2_gemma-2-2b_results_v1.csv', 'w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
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
    fig.savefig(root / 'fig2_gemma-2-2b_eqpa_v1.{}'.format(ext), dpi=200)
print('Wrote {} runs to {}'.format(len(rows), root / 'fig2_gemma-2-2b_results_v1.csv'))
for r in sorted(rows, key=lambda r: (r['method'], r['trainable_parameters'])):
    print('{:6s} params {:>9,d}  PPL {:.5f}  ({})'.format(r['method'], r['trainable_parameters'], r['test_ppl'], r['run']))
