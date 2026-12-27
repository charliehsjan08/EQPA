#!/usr/bin/env python3
"""Compare the Qiskit runs (outputs/qiskit_*) with the earlier TorchQuantum runs of the same settings.

    python tools/compare_tq.py            # prints a table and writes outputs/qiskit_vs_torchquantum.csv
Reference numbers: REF below (per-epoch), full table in baseline/fig2_gpt2_results_v2_torchquantum.csv.
Uses the last finished epoch, so it also works while runs are still going.
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
# Test perplexity after epochs 1, 2, 3 of the earlier TorchQuantum runs (same seed and settings).
# EQPA v2 s=0.5: eqpa_fig2/v2_sharing/gpt2/results/outputs; QPA: eqpa_fig2/v1/gpt2/results/outputs.
REF = {('eqpa', 256): [1.60985, 1.59723, 1.59452], ('eqpa', 2048): [1.59818, 1.58160, 1.57874],
       ('qpa', 256): [1.63170, 1.62576, 1.62393], ('qpa', 2048): [1.60239, 1.58808, 1.58506]}

rows = []
for run in sorted((HERE / 'outputs').glob('qiskit_*')):
    metrics = run / 'epoch_metrics.json'
    summary = run / 'summary.json'
    if summary.exists() and json.loads(summary.read_text()).get('status') == 'COMPLETE':
        s = json.loads(summary.read_text())
        epoch, ppl = s['completed_epochs'], s['final_test_perplexity']
    elif metrics.exists():
        m = json.loads(metrics.read_text())
        m = m if isinstance(m, list) else m.get('history', [m])
        last = m[-1]
        epoch, ppl = last.get('epoch'), last.get('test', {}).get('perplexity', last.get('test_perplexity'))
    else:
        continue
    method = 'qpa' if run.name.startswith('qiskit_qpa') else 'eqpa'
    n = int(run.name.split('_n')[-1].split('_')[0])
    tq = REF.get((method, n), [None] * 3)[epoch - 1] if epoch else None
    rows.append(dict(run=run.name, method=method, n_mlp=n, epoch=epoch, qiskit_ppl=ppl, torchquantum_ppl=tq,
                     difference=None if tq is None else ppl - tq))
print('{:<32} {:>6} {:>5} {:>12} {:>16} {:>11}'.format('run', 'n_mlp', 'epoch', 'Qiskit PPL', 'TorchQuantum PPL', 'difference'))
for r in rows:
    print('{run:<32} {n_mlp:>6} {epoch:>5} {qiskit_ppl:>12.5f} {tq:>16} {d:>11}'.format(
        tq='{:.5f}'.format(r['torchquantum_ppl']) if r['torchquantum_ppl'] else '-',
        d='{:+.5f}'.format(r['difference']) if r['difference'] is not None else '-', **r))
out = HERE / 'outputs' / 'qiskit_vs_torchquantum.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['run'])
    w.writeheader(); w.writerows(rows)
print('wrote', out)
