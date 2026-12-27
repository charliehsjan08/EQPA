#!/usr/bin/env python3
"""Print test perplexity after each finished epoch for every run in outputs/ (works while jobs run).

    python tools/summarize.py [outputs] [--csv results/qpa_sharing_gpt2.csv]

Compares with the v1 3-epoch numbers in results/v1_baseline_gpt2_lora_qpa.csv (plain QPA, LoRA r4).
Plain python, no torch needed.
"""
import csv
import json
import sys
from pathlib import Path

args = sys.argv[1:]
out_csv = None
if '--csv' in args:
    k = args.index('--csv'); out_csv = Path(args[k + 1]); del args[k:k + 2]
root = Path(args[0] if args else Path(__file__).resolve().parent.parent / 'outputs')
base = {}
bpath = Path(__file__).resolve().parent.parent / 'results' / 'v1_baseline_gpt2_lora_qpa.csv'
if bpath.exists():
    for row in csv.DictReader(bpath.open()):
        base[row['run']] = float(row['test_ppl'])

rows = []
for d in sorted(root.glob('qpa*')):
    m = d / 'epoch_metrics.json'
    cfg = d / 'run_config.json'
    if not m.exists():
        continue
    hist = json.loads(m.read_text())
    c = json.loads(cfg.read_text()) if cfg.exists() else {}
    n = c.get('chunk_size')
    ppl = [h['test']['perplexity'] for h in hist]
    hours = sum(h['training']['seconds'] + h['test']['seconds'] for h in hist) / 3600
    rows.append(dict(run=d.name, n_mlp=n, sharing=c.get('sharing'), qubits=c.get('qubits'),
                     params=c.get('trainable_parameters'), epochs_done=len(hist),
                     ppl_ep1=ppl[0], ppl_ep2=ppl[1] if len(ppl) > 1 else None,
                     ppl_ep3=ppl[2] if len(ppl) > 2 else None, hours=round(hours, 2),
                     v1_qpa_ep3=base.get('qpa_n{}'.format(n))))

fmt = lambda x: '{:.4f}'.format(x) if isinstance(x, float) else ('-' if x is None else str(x))
cols = ['run', 'params', 'epochs_done', 'ppl_ep1', 'ppl_ep2', 'ppl_ep3', 'v1_qpa_ep3', 'hours']
print('  '.join('{:>22}'.format(c) if i == 0 else '{:>10}'.format(c) for i, c in enumerate(cols)))
for r in rows:
    print('  '.join('{:>22}'.format(fmt(r[c])) if i == 0 else '{:>10}'.format(fmt(r[c])) for i, c in enumerate(cols)))
if 'lora_r4' in base:
    print('reference: LoRA r4 (v1, 3 epochs) test PPL {:.4f}'.format(base['lora_r4']))
print('Compare sharing rows with the qpa_n<N> control row at the SAME epoch.')
if out_csv:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['run'])
        w.writeheader(); w.writerows(rows)
    print('wrote', out_csv)
