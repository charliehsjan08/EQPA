"""Summarize outputs/probe_*/probe.jsonl: per run and group, |grad|, |update|, |param| and the
fraction of entries whose Adam denominator is eps-dominated, at a few steps. usage: python tools/summarize_probe.py outputs"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else 'outputs')
GROUPS = ['circuit', 'mapper_even', 'mapper_odd', 'fc1_even', 'fc1_odd', 'fc1_bias']
for run in sorted(root.glob('probe_*')):
    f = run / 'probe.jsonl'
    if not f.exists():
        print('#', run.name, 'no probe.jsonl'); continue
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if not rows:
        continue
    pick = [r for r in rows if r['step'] in (100, 1000)] + [rows[-1]]
    print('\n#', run.name, '| loss first/last {:.4f} / {:.4f}'.format(rows[0]['loss'], rows[-1]['loss']))
    print('step\tgroup\tn\t|grad|\t|update|\t|param|\tupdate/param\teps_dominated')
    for r in pick:
        for g in GROUPS:
            if g in r:
                d = r[g]; ratio = d['update'] / d['param'] if d['param'] else float('nan')
                print(f"{r['step']}\t{g}\t{d['n']}\t{d['grad']:.3e}\t{d['update']:.3e}\t{d['param']:.3e}\t{ratio:.2e}\t{d['eps_dominated']:.3f}")
    s = next((x for x in ('smoke',) if (run / 'summary.json').exists()), None)
    if s:
        sm = json.loads((run / 'summary.json').read_text())
        t = sm.get('test', {})
        print('smoke test loss', t.get('loss'), '| ppl', t.get('perplexity'))
