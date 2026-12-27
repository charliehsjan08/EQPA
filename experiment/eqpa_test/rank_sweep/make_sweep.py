#!/usr/bin/env python3
"""Write <model>/sweep.tsv for the EQPA v2 rank sweep: r = 1, 2, 4, 8, 16, 32, 64 at ONE sharing s and ONE n_mlp.

    python make_sweep.py gpt2       --sharing 0.67 --chunk 2048
    python make_sweep.py gemma-2-2b --sharing 0.67 --chunk 8192

Run on the PC (plain Python, no packages) before uploading. Rows 0-6 = r 1..64.
"""
import argparse
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('model', choices=['gpt2', 'gemma-2-2b'])
p.add_argument('--sharing', type=float, required=True)
p.add_argument('--chunk', type=int, required=True)
p.add_argument('--ranks', default='1,2,4,8,16,32,64')
a = p.parse_args()
assert 0 <= a.sharing <= 1
ranks = [int(r) for r in a.ranks.split(',')]
out = Path(__file__).resolve().parent / a.model / 'sweep.tsv'
out.write_text('task\tmethod\trank\tchunk\tsharing\n' + ''.join(
    '{}\teqpa_v2\t{}\t{}\t{:g}\n'.format(i, r, a.chunk, a.sharing) for i, r in enumerate(ranks)), newline='\n')
print(out.read_text())
