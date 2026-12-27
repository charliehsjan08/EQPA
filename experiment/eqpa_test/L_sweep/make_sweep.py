#!/usr/bin/env python3
"""Write <model>/sweep.tsv for the EQPA v2 L (circuit depth) sweep at one rank, one sharing s and one n_mlp.

    python make_sweep.py gpt2       --rank 4  --sharing 0.75 --chunk 2048
    python make_sweep.py gemma-2-2b --rank 16 --sharing 0.75 --chunk 8192
L = 8 is NOT run (reused from ../rank_sweep). Rows 0-4 = L 16, 32, 64, 128, 256; rows 5-7 = L 1, 2, 4 (added 2026-12-01).
"""
import argparse
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('model', choices=['gpt2', 'gemma-2-2b'])
p.add_argument('--rank', type=int, required=True)
p.add_argument('--sharing', type=float, required=True)
p.add_argument('--chunk', type=int, required=True)
p.add_argument('--depths', default='16,32,64,128,256,1,2,4')
a = p.parse_args()
out = Path(__file__).resolve().parent / a.model / 'sweep.tsv'
out.write_text('task\tmethod\trank\tchunk\tsharing\tdepth\n' + ''.join(
    '{}\teqpa_v2\t{}\t{}\t{:g}\t{}\n'.format(i, a.rank, a.chunk, a.sharing, int(L))
    for i, L in enumerate(a.depths.split(','))), newline='\n')
print(out.read_text())
