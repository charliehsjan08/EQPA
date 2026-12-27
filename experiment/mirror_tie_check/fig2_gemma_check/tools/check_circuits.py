#!/usr/bin/env python3
"""fig2_gemma_check circuit test: EQPA |+>^n (eqpa_lora.py) and EQPA |0>^n (eqpa_zero_lora.py).
Adapted from ../eqpa_fig2/gemma/tools/check_circuits.py. Runs in seconds; no training.

    python tools/check_circuits.py

For n = 5..10 qubits and L = 8 it checks, for both sources:
  1. the number of quantum parameters (QPA: n*L RY angles; EQPA: (2n-1)*L),
  2./3. that QLayer.forward() equals the authors' post-processing applied to an
     independent numpy simulation that reads the same angles (so gate order, wires and
     conventions are what we think; the post-processing is strictly monotonic in p_i),
  4. that every angle gets a nonzero gradient,
  5. |+>^n: p_i == p_{2^n-1-i} and at most 2^(n-1) distinct probabilities;
     |0>^n: the mirror tie is BROKEN (p differs from its mirror),
and prints the hypernetwork parameter counts for the chunk sizes used here (both
inputs have the same count; the initial state has no parameters).
"""
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
SOURCES = {'eqpa': HERE / 'qpa_src' / 'eqpa_lora.py', 'eqpa0': HERE / 'qpa_src' / 'eqpa_zero_lora.py'}
INIT = {'eqpa': 'plus', 'eqpa0': 'zero'}
L = 8
WEIGHTS = 256000 * 4 + 4 * 2048        # LoRA rank 4 on google/gemma-2b lm_head (GEMMA edit)
CHUNKS = [16258, 32768, 65536]
PAPER_QPA = {16258: 575154, 32768: 1119944, 65536: 2201248}  # Table 9 (QPA = EQPA - (qubits-1)*L)


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- numpy reference
def apply_1q(psi, gate, wire, n):
    psi = psi.reshape([2] * n)
    psi = np.moveaxis(np.tensordot(gate, psi, axes=([1], [wire])), 0, wire)
    return psi.reshape(-1)


def bits(n):
    idx = np.arange(2 ** n)
    return (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1   # wire 0 = most significant bit


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def angle(op):
    return float(op.params.detach().cpu().reshape(-1)[0])


def reference_state(layer, kind, n):
    b = bits(n)
    if kind == 'qpa':
        psi = np.zeros(2 ** n, dtype=complex); psi[0] = 1
        for k in range(layer.n_blocks):
            for q in range(n):
                psi = apply_1q(psi, ry(angle(layer.ry_layers[k].ops_all[q])), q, n)
            for c in range(n - 1):                      # CNOT(c, c+1), in order
                flip = b[:, c] == 1
                target = np.arange(2 ** n) ^ (1 << (n - 2 - c))
                new = psi.copy(); new[flip] = psi[target[flip]]; psi = new
        return psi
    psi = np.ones(2 ** n, dtype=complex) / np.sqrt(2 ** n) if layer.init_state == 'plus' else \
        np.eye(2 ** n, dtype=complex)[0]
    for k in range(layer.n_blocks):
        for j in range(n - 1):                          # RZZ(t) = exp(-i t Z_j Z_{j+1} / 2)
            zz = 1 - 2 * (b[:, j] ^ b[:, j + 1])
            psi = psi * np.exp(-0.5j * angle(layer.rzz_layers[k].ops_all[j]) * zz)
        for q in range(n):
            psi = apply_1q(psi, rx(angle(layer.rx_layers[k].ops_all[q])), q, n)
    return psi


def postprocess(p, n):
    x = (0.6 * np.tanh(0.1 * 2 ** (n - 1) * p)) ** 0.15
    return x - x.mean()


# ---------------------------------------------------------------- checks
def main():
    torch.manual_seed(0)
    modules = {kind: load(path) for kind, path in SOURCES.items()}
    failures = []
    print('{:5s} {:>2s} {:>7s} {:>10s} {:>9s} {:>9s} {:>9s}'.format(
        'src', 'n', 'q-param', 'output err', 'min |g|', 'sym err', 'distinct'))
    for kind, module in modules.items():
        for n in range(4, 11):
            layer = module.QLayer(L, n)
            nq = sum(p.numel() for p in layer.parameters())
            want = (2 * n - 1) * L
            out = layer().reshape(-1)
            psi = reference_state(layer, kind, n)
            p = np.abs(psi) ** 2
            out_err = float(np.abs(out.detach().cpu().numpy() - postprocess(p, n)).max())
            weights = torch.randn_like(out)
            (out * weights).sum().backward()
            grads = torch.cat([q.grad.reshape(-1).abs() for q in layer.parameters()])
            sym = float(np.abs(p - p[::-1]).max())
            distinct = len(np.unique(np.round(p, 10)))
            print('{:5s} {:2d} {:7d} {:10.1e} {:9.1e} {:9.1e} {:9d}'.format(
                kind, n, nq, out_err, float(grads.min()), sym, distinct))
            if nq != want:
                failures.append('{} n={}: {} quantum params, expected {}'.format(kind, n, nq, want))
            if out_err > 1e-4:
                failures.append('{} n={}: forward() differs from numpy reference by {}'.format(kind, n, out_err))
            if float(grads.min()) == 0:
                failures.append('{} n={}: an angle has zero gradient'.format(kind, n))
            if layer.init_state != INIT[kind]:
                failures.append('{}: init_state is {}, expected {}'.format(kind, layer.init_state, INIT[kind]))
            if INIT[kind] == 'plus' and (sym > 1e-6 or distinct > 2 ** (n - 1)):
                failures.append('eqpa n={}: Z2 symmetry check failed ({}, {})'.format(n, sym, distinct))
            if INIT[kind] == 'zero' and sym < 1e-4:
                failures.append('eqpa0 n={}: mirror tie unexpectedly present ({})'.format(n, sym))

    print('\nTrainable hypernetwork parameters (rank 4, L = 8):')
    print('{:>6s} {:>6s} {:>9s} {:>9s} {:>9s} {:>9s}'.format('n_mlp', 'qubits', 'EQPA|+>', 'EQPA|0>', 'paperQPA', 'diff'))
    for chunk in CHUNKS:
        counts = {}
        for kind, module in modules.items():
            net = module.QT_HyperNet(WEIGHTS, 1, 1, chunk, L)
            counts[kind] = sum(p.numel() for p in net.parameters())
            qubits = net.n_qubit
        print('{:6d} {:6d} {:9d} {:9d} {:9d} {:+9d}'.format(
            chunk, qubits, counts['eqpa'], counts['eqpa0'], PAPER_QPA[chunk], counts['eqpa'] - PAPER_QPA[chunk]))
        if counts['eqpa'] != counts['eqpa0'] or counts['eqpa'] - PAPER_QPA[chunk] != (qubits - 1) * L:
            failures.append('EQPA n_mlp={}: unexpected parameter count'.format(chunk))

    print('\nCIRCUIT CHECK: ' + ('PASS' if not failures else 'FAIL'))
    for line in failures:
        print('  - ' + line)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
