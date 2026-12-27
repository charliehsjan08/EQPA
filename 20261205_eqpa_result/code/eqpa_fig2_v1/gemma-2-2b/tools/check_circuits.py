#!/usr/bin/env python3
"""Circuit self-test for QPA (authors) and EQPA (E1). Runs in seconds; no training.

    python tools/check_circuits.py

For n = 5..10 qubits and L = 8 it checks, for both sources:
  1. the number of quantum parameters (QPA: n*L RY angles; EQPA: (2n-1)*L),
  2./3. that QLayer.forward() equals the authors' post-processing applied to an
     independent numpy simulation that reads the same angles (so gate order, wires and
     conventions are what we think; the post-processing is strictly monotonic in p_i),
  4. that every angle gets a nonzero gradient,
  5. EQPA only: p_i == p_{2^n-1-i} (Z2 symmetry, |+>^n input) and the number of
     distinct probabilities (2^(n-1)),
and prints the total trainable parameters of the hypernetwork for each Fig. 2 chunk
size, next to the paper's Table 9 (Gemma) values for QPA.
"""
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
SOURCES = {'qpa': HERE / 'qpa_src' / 'qpa_lora.py', 'eqpa': HERE / 'qpa_src' / 'eqpa_lora.py'}
L = 8
WEIGHTS = 256000 * 4 + 4 * 2304        # LoRA rank 4 on google/gemma-2-2b lm_head (hidden 2304)
CHUNKS = [1024, 4096, 8192, 16258, 32768, 65536]
# The paper's Table 9 counts (72592 ... 2201248) assume hidden 2048. For gemma-2-2b the authors' code gives
# 38400 + 40 n + 33 n_mlp (MLP + fc1 + n*L angles), checked here instead.
PAPER_QPA = {c: 38400 + 40 * math.ceil(math.log2(math.ceil(WEIGHTS / c))) + 33 * c for c in CHUNKS}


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
        for n in range(5, 11):
            layer = module.QLayer(L, n)
            nq = sum(p.numel() for p in layer.parameters())
            want = n * L if kind == 'qpa' else (2 * n - 1) * L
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
            if kind == 'eqpa' and getattr(layer, 'init_state', '') == 'plus':
                if sym > 1e-6 or distinct > 2 ** (n - 1):
                    failures.append('eqpa n={}: Z2 symmetry check failed ({}, {})'.format(n, sym, distinct))

    print('\nTrainable hypernetwork parameters (rank 4, L = 8):')
    print('{:>6s} {:>6s} {:>9s} {:>9s} {:>9s} {:>9s}'.format('n_mlp', 'qubits', 'QPA', 'paper', 'EQPA', 'diff'))
    for chunk in CHUNKS:
        counts = {}
        for kind, module in modules.items():
            net = module.QT_HyperNet(WEIGHTS, 1, 1, chunk, L)
            counts[kind] = sum(p.numel() for p in net.parameters())
            qubits = net.n_qubit
        print('{:6d} {:6d} {:9d} {:9d} {:9d} {:+9d}'.format(
            chunk, qubits, counts['qpa'], PAPER_QPA[chunk], counts['eqpa'], counts['eqpa'] - counts['qpa']))
        if counts['qpa'] != PAPER_QPA[chunk]:
            failures.append('QPA n_mlp={}: {} params, formula says {}'.format(chunk, counts['qpa'], PAPER_QPA[chunk]))
        if counts['eqpa'] - counts['qpa'] != (qubits - 1) * L:
            failures.append('EQPA n_mlp={}: unexpected parameter difference'.format(chunk))

    print('\nCIRCUIT CHECK: ' + ('PASS' if not failures else 'FAIL'))
    for line in failures:
        print('  - ' + line)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
