#!/usr/bin/env python3
"""Small, self-contained demo of the Qiskit circuits used in QPA / EQPA (runs on a laptop CPU in seconds).

    python demo.py                 # default: 4 qubits, L = 2 blocks
    python demo.py --qubits 7 --blocks 8

What it shows:
  1. the two circuits as Qiskit draws them (QPA: RY + CNOT from |0>^n; EQPA E1: RZZ + RX from |+>^n);
  2. the 2^n probabilities p_i returned by the Qiskit Aer statevector simulator;
  3. the Z2 symmetry of EQPA: p_i = p_{2^n-1-i} (the circuit commutes with X on every qubit);
  4. the parameter-shift gradient used for training, compared with a finite-difference gradient;
  5. the same probabilities estimated from measurement shots (what a real QPU would give).
Needs: qiskit, qiskit-aer, numpy, torch (pip install qiskit qiskit-aer numpy torch).
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from qiskit_circuits import AerProbabilityRunner, QiskitQLayer, build_circuit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--qubits', type=int, default=4)
p.add_argument('--blocks', type=int, default=2)
p.add_argument('--shots', type=int, default=20000)
a = p.parse_args()
n, L = a.qubits, a.blocks
torch.manual_seed(0)

for ansatz, title in (('RY_CNOT', 'QPA (authors): |0>^n, L x [RY -> CNOT ladder]'),
                      ('E1', 'EQPA (ours, E1): |+>^n, L x [RZZ chain -> RX]')):
    print('=' * 80 + '\n' + title)
    qc, theta = build_circuit(ansatz, n, 1)
    print(qc.draw(output='text', fold=-1, reverse_bits=True))   # one block; training repeats it L times

    layer = QiskitQLayer(L, n, ansatz=ansatz)                    # same class as used in training
    K = layer.theta.numel()
    probs = layer.probabilities()
    print('{} trainable angles; sum p = {:.12f}'.format(K, probs.sum().item()))
    print('p_i =', np.array2string(probs.detach().numpy(), precision=4, max_line_width=100))
    sym = (probs - probs.flip(0)).abs().max().item()
    print('max |p_i - p_(2^n-1-i)| = {:.1e}  ({})'.format(
        sym, 'Z2 symmetric, as the EQNN theory says' if ansatz == 'E1' else 'no symmetry for QPA'))

    # parameter-shift gradient (what training uses) vs central finite differences
    weights = torch.randn(2 ** n, dtype=torch.float64)
    (weights.float() * probs).sum().backward()
    g_shift = layer.theta.grad.reshape(-1).double().numpy()
    runner = AerProbabilityRunner(ansatz, n, L)
    t0 = layer.theta.detach().double().reshape(-1).numpy()
    eps = 1e-4
    plus = np.tile(t0, (K, 1)) + eps * np.eye(K)
    minus = np.tile(t0, (K, 1)) - eps * np.eye(K)
    g_fd = (runner.probabilities(plus) - runner.probabilities(minus)) @ weights.numpy() / (2 * eps)
    print('parameter-shift vs finite-difference gradient: max rel. diff = {:.1e}'.format(
        np.abs(g_shift - g_fd).max() / np.abs(g_fd).max()))

    # finite shots, as on hardware
    shot_runner = AerProbabilityRunner(ansatz, n, L, shots=a.shots, seed=1)
    p_shots = shot_runner.probabilities(t0[None])[0]
    print('{} shots: max |p_shots - p_exact| = {:.1e} (expected ~ 1/sqrt(shots) = {:.1e})'.format(
        a.shots, np.abs(p_shots - probs.detach().double().numpy()).max(), a.shots ** -0.5))
