"""Qiskit implementation of the QPA and EQPA parameter-generating circuits.

This file replaces TorchQuantum in the training code. The circuits are built as Qiskit
`QuantumCircuit`s with symbolic `ParameterVector` angles and run on the Qiskit Aer simulator.
Gradients for training come from the parameter-shift rule, evaluated on the same simulator.

Circuits (L = n_blocks repetitions, n qubits):
  "RY_CNOT" (authors' QPA):  |0>^n, then L x [RY(theta) on every qubit -> CNOT ladder (0,1)..(n-2,n-1)]
  "E1"      (our EQPA):      |+>^n (H on every qubit), then
                             L x [RZZ(theta) on bonds (0,1)..(n-2,n-1) -> RX(theta) on every qubit]
Every E1 gate commutes with P = X^{(x)n}, so p_i = p_{2^n-1-i} (Z2 equivariant circuit).

Output: the 2^n computational-basis probabilities p_i, as a torch tensor.
  * shots = 0 (default): exact probabilities from Aer's statevector method (`save_probabilities`).
  * shots > 0: probabilities estimated from `shots` measurement samples (as on a real QPU).
The shot count is read from the environment variable QISKIT_SHOTS.

Index convention. TorchQuantum's wire w is the MOST significant bit of the basis index; Qiskit's
qubit q is the LEAST significant. Wire w is therefore placed on Qiskit qubit n-1-w, so that Qiskit's
probability vector has the same index order as the TorchQuantum state vector it replaces.

Gradient. Every trainable gate is exp(-i theta G / 2) with G a Pauli string (RY, RX, RZZ), so
    d p_i / d theta_k = [p_i(theta + pi/2 e_k) - p_i(theta - pi/2 e_k)] / 2
exactly (parameter-shift rule). The 2K shifted circuits (K angles) run in one Aer job.

Initialisation copies TorchQuantum 0.1.7 exactly: every angle is its own [1, 1] tensor drawn with
torch.nn.init.uniform_(-pi, pi), in the same gate order. With the same seed, the Qiskit model starts
from the same angles (and the same random-number state for the classical layers created after it).
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator


def build_circuit(ansatz, n_qubits, n_blocks, measure=False):
    """Return (QuantumCircuit, ParameterVector). Angle k of the vector is row-major (block, gate)."""
    n = n_qubits
    per_block = n if ansatz == 'RY_CNOT' else 2 * n - 1
    theta = ParameterVector('theta', n_blocks * per_block)
    qc = QuantumCircuit(n, name='QPA' if ansatz == 'RY_CNOT' else 'EQPA_E1')
    q = lambda wire: n - 1 - wire          # TorchQuantum wire -> Qiskit qubit (see module docstring)
    k = 0
    if ansatz == 'E1':
        for w in range(n):
            qc.h(q(w))
    for _ in range(n_blocks):
        if ansatz == 'RY_CNOT':
            for w in range(n):
                qc.ry(theta[k], q(w)); k += 1
            for w in range(n - 1):
                qc.cx(q(w), q(w + 1))
        elif ansatz == 'E1':
            for w in range(n - 1):
                qc.rzz(theta[k], q(w), q(w + 1)); k += 1
            for w in range(n):
                qc.rx(theta[k], q(w)); k += 1
        else:
            raise ValueError('unknown ansatz {}'.format(ansatz))
    assert k == len(theta)
    if measure:
        qc.measure_all()
    else:
        qc.save_probabilities(label='probabilities')
    return qc, theta


class AerProbabilityRunner:
    """Runs one parametrised circuit for a batch of angle vectors and returns probabilities."""

    def __init__(self, ansatz, n_qubits, n_blocks, shots=0, seed=2025):
        self.n_qubits, self.shots = n_qubits, int(shots)
        self.circuit, self.theta = build_circuit(ansatz, n_qubits, n_blocks, measure=self.shots > 0)
        threads = int(os.environ.get('OMP_NUM_THREADS', '1') or 1)
        # max_parallel_experiments: the 2K parameter-shift circuits run in parallel (2x faster at 10 qubits)
        self.backend = AerSimulator(method='statevector', precision='double',
                                    max_parallel_threads=threads, max_parallel_experiments=threads)
        self.rng = np.random.default_rng(seed)
        self.n_circuits = 0                  # bookkeeping: circuits executed so far

    def probabilities(self, angles):
        """angles: array [batch, K] -> numpy array [batch, 2^n]."""
        angles = np.asarray(angles, dtype=np.float64)
        binds = [{p: angles[:, k].tolist() for k, p in enumerate(self.theta)}]
        options = dict(parameter_binds=binds)
        if self.shots > 0:
            options.update(shots=self.shots, seed_simulator=int(self.rng.integers(2 ** 31)))
        result = self.backend.run(self.circuit, **options).result()
        self.n_circuits += len(angles)
        dim = 2 ** self.n_qubits
        out = np.empty((len(angles), dim))
        for j in range(len(angles)):
            if self.shots > 0:
                out[j] = 0.0
                for key, count in result.get_counts(j).items():
                    out[j, int(key.replace(' ', ''), 2)] = count / self.shots
            else:
                out[j] = np.asarray(result.data(j)['probabilities'], dtype=np.float64)
        return out


class _QiskitProbabilities(torch.autograd.Function):
    """probs = circuit(theta) on Aer; backward by the parameter-shift rule on Aer."""

    @staticmethod
    def forward(ctx, theta, runner):
        angles = theta.detach().double().cpu().numpy().reshape(1, -1)
        probs = runner.probabilities(angles)[0]
        ctx.runner = runner
        ctx.save_for_backward(theta)
        return torch.as_tensor(probs, dtype=torch.float32, device=theta.device)

    @staticmethod
    def backward(ctx, grad_probs):
        (theta,) = ctx.saved_tensors
        base = theta.detach().double().cpu().numpy().reshape(-1)
        K = base.size
        shifts = np.tile(base, (2 * K, 1))
        shifts[np.arange(K), np.arange(K)] += math.pi / 2          # rows 0..K-1:  theta + pi/2 e_k
        shifts[K + np.arange(K), np.arange(K)] -= math.pi / 2      # rows K..2K-1: theta - pi/2 e_k
        probs = ctx.runner.probabilities(shifts)
        jacobian = 0.5 * (probs[:K] - probs[K:])                    # [K, 2^n] = d p / d theta_k
        g = grad_probs.detach().double().cpu().numpy().reshape(-1)
        grad_theta = torch.as_tensor(jacobian @ g, dtype=theta.dtype, device=theta.device)
        return grad_theta.reshape(theta.shape), None


class QiskitQLayer(nn.Module):
    """Drop-in replacement for the TorchQuantum QLayer of qpa_lora.py / eqpa_lora.py.

    forward() returns the same post-processed column vector as the original:
        x = (beta * tanh(gamma * 2^(n-1) * p))^alpha - mean(...),   shape [2^n, 1].
    """

    def __init__(self, n_blocks, n_qubits_, ansatz='E1', init_state=None):
        super().__init__()
        if ansatz not in ('E1', 'RY_CNOT'):
            raise ValueError(ansatz)
        self.ansatz = ansatz
        self.init_state = init_state or ('plus' if ansatz == 'E1' else 'zero')
        if (ansatz, self.init_state) not in (('E1', 'plus'), ('RY_CNOT', 'zero')):
            raise ValueError('only E1 with |+>^n and RY_CNOT with |0>^n are implemented')
        self.n_wires, self.n_blocks = n_qubits_, n_blocks
        n = n_qubits_
        per_block = n if ansatz == 'RY_CNOT' else 2 * n - 1
        self.expected_n_params = n_blocks * per_block
        # Same draws, in the same order, as TorchQuantum's per-gate [1, 1] parameters.
        draws = []
        for _ in range(n_blocks):
            for _ in range(per_block):
                p = torch.empty([1, 1], dtype=torch.float32)
                torch.nn.init.uniform_(p, -np.pi, np.pi)
                draws.append(p.reshape(()))
        self.theta = nn.Parameter(torch.stack(draws).reshape(n_blocks, per_block))
        self.shots = int(os.environ.get('QISKIT_SHOTS', '0') or 0)
        self.runner = AerProbabilityRunner(ansatz, n, n_blocks, shots=self.shots)
        self.backend_name = 'qiskit_aer.AerSimulator(statevector)' + (
            ', shots={}'.format(self.shots) if self.shots else ', exact probabilities')

    def probabilities(self):
        return _QiskitProbabilities.apply(self.theta.reshape(-1), self.runner)

    def forward(self):
        easy_scale_coeff = 2 ** (self.n_wires - 1)
        gamma = 0.1
        beta = 0.60
        alpha = 0.15
        x = self.probabilities()
        x = x.reshape(2 ** (self.n_wires), 1)
        x = (beta * torch.tanh(gamma * easy_scale_coeff * x)) ** (alpha)
        x = x - torch.mean(x)
        return x
