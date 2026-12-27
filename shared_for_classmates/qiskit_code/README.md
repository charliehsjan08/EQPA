# Qiskit implementation of QPA / EQPA (for teammates writing the report)

The course requires the quantum circuits to be implemented in **Qiskit** and run on a simulator or a QPU.
This folder holds the code in which we moved the parameter-generating circuits of QPA / EQPA from TorchQuantum to Qiskit,
together with documentation, verification results, and a demo that runs in a few seconds on a laptop.

> Only the **circuit part** is replaced by Qiskit. GPT-2, LoRA, the mapping MLP, MLP sharing, learning rate, seed and other classical parts are exactly the same as before.

---

## 1. Files

| File | Contents |
|---|---|
| `src/qiskit_circuits.py` | **Core.** Builds the circuits (`QuantumCircuit` + `ParameterVector`), runs them on Qiskit Aer, computes gradients with the parameter-shift rule, and connects to PyTorch. |
| `src/eqpa_v2_qiskit_lora.py` | Model file for training EQPA v2 (E1 circuit + MLP sharing). Differs from the original `eqpa_v2_lora.py` only in the `QLayer` class. |
| `src/qpa_qiskit_lora.py` | Model file for training QPA (the authors' RY + CNOT circuit). Differs from the authors' `qpa_lora.py` only in `QLayer`. |
| `demo.py` | Small demo: draws the circuits, computes probabilities, checks the Z2 symmetry, compares parameter-shift with finite differences, and samples with shots. |
| `tools/check_qiskit.py` | Item-by-item comparison with the original TorchQuantum version (needs TorchQuantum 0.1.7, in `reference_tq/`). |
| `tools/draw_qiskit_circuits.py` | Draws the circuit figures for the report with Qiskit's drawer. |
| `figures/` | `qiskit_qpa_circuit.*`, `qiskit_eqpa_circuit.*` (png / pdf / txt), n = 4, one block. |
| `results/` | `check_qiskit_log.txt` / `.json` (comparison results), `demo_output.txt` (demo output). |
| `reference_tq/` | The original TorchQuantum version, for comparison only. |

## 2. The two circuits

n qubits, with the same block repeated L times (L = 8 in training).

**QPA (Liu et al., ICLR 2025)**: starts from |0⟩ⁿ; each block = one RY(θ) per qubit, followed by a CNOT ladder (0,1), (1,2), …, (n−2,n−1).
Each block has n angles, K = nL in total.

**EQPA (our E1 ansatz)**: first H turns every qubit into |+⟩; each block = RZZ(θ) on an open chain (n−1 bonds, each with its own angle), followed by one RX(θ) per qubit.
Each block has 2n−1 angles, K = (2n−1)L in total.
Every gate commutes with P = X^{⊗n}, and |+⟩ⁿ is an eigenstate of P, so the output has a Z2 symmetry: **p_i = p_{2ⁿ−1−i}** (the two states of a mirror pair have equal probability). This is the origin of the mirror tie in the report.

![EQPA circuit](figures/qiskit_eqpa_circuit.png)

Both circuits output the 2ⁿ computational-basis probabilities p_i, followed by the same post-processing as the authors:
x_i = (0.6·tanh(0.1·2^{n−1}·p_i))^{0.15}, mean-subtracted and fed into the mapping MLP, which produces the LoRA weights.

## 3. How it is implemented in Qiskit

### 3.1 Building the circuit

```python
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

def build_circuit(ansatz, n, L):
    per_block = n if ansatz == 'RY_CNOT' else 2 * n - 1
    theta = ParameterVector('theta', L * per_block)   # symbolic parameters, values bound later
    qc = QuantumCircuit(n)
    q = lambda w: n - 1 - w                           # see the index convention in 3.4
    k = 0
    if ansatz == 'E1':
        for w in range(n):
            qc.h(q(w))                                # |+>^n
    for _ in range(L):
        if ansatz == 'RY_CNOT':                       # QPA
            for w in range(n):
                qc.ry(theta[k], q(w)); k += 1
            for w in range(n - 1):
                qc.cx(q(w), q(w + 1))
        else:                                         # EQPA E1
            for w in range(n - 1):
                qc.rzz(theta[k], q(w), q(w + 1)); k += 1
            for w in range(n):
                qc.rx(theta[k], q(w)); k += 1
    qc.save_probabilities(label='probabilities')      # Aer stores the 2^n probabilities directly
    return qc, theta
```

### 3.2 Running on the Aer simulator

```python
from qiskit_aer import AerSimulator
backend = AerSimulator(method='statevector', precision='double')
binds = [{p: angles[:, k].tolist() for k, p in enumerate(theta)}]   # bind many angle sets at once
result = backend.run(qc, parameter_binds=binds).result()
probs = [result.data(j)['probabilities'] for j in range(len(angles))]
```

- The default is **exact probabilities** (statevector, no sampling). This is the setting we use for training.
- With the environment variable `QISKIT_SHOTS=N` (N > 0), it switches to `measure_all()` with N shots and estimates p_i as counts / N, just like measuring on a real QPU.

### 3.3 Gradients: the parameter-shift rule

Training needs ∂p_i/∂θ_k. RY, RX and RZZ all have the form exp(−iθG/2) where G is a Pauli string (eigenvalues ±1), so the parameter-shift rule is **exact**:

  ∂p_i/∂θ_k = [ p_i(θ + π/2·e_k) − p_i(θ − π/2·e_k) ] / 2

Each training step runs 2K extra shifted circuits (e.g. K = 104 for a 7-qubit EQPA, i.e. 208 circuits), all in **one Aer job**.
We wrap this in a `torch.autograd.Function`, so PyTorch's `loss.backward()` calls it automatically:

```python
class _QiskitProbabilities(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, runner):
        probs = runner.probabilities(theta.detach().double().cpu().numpy()[None])[0]
        ctx.runner = runner; ctx.save_for_backward(theta)
        return torch.as_tensor(probs, dtype=torch.float32, device=theta.device)

    @staticmethod
    def backward(ctx, grad_probs):
        (theta,) = ctx.saved_tensors
        base = theta.detach().double().cpu().numpy().ravel(); K = base.size
        shifts = np.tile(base, (2 * K, 1))
        shifts[np.arange(K), np.arange(K)] += np.pi / 2          # theta + pi/2 e_k
        shifts[K + np.arange(K), np.arange(K)] -= np.pi / 2      # theta - pi/2 e_k
        P = ctx.runner.probabilities(shifts)                     # 2K circuits, one Aer job
        jacobian = 0.5 * (P[:K] - P[K:])                         # [K, 2^n]
        return torch.as_tensor(jacobian @ grad_probs.double().cpu().numpy(),
                               dtype=theta.dtype, device=theta.device), None
```

This differs from TorchQuantum, which backpropagates through the statevector (only possible on a simulator).
Parameter-shift only needs to "run the circuit and read the probabilities", so in principle the same code also works on a real QPU.

### 3.4 Index convention (an easy place to make mistakes)

TorchQuantum's wire 0 is the **most significant** bit of the basis index (big-endian); Qiskit's qubit 0 is the **least significant** bit (little-endian).
So we place TorchQuantum's wire w on Qiskit's qubit n−1−w. The p_i output by Qiskit then has the same index order as the original code, and the mapper needs no changes at all.
(The drawings use `reverse_bits=True`, so the top line in the figure is wire 0.)

### 3.5 Initialization

In TorchQuantum each gate has its own [1,1] parameter, initialized with `uniform_(−π, π)`. We generate the angles in the same order with the same calls,
so **the same seed gives exactly the same initial angles**, and the random state of the later classical layers is also the same, which allows a direct comparison with the old results.

## 4. Verification results

With the same versions as on NCHC Nano4 (qiskit 0.45.0, qiskit-aer 0.13.0, torch 2.5.1, torchquantum 0.1.7), Qiskit was compared with TorchQuantum on CPU (`results/check_qiskit_log.txt`):

| Comparison | QPA (n = 5–10) | EQPA E1 (n = 5–10) |
|---|---|---|
| Initial angles with the same seed | identical | identical |
| max abs p_i difference | ≤ 7.5e-8 | ≤ 8.2e-8 |
| Relative difference of angle gradients | ≤ 1.6e-6 | ≤ 1.7e-6 |
| Z2 symmetry max abs(p_i − p_{2ⁿ−1−i}) | (not symmetric, as expected) | 0 (exact) |

The full EQPA v2 weight generator (circuit + sharing mapper, s = 0.5): the relative difference of the generated LoRA weights is 2e-7, and the relative difference of the gradients of all trainable tensors is ≤ 2e-6 (n_mlp 256 and 2048).
All of these differences are within float32 precision (TorchQuantum uses complex64, Aer uses double).

`demo.py` (4 qubits, L = 2): the relative difference between parameter-shift and finite differences is about 3e-8; with 20000 shots, max abs(p_shots − p_exact) is about 4.5e-3, the same order as 1/√shots ≈ 7e-3.
The demo was tested with qiskit 0.45 / aer 0.13 and with qiskit 2.6 / aer 0.18.

**Speed** (4 CPU threads, one forward + backward): about 0.06 s for 7 qubits (similar to TorchQuantum), about 0.17 s for 10 qubits (TorchQuantum: 0.07 s).

**Full training (NCHC Nano4, H200, 2026-12-26/27)**: GPT-2 + WikiText-2, LoRA rank 4, L = 8, 3 epochs, seed 2025, with exactly the original settings and only the circuit replaced by Qiskit Aer.

| run | qubits | Qiskit test PPL | TorchQuantum test PPL | difference |
|---|---|---|---|---|
| EQPA v2 (s = 0.5), n_mlp 2048 | 7 | 1.57876 | 1.57874 | +0.00002 |
| QPA, n_mlp 2048 | 7 | 1.58467 | 1.58506 | −0.00039 |
| EQPA v2 (s = 0.5), n_mlp 256 | 10 | 1.59452 | 1.59452 | 0.00000 |
| QPA, n_mlp 256 | 10 | 1.62399 | 1.62393 | +0.00006 |

All four differences are ≤ 4e-4, more than an order of magnitude smaller than the gap between EQPA and QPA (about 0.006 at n_mlp 2048, about 0.029 at n_mlp 256). So running with Qiskit leaves the main result (EQPA beats QPA) completely unchanged.
The differences come from floating-point error (complex64 vs double; different rounding in parameter-shift and backprop), accumulated over 110,000 training steps.

## 5. How to run

```
pip install qiskit qiskit-aer numpy torch
python demo.py                          # 4 qubits, L = 2, a few seconds
python demo.py --qubits 7 --blocks 8    # the training size for GPT-2 with n_mlp = 2048
python tools/draw_qiskit_circuits.py --qubits 4 --blocks 1 --out figures
```

To use it in your own code:

```python
import sys; sys.path.insert(0, 'src')
from qiskit_circuits import QiskitQLayer
layer = QiskitQLayer(n_blocks=8, n_qubits_=7, ansatz='E1')   # or ansatz='RY_CNOT'
p = layer.probabilities()          # torch tensor [2^n], supports backward
x = layer()                        # [2^n, 1] after the authors' post-processing
```

`tools/check_qiskit.py` needs TorchQuantum 0.1.7 and the old qiskit 0.45 (TorchQuantum 0.1.7 does not support qiskit 1.x or later); it is only needed if you want to redo the comparison yourself.

## 6. Suggested wording for the report (for reference; please rewrite in your own words)

> All quantum circuits are implemented in Qiskit. Each QPA and EQPA circuit is built as a parametrized `QuantumCircuit` (`ParameterVector` angles) and executed on the Qiskit Aer statevector simulator, which returns the 2ⁿ computational-basis probabilities p_i. Gradients with respect to the circuit angles are computed with the parameter-shift rule on the same simulator (2K shifted circuits per step for K angles). Against the TorchQuantum implementation used during development, with identical seeds, the initial angles are identical, the probabilities agree to below 1e-7, and the gradients to a relative error below 2e-6. Retraining QPA and EQPA on GPT-2 entirely with the Qiskit circuits (n_mlp = 2048 and 256) reproduces the TorchQuantum test perplexities to within 4e-4, an order of magnitude below the EQPA–QPA gap.

References: Qiskit (https://github.com/Qiskit/qiskit), Qiskit Aer (https://github.com/Qiskit/qiskit-aer); parameter-shift rule: Mitarai et al., PRA 98, 032309 (2018); Schuld et al., PRA 99, 032331 (2019).
