#!/usr/bin/env python3
"""Self-test of qpa_src/eqpa_v2_qiskit_lora.py (Qiskit port; same checks as for the TorchQuantum version)
of (E1 circuit + MLP sharing). Run by `python run.py --quick`.

Checks, for every n_mlp of this panel and s in {0, 0.5, 1}:
  1. trainable parameter count = the value precomputed on CPU (identical to the classmate's
     lora_models.py with --sharing s, checked to 0.0 difference in the generated weights);
  2. circuit symmetry p_i = p_ibar (|+>^n input);
  3. chunk relations: s = 1 -> z_i = z_ibar; s = 0 -> z_i = -z_ibar (before cropping); 0 < s < 1 -> z_i != z_ibar;
  4. the generator is deterministic (no random bits) and every trainable tensor gets a gradient.
"""
import importlib.util
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent.parent
FAMILY = 'gpt2'
SHAPE = (50257, 768)                       # (vocab, hidden) of lm_head
EXPECTED = {
    (0.0, 256): 46552,
    (0.0, 512): 54696,
    (0.0, 1024): 71032,
    (0.0, 2048): 103752,
    (0.0, 4096): 169240,
    (0.0, 8192): 300264,
    (0.5, 256): 28104,
    (0.5, 512): 36504,
    (0.5, 1024): 53352,
    (0.5, 2048): 87096,
    (0.5, 4096): 154632,
    (0.5, 8192): 289752,
    (1.0, 256): 47288,
    (1.0, 512): 55688,
    (1.0, 1024): 72536,
    (1.0, 2048): 106280,
    (1.0, 4096): 173816,
    (1.0, 8192): 308936,
}                 # {(s, n_mlp): trainable parameters}


def load(sharing):
    os.environ['EQPA_SHARING'] = repr(float(sharing))
    spec = importlib.util.spec_from_file_location('eqpa_v2_{}'.format(sharing), HERE / 'qpa_src' / 'eqpa_v2_qiskit_lora.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.manual_seed(0)
    vocab, hidden = SHAPE
    failures = []
    for (sharing, chunk), expected in sorted(EXPECTED.items()):
        module = load(sharing)
        net = module.QT_HyperNet(vocab * 4 + 4 * hidden, 1, 1, chunk, 8)
        net = net.to('cuda' if torch.cuda.is_available() else 'cpu')
        n = sum(p.numel() for p in net.parameters() if p.requires_grad)
        K, c = 2 ** net.n_qubit, net.batch_size
        with torch.no_grad():
            p = net.QuantumNN().flatten()
            sym = (p[:K] - p[:K].flip(0)).abs().max().item()
            z1 = net().reshape(-1)
            z2 = net().reshape(-1)
        # chunk relation on raw chunks (recompute without centering via the module internals)
        with torch.no_grad():
            values = net().detach()
        pad = c * chunk - values.numel()
        chunks = torch.cat((values, values.new_zeros(max(pad, 0))))[:c * chunk].reshape(c, chunk)
        pairs = [(i, K - 1 - i) for i in range(K // 2) if K - 1 - i < c - 1]   # skip the cropped last chunk
        if sharing == 1.0:
            rel = max((chunks[i] - chunks[j]).abs().max().item() for i, j in pairs)
            rel_ok = rel < 1e-6
        elif sharing == 0.0:
            rel = max((chunks[i] + chunks[j]).abs().max().item() for i, j in pairs)
            rel_ok = rel < 1e-6
        else:
            rel = min((chunks[i] - chunks[j]).abs().max().item() for i, j in pairs)
            rel_ok = rel > 0
        net.zero_grad()
        (net() ** 2).sum().backward()
        no_grad = [name for name, q in net.named_parameters() if q.requires_grad and
                   (q.grad is None or q.grad.abs().sum().item() == 0)]
        ok = n == expected and sym < 1e-5 and torch.equal(z1, z2) and rel_ok and not no_grad
        print('{} s={:<3g} n_mlp={:>6} qubits={:>2}: params {:>9,} (expected {:>9,}) | max|p_i-p_ibar| {:.1e} | '
              'pair relation {:.2e} | deterministic {} | no-grad {} -> {}'.format(
                  FAMILY, sharing, chunk, net.n_qubit, n, expected, sym, rel, torch.equal(z1, z2), no_grad,
                  'OK' if ok else 'FAIL'), flush=True)
        if not ok:
            failures.append((sharing, chunk))
    if failures:
        sys.exit('check_v2 FAILED for {}'.format(failures))
    print('check_v2: all OK')


if __name__ == '__main__':
    main()
