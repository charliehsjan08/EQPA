#!/usr/bin/env python3
"""Check that the Qiskit circuits (qpa_src/qiskit_circuits.py) reproduce the TorchQuantum ones.

For the authors' QPA circuit (RY + CNOT, |0>^n) and our EQPA E1 circuit (RZZ + RX, |+>^n), with
L = 8 and every qubit count used in the GPT-2 panel (n = 5..10), using the same seed for both:
  1. initial angles are identical (and so is the random-number state afterwards);
  2. probabilities p_i and the post-processed QLayer output agree;
  3. gradients agree: TorchQuantum autograd vs Qiskit parameter-shift on Aer;
  4. EQPA only: p_i = p_{2^n-1-i} in Qiskit (Z2 symmetry).
Then, for the whole EQPA v2 generator (QT_HyperNet, s = 0.5) at n_mlp 256 and 2048:
  5. generated LoRA weights and the gradients of every trainable tensor agree;
  6. time per forward + backward of each generator (TorchQuantum vs Qiskit).
Needs TorchQuantum only for the reference copies in reference_tq/.

    python tools/check_qiskit.py            # exits non-zero on any failure
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
TOL_P = 1e-6        # TorchQuantum runs in complex64, Aer in double
TOL_REL = 1e-4      # relative tolerance for outputs and gradients
VOCAB, HIDDEN, RANK = 50257, 768, 4


def load(path, name, sharing=0.5):
    os.environ['EQPA_SHARING'] = repr(float(sharing))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def tq_angles(layer, e1):
    """TorchQuantum angles in gate (creation) order = the Qiskit theta order."""
    out = []
    for k in range(layer.n_blocks):
        blocks = (layer.rzz_layers[k], layer.rx_layers[k]) if e1 else (layer.ry_layers[k],)
        for block in blocks:
            out += [op.params for op in block.ops_all]
    return out


def tq_probs(module, layer, e1):
    """Probabilities of the TorchQuantum circuit (the QLayer forward without its post-processing)."""
    tq = module.tq
    qdev = tq.QuantumDevice(n_wires=layer.n_wires, bsz=1)
    if e1:
        for w in range(layer.n_wires):
            module.tqf.hadamard(qdev, wires=w)
    for k in range(layer.n_blocks):
        if e1:
            layer.rzz_layers[k](qdev)
            layer.rx_layers[k](qdev)
        else:
            layer.ry_layers[k](qdev)
            layer.cnot_layers[k](qdev)
    return qdev.get_states_1d().abs()[0] ** 2


def main():
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    tq_qpa = load(HERE / 'reference_tq' / 'qpa_lora.py', 'tq_qpa')
    qk_qpa = load(HERE / 'qpa_src' / 'qpa_qiskit_lora.py', 'qk_qpa')
    tq_eq = load(HERE / 'reference_tq' / 'eqpa_v2_lora.py', 'tq_eq')
    qk_eq = load(HERE / 'qpa_src' / 'eqpa_v2_qiskit_lora.py', 'qk_eq')
    import qiskit, qiskit_aer
    print('qiskit', qiskit.__version__, '| qiskit-aer', qiskit_aer.__version__, '| torch', torch.__version__, flush=True)

    failures, rows = [], []
    for label, tq_mod, qk_mod in (('QPA  RY+CNOT |0>', tq_qpa, qk_qpa), ('EQPA E1     |+>', tq_eq, qk_eq)):
        e1 = 'E1' in label
        for n in range(5, 11):
            torch.manual_seed(1234 + n)
            ref = tq_mod.QLayer(8, n)
            rng_ref = torch.get_rng_state()
            torch.manual_seed(1234 + n)
            new = qk_mod.QLayer(8, n)
            rng_new = torch.get_rng_state()
            angles_ref = tq_angles(ref, e1)
            same_init = torch.equal(torch.cat([a.detach().reshape(-1) for a in angles_ref]),
                                    new.theta.detach().reshape(-1)) and torch.equal(rng_ref, rng_new)

            # raw probabilities and the gradient of a smooth function of them
            p_ref, p_new = tq_probs(tq_mod, ref, e1), new.probabilities()
            weights = torch.randn_like(p_ref)
            (weights * p_ref).sum().backward()
            (weights * p_new).sum().backward()
            g_ref = torch.cat([a.grad.reshape(-1) for a in angles_ref])
            g_new = new.theta.grad.reshape(-1)
            p_abs = (p_new - p_ref).abs().max().item()
            grad_rel = rel(g_new, g_ref)
            with torch.no_grad():         # the full QLayer output (post-processing included), for the record
                out_rel = rel(new(), ref())
            sym = (p_new - p_new.flip(0)).abs().max().item() if e1 else float('nan')
            ok = same_init and p_abs < TOL_P and grad_rel < TOL_REL and (sym < 1e-12 or not e1)
            print('{} n={:>2} angles={:>3}: same init {} | max|dp| {:.1e} | grad rel.diff {:.1e} | '
                  'QLayer output rel.diff {:.1e} | max|p_i-p_ibar| {:.1e} -> {}'.format(
                      label, n, g_new.numel(), same_init, p_abs, grad_rel, out_rel, sym,
                      'OK' if ok else 'FAIL'), flush=True)
            rows.append(dict(circuit=label.split()[0], n=n, angles=g_new.numel(), same_init=same_init,
                             max_abs_prob_diff=p_abs, grad_rel_diff=grad_rel, qlayer_output_rel_diff=out_rel,
                             symmetry=sym, ok=ok))
            if not ok:
                failures.append((label, n))

    # Whole EQPA v2 generator, s = 0.5, as used in training.
    timing = {}
    for chunk in (256, 2048):
        nets = []
        for mod in (tq_eq, qk_eq):
            torch.manual_seed(2025)
            nets.append(mod.QT_HyperNet(VOCAB * RANK + RANK * HIDDEN, 1, 1, chunk, 8))
        ref, new = nets
        w_ref, w_new = ref(), new()
        out_rel = rel(w_new, w_ref)
        probe = torch.randn_like(w_ref)
        (probe * w_ref).sum().backward()
        (probe * w_new).sum().backward()
        grads = {'QuantumNN.theta': rel(new.QuantumNN.theta.grad.reshape(-1),
                                        torch.cat([a.grad.reshape(-1) for a in tq_angles(ref.QuantumNN, True)]))}
        classical = dict(new.named_parameters())
        for name, a in ref.named_parameters():
            if a.requires_grad and not name.startswith('QuantumNN.'):
                grads[name] = rel(classical[name].grad, a.grad)
        worst = max(grads.values())
        ok = out_rel < TOL_REL and worst < TOL_REL
        for key, net in (('torchquantum', ref), ('qiskit', new)):
            start = time.perf_counter()
            for _ in range(5):
                net.zero_grad()
                (probe * net()).sum().backward()
            timing['{}_n{}'.format(key, chunk)] = (time.perf_counter() - start) / 5
        print('EQPA v2 generator s=0.5 n_mlp={} ({} qubits): weights rel.diff {:.1e} | worst grad rel.diff {:.1e} '
              '({}) | s per fwd+bwd: torchquantum {:.3f}, qiskit {:.3f} -> {}'.format(
                  chunk, new.n_qubit, out_rel, worst, max(grads, key=grads.get),
                  timing['torchquantum_n{}'.format(chunk)], timing['qiskit_n{}'.format(chunk)],
                  'OK' if ok else 'FAIL'), flush=True)
        rows.append(dict(circuit='EQPA_v2_generator', n_mlp=chunk, qubits=new.n_qubit, weights_rel_diff=out_rel,
                         worst_grad_rel_diff=worst, ok=ok))
        if not ok:
            failures.append(('generator', chunk))

    report = dict(status='PASS' if not failures else 'FAIL', rows=rows, seconds_per_fwd_bwd=timing)
    out = HERE / 'outputs' / 'check_qiskit.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if failures:
        sys.exit('check_qiskit FAILED for {}'.format(failures))
    print('check_qiskit: all OK ({})'.format(out))


if __name__ == '__main__':
    main()
