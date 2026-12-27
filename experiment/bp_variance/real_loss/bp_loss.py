#!/usr/bin/env python3
"""Barren-plateau test on the REAL training loss (GPT-2, LoRA r=4 on lm_head, QPA vs EQPA v2).

For each n_mlp (5..14 qubits) and each random draw k = 1..S:
  * build a fresh hypernetwork with seed k (circuit angles theta AND the classical mapper/fc1 are
    redrawn with their default init, exactly as at the start of training),
  * one forward + backward of the GPT-2 cross-entropy on ONE fixed batch of WikiText-2 train rows,
  * store dL/dtheta (all circuit angles), d_i = dL/dp_i (p = |psi|^2 before the QPA readout),
    e_i = dL/dx_i (x = readout feature f(p_i) - mean, what the mapper sees),
    the loss and the classical-gradient norm.  No optimizer step, no training.
Var over k of dL/dtheta_j, averaged over j, is the barren-plateau quantity.

    python bp_loss.py --method eqpa --redraw all          # main run (theta + MLP redrawn)
    python bp_loss.py --method qpa  --redraw theta        # extra: MLP fixed (seed 0), only theta redrawn
    python bp_loss.py --check                             # equality checks + timing, a few samples

Circuits and mapper are the training sources, unchanged: qpa_src/qpa_lora.py (authors' QPA,
RY+CNOT, |0>^n, dense mapper) and qpa_src/eqpa_v2_lora.py (E1 RZZ+RX, |+>^n, sharing mapper,
s from EQPA_SHARING).  Differences from training, on purpose: fp32 (no fp16 autocast, so tiny
gradients do not underflow), dropout off (model.eval(), so the gradient is a function of the
draw only), and the frozen GPT-2 trunk is run once per batch (the adapter only sits on lm_head,
so the hidden states do not depend on theta; checked against the full model in --check).
"""
import argparse
import importlib.util
import inspect
import json
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = {'qpa': HERE / 'qpa_src' / 'qpa_lora.py', 'eqpa': HERE / 'qpa_src' / 'eqpa_v2_lora.py'}
# n_mlp -> qubits for GPT-2 lm_head, r = 4: 204,100 generated weights, n = ceil(log2(ceil(204100/n_mlp)))
CHUNKS = [8192, 4096, 2048, 1024, 512, 256, 128, 64, 32, 16]          # 5 .. 14 qubits


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--method', choices=['qpa', 'eqpa'], default='eqpa')
    p.add_argument('--redraw', choices=['all', 'theta'], default='all',
                   help='all: theta and MLP redrawn per sample; theta: MLP fixed (seed 0), theta redrawn')
    p.add_argument('--chunks', type=int, nargs='+', default=CHUNKS, help='n_mlp values')
    p.add_argument('--samples', type=int, default=500)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--rank', type=int, default=4)
    p.add_argument('--sharing', type=float, default=0.5)
    p.add_argument('--rows', type=int, default=8, help='fixed batch: number of WikiText-2 train rows')
    p.add_argument('--seq-length', type=int, default=512)
    p.add_argument('--data-seed', type=int, default=2025)
    p.add_argument('--model', default='data/gpt2')
    p.add_argument('--dataset', default='data/wikitext-2-raw-v1')
    p.add_argument('--out', type=Path, default=Path('outputs'))
    p.add_argument('--check', action='store_true', help='equality checks + timing on a few samples')
    p.add_argument('--tiny', action='store_true', help='CPU-only code test: tiny random GPT-2, fake tokens')
    return p.parse_args()


def load_source(method, sharing):
    os.environ['EQPA_SHARING'] = repr(float(sharing))
    spec = importlib.util.spec_from_file_location('bp_source_' + method, SOURCES[method])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if 'use_reentrant' in inspect.signature(module.checkpoint).parameters:   # same as src/train.py
        module.checkpoint = partial(module.checkpoint, use_reentrant=True)
    return module


def capture_forward(self):
    """Same computation as QLayer.forward in both sources, but keeps p = |psi|^2 (with .grad)."""
    import torch
    import torchquantum as tq
    import torchquantum.functional as tqf
    qdev = tq.QuantumDevice(n_wires=self.n_wires, bsz=1, device=next(self.parameters()).device)
    if hasattr(self, 'rzz_layers'):                      # EQPA E1
        if self.init_state == 'plus':
            for w in range(self.n_wires):
                tqf.hadamard(qdev, wires=w)
        for k in range(self.n_blocks):
            self.rzz_layers[k](qdev)
            self.rx_layers[k](qdev)
    else:                                                # authors' QPA
        for k in range(self.n_blocks):
            self.ry_layers[k](qdev)
            self.cnot_layers[k](qdev)
    p = torch.abs(qdev.get_states_1d().abs()[0]) ** 2
    p.retain_grad()
    self._p = p
    x = p.reshape(2 ** self.n_wires, 1)
    x = (0.60 * torch.tanh(0.1 * 2 ** (self.n_wires - 1) * x)) ** 0.15
    x = x - torch.mean(x)
    x.retain_grad()
    self._x = x                 # readout feature that enters the mapper; its grad is e_i = dL/dx_i
    return x


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fixed_batch(args, tokenizer, torch):
    from datasets import load_from_disk
    train = load_from_disk(args.dataset)['train']
    rows = [i for i, text in enumerate(train['text']) if len(tokenizer(text)['input_ids']) >= 64]
    rows = sorted(random.Random(args.data_seed).sample(rows, args.rows))
    enc = tokenizer([train[i]['text'] for i in rows], padding='max_length', truncation=True,
                    max_length=args.seq_length, return_tensors='pt')
    return rows, enc['input_ids'], enc['attention_mask']   # labels = inputs, padding kept (as train.py)


def main():
    args = parse_args()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    if args.tiny:            # CPU code test only: make the sources' .cuda() calls no-ops
        torch.nn.Module.cuda = lambda self, *a, **k: self
        torch.Tensor.cuda = lambda self, *a, **k: self
        torch.cuda.empty_cache = lambda: None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    qpa = load_source(args.method, args.sharing)
    qpa.QLayer.forward = capture_forward
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

    if args.tiny:
        base = GPT2LMHeadModel(GPT2Config(vocab_size=50257, n_embd=768, n_layer=1, n_head=2, n_positions=128))
        rows = [0]
        ids = torch.randint(0, 50257, (args.rows, args.seq_length))
        mask = torch.ones_like(ids)
    else:
        tokenizer = GPT2Tokenizer.from_pretrained(args.model, local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        base = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=True)
        rows, ids, mask = fixed_batch(args, tokenizer, torch)
    base.to(device).eval()
    ids, mask = ids.to(device), mask.to(device)
    with torch.no_grad():
        hidden = base.transformer(ids, attention_mask=mask)[0]          # frozen trunk, run once
    labels = ids[:, 1:].reshape(-1)
    original_head = base.lm_head
    n_out, n_in = original_head.weight.shape
    tag = '{}_{}'.format(args.method, args.redraw)
    out_dir = args.out / ('check' if args.check else tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    print('method', args.method, 'redraw', args.redraw, 'rows', rows, 'device', device, flush=True)

    summary = []
    for chunk in args.chunks:
        samples = 3 if args.check else args.samples
        # one adapter (QPA_LoRALayer) on lm_head, as QPA_LoRAGPT2 builds it
        seed_all(0)
        layer = qpa.QPA_LoRALayer(original_head, r=args.rank, alpha=2 * args.rank, n_sub_hypernetwork=1,
                                  chunk_size=chunk, qnn_depth=args.depth).to(device)
        layer.eval()                                                     # LoRA dropout 0.05 off
        hn_args = (n_out * args.rank + args.rank * n_in, 1, 1, chunk, args.depth)
        n_qubit = layer.grand_hypernetwork[0].n_qubit
        if args.check:
            base.lm_head = layer        # what QPA_LoRAGPT2 does (setattr on lm_head)
            model = base
        grads, losses, dsq, dmax, dsum, esq, gmlp, plist = [], [], [], [], [], [], [], []
        t0 = time.time()
        for k in range(samples):
            seed = 1 + k + 100000 * chunk.bit_length()
            if args.redraw == 'all':
                seed_all(seed)
                hn = qpa.QT_HyperNet(*hn_args).to(device)
            else:
                seed_all(0)
                hn = qpa.QT_HyperNet(*hn_args).to(device)
                seed_all(seed)
                fresh = qpa.QLayer(args.depth, n_qubit).to(device)
                hn.QuantumNN.load_state_dict(fresh.state_dict())
            layer.grand_hypernetwork = nn.ModuleList([hn])
            layer.eval()
            seed_all(seed + 7)                       # QPA's random mapper bits: fixed per draw
            logits = layer(hidden)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels)
            loss.backward()
            qnn = hn.QuantumNN
            g = torch.cat([prm.grad.reshape(-1) for prm in qnn.parameters()]).double()
            d = qnn._p.grad.double()
            e = qnn._x.grad.double().reshape(-1)
            classical = [prm.grad.reshape(-1) for name, prm in hn.named_parameters()
                         if not name.startswith('QuantumNN') and prm.grad is not None]
            grads.append(g.cpu().numpy())
            losses.append(loss.item())
            dsq.append(float((d ** 2).sum()))
            dmax.append(float(d.abs().max()))
            dsum.append(float(d.sum()))
            esq.append(float((e ** 2).sum()))
            gmlp.append(float(torch.cat(classical).double().pow(2).sum()))
            if k == 0:
                plist = qnn._p.detach().double().cpu().numpy()
            if args.check:
                # (a) capture_forward == source QLayer.forward; (b) cached trunk == full GPT-2 loss;
                # (c) chain rule: dL/dtheta == sum_i d_i dp_i/dtheta (via a second backward of p.d)
                ref = load_source(args.method, args.sharing).QLayer.forward(qnn)
                assert torch.allclose(ref, capture_forward(qnn), atol=0, rtol=0), 'capture_forward differs'
                seed_all(seed + 7)
                full = model(ids, attention_mask=mask, labels=ids).loss
                print('  check n_mlp {} draw {}: loss cached {:.8f} full {:.8f} diff {:.2e}'.format(
                    chunk, k, loss.item(), full.item(), abs(loss.item() - full.item())), flush=True)
                assert abs(loss.item() - full.item()) < 1e-4
                d_saved = d.to(qnn._p.dtype)   # qnn._p was overwritten by the full-model forward
                capture_forward(qnn)
                chain = torch.autograd.grad((qnn._p * d_saved).sum(), list(qnn.parameters()))
                chain = torch.cat([c.reshape(-1) for c in chain]).double()
                rel = (chain - g).norm() / g.norm().clamp_min(1e-300)
                print('  chain rule dL/dtheta vs sum_i d_i dp_i/dtheta: rel diff {:.2e}'.format(rel), flush=True)
                assert rel < 1e-4
            del logits, loss
            if device.type == 'cuda' and k % 50 == 0:
                torch.cuda.empty_cache()
        dt = time.time() - t0
        G = np.stack(grads)
        var_k = G.var(axis=0, ddof=1)
        row = dict(method=args.method, redraw=args.redraw, n_mlp=chunk, n_qubit=n_qubit, depth=args.depth,
                   samples=samples, n_theta=G.shape[1], var_mean=float(var_k.mean()),
                   var_median_over_theta=float(np.median(var_k)), var_theta0=float(var_k[0]),
                   mean_grad=float(G.mean()), median_abs_grad=float(np.median(np.abs(G))),
                   mean_sq=float((G ** 2).mean()), kurtosis_ratio=float((G ** 4).mean() / (G ** 2).mean() ** 2),
                   mean_d_sq=float(np.mean(dsq)), median_d_sq=float(np.median(dsq)), mean_d_max=float(np.mean(dmax)),
                   mean_abs_d_sum=float(np.mean(np.abs(dsum))),
                   var_over_mean_d_sq=float(var_k.mean() / np.mean(dsq)),
                   mean_e_sq=float(np.mean(esq)), median_e_sq=float(np.median(esq)),
                   var_over_mean_e_sq=float(var_k.mean() / np.mean(esq)),
                   mean_classical_grad_sq=float(np.mean(gmlp)),
                   loss_mean=float(np.mean(losses)), loss_std=float(np.std(losses)),
                   seconds=dt, seconds_per_draw=dt / samples)
        # bootstrap 68% interval of var_mean over draws
        rng = np.random.default_rng(0)
        boots = [G[rng.integers(0, samples, samples)].var(axis=0, ddof=1).mean() for _ in range(200)]
        row['var_mean_lo'], row['var_mean_hi'] = [float(x) for x in np.percentile(boots, [16, 84])]
        summary.append(row)
        np.savez_compressed(out_dir / 'draws_n{:02d}_nmlp{}.npz'.format(n_qubit, chunk), grads=G,
                            loss=np.array(losses), d_sq=np.array(dsq), d_max=np.array(dmax),
                            d_sum=np.array(dsum), e_sq=np.array(esq), classical_grad_sq=np.array(gmlp), p_first=plist)
        print('n_mlp {:5d} n={:2d} P={:3d} | Var={:.3e} [{:.3e},{:.3e}] med|g|={:.2e} E|d|^2={:.3e} '
              'E|e|^2={:.3e} loss={:.3f}+-{:.3f} | {:.3f} s/draw'.format(
                  chunk, n_qubit, G.shape[1], row['var_mean'], row['var_mean_lo'], row['var_mean_hi'],
                  row['median_abs_grad'], row['mean_d_sq'], row['mean_e_sq'], row['loss_mean'],
                  row['loss_std'], row['seconds_per_draw']), flush=True)
        (out_dir / 'summary.json').write_text(json.dumps(dict(args={k: str(v) for k, v in vars(args).items()},
                                                              rows=rows, results=summary), indent=1))
    if args.check:
        total = sum(r['seconds_per_draw'] for r in summary) * 500
        print('CHECK OK. Projected time for 500 draws x {} n_mlp: {:.1f} min per (method, redraw)'.format(
            len(summary), total / 60), flush=True)


if __name__ == '__main__':
    main()
