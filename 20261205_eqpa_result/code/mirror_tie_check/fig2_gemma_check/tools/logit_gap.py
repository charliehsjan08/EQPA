#!/usr/bin/env python3
"""Diagnostic (a): does the base model make the |+>^n mirror tie harmful? gemma-2b vs gemma-2-2b.

    sbatch job_logit_gap.sbatch          (1 GPU, ~15 min; no training, no files written except the log)

Idea. With |+>^n input, the EQPA adapter gives token t and its tied partner t' the SAME LoRA row, so
every update adds the same delta-logit to both (delta_t(h) = delta_t'(h) for every hidden state h).
If at the positions where t is the target the partner's base logit is l_t' = l_t - g (gap g), then
no matter how large the shared boost becomes, p(t) can never exceed 1 / (1 + exp(-g)) relative to t'.
That gives a loss floor  floor = log(1 + exp(l_t' - l_t))  nats at that position (0 if t has no partner).
A large gap g makes the tie harmless; a small or negative gap makes it costly.

For each model and each n_mlp it prints, over the WikiText-2 test targets (same tokenisation as
src/train.py: rows padded to 512 with EOS, EOS padding counted):
  * share of non-EOS targets that are tied to another token,
  * median gap g over those positions, and the share with g < 5 nats,
  * the mean floor over ALL targets (nats/token) and the PPL penalty it implies at PPL ~1.43,
  * the same for EOS targets (EOS is tied at n_mlp 32768 and 65536),
  * the most frequent tied targets with their partner and median gap.
Base-model test loss is printed as a sanity check.
"""
import math
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent.parent
R = 4
MODELS = [('gemma-2b', 2048), ('gemma-2-2b', 2304)]
CHUNKS = [8192, 16258, 32768, 65536]
OBSERVED = {'gemma-2b': {8192: -0.0030, 16258: -0.0007, 32768: +0.0189, 65536: +0.0353},
            'gemma-2-2b': {8192: -0.0005, 16258: -0.0009, 32768: +0.0005, 65536: +0.0004}}  # EQPA|+> - QPA
V = 256000
BATCH = 4


def partner_array(H, n_mlp):
    """partner[t] = t' if token t's A row is tied to token t''s A row by the mirror, else -1."""
    A, m = V * R, V * R + R * H
    c = math.ceil(m / n_mlp)
    N = 2 ** math.ceil(math.log2(c))
    g = np.arange(0, A, R)                      # first weight of each token row
    i, j = g // n_mlp, g % n_mlp
    ip = N - 1 - i
    gp = ip * n_mlp + j
    ok = (ip < c) & (gp < A) & (gp != g)
    part = np.full(V, -1, dtype=np.int64)
    part[ok] = gp[ok] // R
    return part


def main():
    test = load_from_disk(str(HERE / 'data' / 'wikitext-2-raw-v1'))['test']
    for name, H in MODELS:
        path = HERE / 'data' / name
        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        tok.pad_token = tok.eos_token
        eos = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True, torch_dtype=torch.bfloat16,
                                                     attn_implementation='eager').cuda().eval()
        assert model.lm_head.weight.shape == (V, H)
        parts = {c: torch.from_numpy(partner_array(H, c)).cuda() for c in CHUNKS}
        acc = {c: dict(floor_all=0.0, floor_eos=0.0, n_tied=0, gaps=[], per_tok={}) for c in CHUNKS}
        n_all = n_eos = 0
        nll = 0.0
        with torch.no_grad():
            for k in range(0, len(test), BATCH):
                enc = tok(test[k:k + BATCH]['text'], padding='max_length', truncation=True, max_length=512,
                          return_tensors='pt')
                ids, mask = enc['input_ids'].cuda(), enc['attention_mask'].cuda()
                logits = model(ids, attention_mask=mask).logits[:, :-1].float()
                y = ids[:, 1:]
                lse = torch.logsumexp(logits, -1)
                ly = logits.gather(-1, y[..., None])[..., 0]
                nll += float((lse - ly).sum())
                n_all += y.numel()
                is_eos = y == eos
                n_eos += int(is_eos.sum())
                for c in CHUNKS:
                    p = parts[c][y]
                    tied = p >= 0
                    if not tied.any():
                        continue
                    lp = logits.gather(-1, p.clamp(min=0)[..., None])[..., 0]
                    floor = torch.where(tied, torch.nn.functional.softplus(lp - ly), torch.zeros_like(ly))
                    a = acc[c]
                    a['floor_all'] += float(floor.sum())
                    a['floor_eos'] += float(floor[is_eos].sum())
                    sel = tied & ~is_eos
                    a['n_tied'] += int(sel.sum())
                    gap = (ly - lp)[sel]
                    a['gaps'].append(gap.half().cpu())
                    for t, gv in zip(y[sel].tolist(), gap.tolist()):
                        a['per_tok'].setdefault(t, []).append(gv)
        base_loss = nll / n_all
        n_non = n_all - n_eos
        print('\n=== {} (H={}) base model, no adapter: test loss {:.4f}, PPL {:.4f}; targets {:,}, EOS {:.1f}% ==='.format(
            name, H, base_loss, math.exp(base_loss), n_all, 100 * n_eos / n_all))
        print('{:>6s} {:>10s} {:>10s} {:>10s} {:>12s} {:>12s} {:>13s} {:>10s}'.format(
            'n_mlp', 'tied nonEOS', 'median g', 'g<5 nats', 'floor all', 'of which EOS', 'PPL penalty', 'observed'))
        for c in CHUNKS:
            a = acc[c]
            gaps = torch.cat(a['gaps']).float() if a['gaps'] else torch.zeros(1)
            floor = a['floor_all'] / n_all
            print('{:6d} {:9.1f}% {:10.2f} {:9.1f}% {:12.5f} {:12.5f} {:+13.4f} {:+10.4f}'.format(
                c, 100 * a['n_tied'] / n_non, float(gaps.median()), 100 * float((gaps < 5).float().mean()),
                floor, a['floor_eos'] / n_all, 1.43 * (math.exp(floor) - 1), OBSERVED[name][c]))
        for c in (32768, 65536):
            pt = acc[c]['per_tok']
            top = sorted(pt, key=lambda t: len(pt[t]), reverse=True)[:8]
            part = parts[c].cpu().numpy()
            print('  n_mlp {}: frequent tied targets -> partner, median gap g (nats), count'.format(c))
            for t in top:
                print('    {:>8} {!r:14} -> {:>7} {!r:14} g = {:6.2f}  ({:,})'.format(
                    t, tok.convert_ids_to_tokens(t), int(part[t]), tok.convert_ids_to_tokens(int(part[t])),
                    float(np.median(pt[t])), len(pt[t])))
            e = int(part[eos])
            if e >= 0:
                print('    EOS -> {} {!r}'.format(e, tok.convert_ids_to_tokens(e)))
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
