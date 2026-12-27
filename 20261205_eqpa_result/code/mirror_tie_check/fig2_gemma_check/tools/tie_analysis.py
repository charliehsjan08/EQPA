#!/usr/bin/env python3
"""Which LoRA A rows does the |+>^n mirror tie copy onto each other, and how much of the loss do they carry?

CPU only, about a minute on the login node; writes no files.

    source .venv/bin/activate; python tools/tie_analysis.py

QPA/EQPA layout (authors' qpa_lora.py): the hypernetwork emits c = ceil(m / n_mlp) chunks of n_mlp
weights, m = r(V + H); flat weight g = i*n_mlp + j is A (V x r, row-major, token t = weights 4t..4t+3)
for g < V*r, then B (r x H). With |+>^n input, p_i = p_{2^n-1-i}, so chunk i and chunk i' = 2^n-1-i
get the same scalar x and (the MLP being affine) the same weights at each position j, up to the
random bit-label noise. So weight g is tied to g' = i'*n_mlp + j whenever i' < c and g' < m.

For every Fig. 2 setting this prints:
  * how many tokens have an A row tied to ANOTHER TOKEN's A row, and the first such token id,
  * what EOS (the padding token, which our loss counts) is tied to,
  * the share of WikiText-2 test targets (same tokenisation as src/train.py: rows padded to 512 with EOS,
    labels = inputs, so EOS padding is included) whose token row is tied to another token row,
  * the same share with EOS targets left out.
"""
import collections
import math
from pathlib import Path
import sys

from datasets import load_from_disk
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent.parent
R = 4
SETS = [('gemma-2b', HERE / 'data' / 'gemma-2b', 2048, [1024, 4096, 8192, 16258, 32768, 65536],
         {1024: 1.4555, 4096: 1.4394, 8192: 1.4302, 16258: 1.4285, 32768: 1.4475, 65536: 1.4640})]
GPT2 = Path.home() / 'work' / 'eqpa_fig2' / 'gpt2' / 'data' / 'gpt2'
if (GPT2 / 'tokenizer.json').exists() or (GPT2 / 'vocab.json').exists():
    SETS.append(('gpt2', GPT2, 768, [256, 512, 1024, 2048, 4096, 8192],
                 {256: 1.6126, 512: 1.6070, 1024: 1.5922, 2048: 1.5846, 4096: 1.5714, 8192: 1.5664}))
DATASET = HERE / 'data' / 'wikitext-2-raw-v1'


def tie_map(V, H, n_mlp):
    """token id -> partner token id, for tokens whose A row is tied to another token's A row."""
    A, m = V * R, V * R + R * H
    c = math.ceil(m / n_mlp)
    N = 2 ** math.ceil(math.log2(c))
    partner, to_b = {}, set()
    for g in range(A):
        i, j = divmod(g, n_mlp)
        ip = N - 1 - i
        if ip >= c:
            continue
        gp = ip * n_mlp + j
        if gp >= m or gp == g:
            continue
        if gp < A:
            partner.setdefault(g // R, gp // R)
        else:
            to_b.add(g // R)
    return partner, to_b, c, int(math.log2(N))


def targets(tokenizer):
    tokenizer.pad_token = tokenizer.eos_token
    test = load_from_disk(str(DATASET))['test']
    counts = collections.Counter()
    for k in range(0, len(test), 256):
        enc = tokenizer(test[k:k + 256]['text'], padding='max_length', truncation=True, max_length=512)
        for ids in enc['input_ids']:
            counts.update(ids[1:])           # causal LM: positions 1..511 are predicted
    return counts


def show(tok, i):
    return '{}:{!r}'.format(i, tok.convert_ids_to_tokens(int(i)))


for name, path, H, chunks, ppl in SETS:
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    V = 256000 if name.startswith('gemma') else 50257
    eos = tok.eos_token_id
    counts = targets(tok)
    total = sum(counts.values())
    non_eos = total - counts[eos]
    print('\n=== {} (V={}, H={}, padding side {}) ==='.format(name, V, H, tok.padding_side))
    print('test targets: {:,}, of which EOS padding {:,} ({:.1f}%)'.format(total, counts[eos], 100 * counts[eos] / total))
    ranked = sorted(counts, key=counts.get, reverse=True)
    print('lowest ids:', ' '.join(show(tok, i) for i in range(12)))
    print('most frequent targets:', ' '.join('{} ({:.1f}%)'.format(show(tok, i), 100 * counts[i] / total) for i in ranked[:10]))
    print('{:>6s} {:>3s} {:>9s} {:>9s} {:>22s} {:>11s} {:>13s} {:>7s}'.format(
        'n_mlp', 'n', 'tied tok', 'first id', 'EOS tied to', 'targets %', 'non-EOS %', 'EQPA'))
    for n_mlp in chunks:
        partner, to_b, c, n = tie_map(V, H, n_mlp)
        first = min(partner) if partner else None
        eos_to = show(tok, partner[eos]) if eos in partner else ('B' if eos in to_b else 'nothing')
        hit = sum(counts[t] for t in partner)
        hit_non = hit - (counts[eos] if eos in partner else 0)
        print('{:6d} {:3d} {:9,d} {:>9} {:>22s} {:10.1f}% {:12.1f}% {:7.4f}'.format(
            n_mlp, n, len(partner), first, eos_to, 100 * hit / total, 100 * hit_non / max(non_eos, 1), ppl[n_mlp]))
    worst = chunks[-1]
    partner, _, _, _ = tie_map(V, H, worst)
    tied_top = [i for i in ranked[:30] if i in partner][:8]
    if tied_top:
        print('n_mlp {}: frequent targets and the token their A row is copied onto:'.format(worst))
        print('   ' + '\n   '.join('{} -> {}'.format(show(tok, i), show(tok, partner[i])) for i in tied_top))
sys.exit(0)
