#!/usr/bin/env python3
"""Redraw every Fig. 2 panel (arXiv:2410.09846) from the saved run JSON files. No training.

    python make_fig2.py --out <folder> [--csv-out <folder>] [--gemma2b-label Gemma-2b]
    (2026-12-01 layout: --out ../../figures/fig2_main --csv-out ../../results/fig2_main)
        --gpt2-v1 <runs dir>  --gpt2-v2 <runs dir>
        --gemma22b-v1 <runs dir> --gemma22b-v2 <runs dir>  [--gemma2b-v1 <runs dir>]

Each runs dir holds <run>/summary.json and <run>/run_config.json (one folder per run).
v1 = EQPA without Sharing (dense mapping MLP); v2 = EQPA with Sharing (even/odd sharing mapper, s=0.5).
v2 figures reuse the LoRA/QPA runs of the v1 folder of the same model.
Writes <version>_fig2_<model>_eqpa.png/.pdf and <version>_fig2_<model>_results.csv.
Title format: "<Model>, Wikitext-2, with/without Sharing". Needs only matplotlib.
"""
import argparse, csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STYLE = {  # method -> (label, colour, marker)
    'lora': ('LoRA', '#d1495b', 'o'),
    'qpa': ('QPA (RY+CNOT)', '#7b8fc7', 's'),
    'eqpa': ('EQPA (RZZ+RX, ours)', '#2a9d8f', '^'),
    'eqpa0': ('EQPA (RZZ+RX, |0⟩ⁿ, ours)', '#9b5de5', 'D'),
}
FIELDS = ['run', 'method', 'sharing', 'rank', 'n_mlp', 'qubits', 'quantum_parameters',
          'trainable_parameters', 'test_loss', 'test_ppl', 'train_hours']


def load(runs_dir):
    rows = []
    for sp in sorted(Path(runs_dir).glob('*/summary.json')):
        run = sp.parent
        if run.name.startswith(('quick', 'smoke', 'tiny')):
            continue
        s = json.loads(sp.read_text(encoding='utf-8'))
        if s.get('status') != 'COMPLETE':
            continue
        c = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
        if c['adapter_method'] == 'lora':
            m = 'lora'
        elif c.get('ansatz') == 'E1':
            m = 'eqpa0' if c.get('init_state') == 'zero' else 'eqpa'
        else:
            m = 'qpa'
        rows.append(dict(run=run.name, method=m, sharing=c.get('sharing') if c.get('mapper') == 'sharing' else '',
                         rank=c['rank'], n_mlp=c.get('chunk_size', '') if m != 'lora' else '',
                         qubits=c.get('qubits', '') if m != 'lora' else '',
                         quantum_parameters=c.get('quantum_parameters', '') if m != 'lora' else '',
                         trainable_parameters=c['trainable_parameters'],
                         test_loss=s['final_test_loss'], test_ppl=s['final_test_perplexity'],
                         train_hours=round(s['total_training_seconds'] / 3600, 3)))
    if not rows:
        sys.exit('No completed runs under {}'.format(runs_dir))
    return rows


def draw(rows, model_label, version, stem, out, csv_out=None):
    rows = sorted(rows, key=lambda r: (list(STYLE).index(r['method']), r['trainable_parameters']))
    with open((csv_out or out) / '{}_fig2_{}_results.csv'.format(version, stem), 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    has_zero = any(r['method'] == 'eqpa0' for r in rows)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for key, (label, colour, marker) in STYLE.items():
        pts = sorted((r['trainable_parameters'], r['test_ppl']) for r in rows if r['method'] == key)
        if not pts:
            continue
        if key == 'eqpa' and has_zero:
            label = 'EQPA (RZZ+RX, |+⟩ⁿ, ours)'
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker=marker, color=colour, mfc=colour, mec='#333', mew=0.6, lw=1.2,
                ms=6, alpha=0.9, label=label)
    ax.set_xscale('log')
    ax.set_xlabel('# Trainable Parameters')
    ax.set_ylabel('Testing perplexity')
    ax.set_title('{}, Wikitext-2, {} Sharing'.format(model_label, 'with' if version == 'v2' else 'without'))
    ax.grid(True, which='both', alpha=0.25, lw=0.5)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / '{}_fig2_{}_eqpa.{}'.format(version, stem, ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('{} {:<10s} {} runs -> {}_fig2_{}_eqpa.png'.format(version, model_label, len(rows), version, stem))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--csv-out', type=Path, default=None)
    p.add_argument('--gpt2-v1'); p.add_argument('--gpt2-v2')
    p.add_argument('--gemma22b-v1'); p.add_argument('--gemma22b-v2')
    p.add_argument('--gemma2b-v1'); p.add_argument('--gemma2b-label', default='Gemma-2b')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.csv_out: a.csv_out.mkdir(parents=True, exist_ok=True)
    for stem, label, v1, v2 in [('gpt2', 'GPT-2', a.gpt2_v1, a.gpt2_v2),
                                ('gemma-2-2b', 'Gemma-2-2b', a.gemma22b_v1, a.gemma22b_v2),
                                ('gemma-2b', a.gemma2b_label, a.gemma2b_v1, None)]:
        if not v1:
            continue
        base = load(v1)
        draw(base, label, 'v1', stem, a.out, a.csv_out)
        if v2:
            draw([r for r in base if r['method'] in ('lora', 'qpa')] + load(v2), label, 'v2', stem, a.out, a.csv_out)


if __name__ == '__main__':
    main()
