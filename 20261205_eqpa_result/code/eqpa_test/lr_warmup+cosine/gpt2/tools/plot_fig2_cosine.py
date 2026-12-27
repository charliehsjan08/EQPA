#!/usr/bin/env python3
"""eqpa_test: plot Fig. 2 (arXiv:2410.09846) for the warm-up + cosine LR runs, one figure per warm-up.

    python tools/plot_fig2_cosine.py [outputs_dir]

Reads outputs/w3/<run>/ and outputs/w10/<run>/ (summary.json with status COMPLETE + run_config.json)
and writes, in outputs/:
    v1-cos3_fig2_<model>_eqpa.png/.pdf   v1-cos3_fig2_<model>_results.csv     (3% warm-up)
    v1-cos10_fig2_<model>_eqpa.png/.pdf  v1-cos10_fig2_<model>_results.csv    (10% warm-up)
Title: "<Model>, Wikitext-2, without Sharing, 3%" (or 10%). The model comes from the folder name
(gpt2 -> GPT-2, gemma-2-2b -> Gemma-2-2b). Needs only matplotlib. Style = experiment/plot_scripts/make_fig2.py.
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
STEM = HERE.name if HERE.name in ('gpt2', 'gemma-2-2b') else 'gpt2'
LABEL = {'gpt2': 'GPT-2', 'gemma-2-2b': 'Gemma-2-2b'}[STEM]
STYLE = {  # method -> (label, colour, marker)
    'lora': ('LoRA', '#d1495b', 'o'),
    'qpa': ('QPA (RY+CNOT)', '#7b8fc7', 's'),
    'eqpa': ('EQPA (RZZ+RX, ours)', '#2a9d8f', '^'),
}
FIELDS = ['run', 'method', 'warmup_percent', 'lr_warmup_steps', 'rank', 'n_mlp', 'qubits', 'quantum_parameters',
          'trainable_parameters', 'test_loss', 'test_ppl', 'train_hours']


def load(runs_dir, warmup):
    rows = []
    for sp in sorted(Path(runs_dir).glob('*/summary.json')):
        run = sp.parent
        s = json.loads(sp.read_text(encoding='utf-8'))
        if s.get('status') != 'COMPLETE':
            continue
        c = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
        if c.get('lr_schedule') != 'cosine' or abs(c.get('warmup_ratio', -1) - warmup / 100) > 1e-9:
            sys.exit('{} is not a cosine run with {}% warm-up'.format(run, warmup))
        m = 'lora' if c['adapter_method'] == 'lora' else ('eqpa' if c.get('ansatz') == 'E1' else 'qpa')
        if m == 'eqpa' and c.get('init_state') == 'zero':
            continue
        rows.append(dict(run=run.name, method=m, warmup_percent=warmup, lr_warmup_steps=c.get('lr_warmup_steps'),
                         rank=c['rank'], n_mlp=c.get('chunk_size', '') if m != 'lora' else '',
                         qubits=c.get('qubits', '') if m != 'lora' else '',
                         quantum_parameters=c.get('quantum_parameters', '') if m != 'lora' else '',
                         trainable_parameters=c['trainable_parameters'],
                         test_loss=s['final_test_loss'], test_ppl=s['final_test_perplexity'],
                         train_hours=round(s['total_training_seconds'] / 3600, 3)))
    return rows


def draw(rows, warmup, out):
    version = 'v1-cos{}'.format(warmup)
    rows = sorted(rows, key=lambda r: (list(STYLE).index(r['method']), r['trainable_parameters']))
    with open(out / '{}_fig2_{}_results.csv'.format(version, STEM), 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for key, (label, colour, marker) in STYLE.items():
        pts = sorted((r['trainable_parameters'], r['test_ppl']) for r in rows if r['method'] == key)
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker=marker, color=colour, mfc=colour, mec='#333', mew=0.6, lw=1.2,
                    ms=6, alpha=0.9, label=label)
    ax.set_xscale('log')
    ax.set_xlabel('# Trainable Parameters')
    ax.set_ylabel('Testing perplexity')
    ax.set_title('{}, Wikitext-2, without Sharing, {}%'.format(LABEL, warmup))
    ax.grid(True, which='both', alpha=0.25, lw=0.5)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / '{}_fig2_{}_eqpa.{}'.format(version, STEM, ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('{}: {} runs -> {}_fig2_{}_eqpa.png'.format(version, len(rows), version, STEM))
    for r in rows:
        print('  {:5s} params {:>9,d}  PPL {:.5f}  ({})'.format(r['method'], r['trainable_parameters'], r['test_ppl'], r['run']))


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'outputs'
    done = 0
    for warmup in (3, 10):
        rows = load(out / 'w{}'.format(warmup), warmup)
        if rows:
            draw(rows, warmup, out); done += 1
        else:
            print('no completed runs in {}'.format(out / 'w{}'.format(warmup)))
    if not done:
        sys.exit(1)


if __name__ == '__main__':
    main()
