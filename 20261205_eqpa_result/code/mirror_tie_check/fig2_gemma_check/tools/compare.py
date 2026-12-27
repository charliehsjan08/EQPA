#!/usr/bin/env python3
"""Print the fig2_gemma_check results next to the Gemma-panel runs they are compared with.

    python tools/compare.py

Reads outputs/<name>/epoch_metrics.json (works while runs are still going: it shows finished epochs).
Reference rows are read from ~/work/eqpa_fig2/gemma/outputs if that folder exists; otherwise the final
test PPLs of the Gemma panel (2026-11-19) printed below are used.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OLD = Path.home() / 'work' / 'eqpa_fig2' / 'gemma' / 'outputs'
PANEL = {'lora_r4': 1.4314, 'qpa_n16258': 1.4292, 'qpa_n32768': 1.4286, 'qpa_n65536': 1.4287,
         'eqpa_n16258': 1.4285, 'eqpa_n32768': 1.4475, 'eqpa_n65536': 1.4640}
GROUPS = [('Q1  model choice (LoRA r4)', [('gemma-2-2b (new)', HERE / 'outputs' / 'lora_r4_gemma2-2b'),
                                          ('gemma-2b (panel)', OLD / 'lora_r4')]),
          ('Q2  EQPA input state', [(label.format(c), path.format(c)) for c in (16258, 32768, 65536)
                                    for label, path in (('|0> n{} (new)', str(HERE / 'outputs' / 'eqpa0_n{}')),
                                                        ('|+> n{} (panel)', str(OLD / 'eqpa_n{}')),
                                                        ('QPA n{} (panel)', str(OLD / 'qpa_n{}')))]),
          ('Q4  QPA n4096 on gemma-2-2b vs paper 1.417', [
              ('bf16, drop 0.0 (panel)', Path.home() / 'work' / 'eqpa_fig2' / 'gemma-2-2b' / 'outputs' / 'qpa_n4096'),
              ('fp32, drop 0.0 (new)', HERE / 'outputs' / 'qpa_n4096_g2_fp32'),
              ('bf16, drop 0.05 (new)', HERE / 'outputs' / 'qpa_n4096_g2_drop05'),
              ('fp32, drop 0.05 (new)', HERE / 'outputs' / 'qpa_n4096_g2_fp32_drop05')]),
          ('Q5  QPA n4096 on gemma-2-2b, learning rate (bf16, drop 0.0)', [
              ('LR 1e-5 (panel)', Path.home() / 'work' / 'eqpa_fig2' / 'gemma-2-2b' / 'outputs' / 'qpa_n4096'),
              ('LR 3e-5 (new)', HERE / 'outputs' / 'qpa_n4096_g2_lr3e-5'),
              ('LR 1e-4 (new)', HERE / 'outputs' / 'qpa_n4096_g2_lr1e-4'),
              ('LR 3e-4 (new)', HERE / 'outputs' / 'qpa_n4096_g2_lr3e-4')]),
          ('Q3  seed, EQPA |+> n65536', [('seed 2026 (new)', HERE / 'outputs' / 'eqpa_n65536_seed2026'),
                                         ('seed 2025 (panel)', OLD / 'eqpa_n65536')])]


def epochs(path):
    f = Path(path) / 'epoch_metrics.json'
    return json.loads(f.read_text()) if f.exists() else []


for title, runs in GROUPS:
    print('\n' + title)
    print('  {:20s} {}  {:>10s} {:>8s}'.format('run', ' '.join('{:>8s}'.format('ep%d' % e) for e in range(1, 6)),
                                              'train ep5', 'hours'))
    for label, path in runs:
        hist = epochs(path)
        ppl = ['{:8.4f}'.format(h['test']['perplexity']) for h in hist] + ['{:>8s}'.format('-')] * (5 - len(hist))
        if not hist and Path(path).name in PANEL:
            ppl[4] = '{:8.4f}'.format(PANEL[Path(path).name])
        train = '{:10.4f}'.format(hist[-1]['training']['mean_loss']) if len(hist) == 5 else '{:>10s}'.format('-')
        hours = sum(h['training']['seconds'] + h['test']['seconds'] for h in hist) / 3600
        print('  {:20s} {}  {} {:8.2f}'.format(label, ' '.join(ppl), train, hours))
