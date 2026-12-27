#!/usr/bin/env python3
"""fig2_gemma_check: three follow-up checks on the Gemma panel of Fig. 2 (arXiv:2410.09846v2).

Independent of ../eqpa_fig2 (own code copy, venv, outputs and logs). The settings are the same as
the Gemma panel: lm_head LoRA rank 4, WikiText-2, 5 epochs, dropout 0.0, LR 1e-5 linear decay,
batch 1, alpha = 2r, L = 8, sequence length 512, bf16 autocast. Rows of sweep.tsv:

    0  LoRA r4 on google/gemma-2-2b             Q1: is the PPL bias vs the paper caused by the model?
    1  EQPA |0>^n input, n_mlp 16258 (6 qubits)  Q2: does removing the |+> mirror tie change EQPA?
    2  EQPA |0>^n input, n_mlp 32768 (5 qubits)
    3  EQPA |0>^n input, n_mlp 65536 (4 qubits)
    4  EQPA |+>^n input, n_mlp 65536, seed 2026  Q3: is the bad 65536 point seed luck?
    5  QPA n4096 on gemma-2-2b, --fp32            Q4: why is our QPA ~0.016 above the paper (1.417)?
    6  QPA n4096 on gemma-2-2b, --dropout 0.05    (baseline: bf16 autocast, dropout 0.0 -> 1.4333)
    7  QPA n4096 on gemma-2-2b, both

    python run.py --quick              # circuit check + 2 smoke runs (gemma-2-2b LoRA, EQPA |0> n65536)
    python run.py --task 3 --gpu 1     # row 3 on GPU 1 (used by job_pack.sbatch) -> outputs/<name>/

src/train.py is byte-identical to ../eqpa_fig2/gemma/src/train.py. qpa_src/eqpa_lora.py is
byte-identical to the Gemma panel's; qpa_src/eqpa_zero_lora.py differs from it only in the line
`init_state = "zero"`.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
os.chdir(HERE)

DATA = Path('data')
DATASET = DATA / 'wikitext-2-raw-v1'
TRAIN = Path('src') / 'train.py'
COMMON = ['--epochs', '5', '--dropout', '0.0', '--learning-rate', '1e-5',
          '--train-batch-size', '1', '--eval-batch-size', '2', '--seq-length', '512', '--log-every', '1000']


def rows():
    lines = Path('sweep.tsv').read_text(encoding='utf-8').splitlines()
    head = lines[0].split('\t')
    return [dict(zip(head, line.split('\t'))) for line in lines[1:] if line.strip()]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--task', type=int, help='row of sweep.tsv (0-based)')
    p.add_argument('--gpu', default='0', help='GPU index passed to train.py (Slurm-visible index)')
    p.add_argument('--out', type=Path, default=Path('outputs'))
    args = p.parse_args()
    if not args.quick and args.task is None:
        p.error('give --quick or --task N')
    return args


def train_args(row):
    args = COMMON + ['--model', str(DATA / row['model']), '--seed', row['seed'], '--rank', row['rank']]
    if row.get('extra', '-') != '-':
        args = args + row['extra'].split()      # later flags override COMMON (argparse: last value wins)
    if row['method'] == 'lora':
        return args + ['--no-qpa']
    return args + ['--qpa', '--qpa-file', str(Path('qpa_src') / row['qpa_file']),
                   '--chunk-size', row['chunk'], '--qnn-depth', '8']


def train(cli, extra, label):
    cmd = [sys.executable, '-u', str(TRAIN), '--gpu', str(cli.gpu)] + extra
    env = dict(os.environ, PYTHONIOENCODING='utf-8', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               HF_HUB_OFFLINE='1', HF_HOME=str((cli.out / '.hf_home').resolve()))
    threads = os.environ.get('SLURM_CPUS_PER_TASK', '4')
    env.setdefault('OMP_NUM_THREADS', threads)
    env.setdefault('MKL_NUM_THREADS', threads)
    print('\n=== {} ===\n$ {}'.format(label, ' '.join(cmd)), flush=True)
    start = time.time()
    code = subprocess.call(cmd, env=env)
    print('=== {} finished in {:.1f} s (exit {}) ==='.format(label, time.time() - start, code), flush=True)
    if code != 0:
        sys.exit('FAILED: {} (exit code {})'.format(label, code))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_assets(models):
    missing = [str(p) for m in models for p in (DATA / m / 'config.json', DATA / m / 'tokenizer.json')
               if not p.exists()]
    missing += [str(p) for p in (DATASET / 'dataset_dict.json', TRAIN) if not p.exists()]
    missing += ['{}/*.safetensors'.format(DATA / m) for m in models if not list((DATA / m).glob('*.safetensors'))]
    if missing:
        sys.exit('Missing inputs: {}. Run `bash setup.sh` on the login node first.'.format(missing))


def quick(cli):
    check_assets(['gemma-2b', 'gemma-2-2b'])
    root = cli.out / 'quick'
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    if subprocess.call([sys.executable, '-u', str(Path('tools') / 'check_circuits.py')]) != 0:
        sys.exit('QUICK TEST FAILED: circuit check')
    smokes = {}
    for task in (0, 3):   # gemma-2-2b LoRA; EQPA |0>^n at 4 qubits
        row = rows()[task]
        out = root / ('smoke_' + row['name'])
        train(cli, train_args(row) + ['--dataset', str(DATASET), '--smoke', '--warmup-steps', '10',
                                      '--measure-steps', '30', '--eval-steps', '10', '--output-dir', str(out)],
              'quick smoke: ' + row['name'])
        smokes[row['name']] = dict(summary=read(out / 'summary.json'), config=read(out / 'run_config.json'))
    report = dict(
        status='PASS' if all(s['summary']['status'] == 'PASS' for s in smokes.values()) else 'FAIL',
        model={k: '{} vocab {} hidden {}'.format(s['config']['model_type'], s['config']['vocab_size'],
                                                 s['config']['hidden_size']) for k, s in smokes.items()},
        init_state={k: s['config'].get('init_state', '-') for k, s in smokes.items()},
        trainable_parameters={k: s['config']['trainable_parameters'] for k, s in smokes.items()},
        projected_full_run_hours={k: round(s['summary']['projected_full_run_compute_hours'], 2)
                                  for k, s in smokes.items()},
        note='Smoke losses are not results.')
    (root / 'quick_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('\nQUICK TEST REPORT\n' + json.dumps(report, indent=2), flush=True)
    if report['status'] != 'PASS':
        sys.exit('QUICK TEST FAILED')


def main():
    cli = parse_args()
    cli.out.mkdir(parents=True, exist_ok=True)
    if cli.quick:
        quick(cli)
        return
    row = rows()[cli.task]
    check_assets([row['model']])
    out = cli.out / row['name']
    extra = train_args(row) + ['--dataset', str(DATASET)]
    print('run.py:', json.dumps(dict(row, out=str(out))), flush=True)
    if (out / 'summary.json').exists() and read(out / 'summary.json').get('status') == 'COMPLETE':
        print('{} is already complete; nothing to do.'.format(out), flush=True)
    elif (out / 'checkpoint_latest.pt').exists():
        train(cli, extra + ['--resume', str(out / 'checkpoint_latest.pt')], row['name'] + ' (resume)')
    else:
        if out.exists() and any(out.iterdir()):
            sys.exit('{} has files but no checkpoint. Move it away to start over.'.format(out))
        train(cli, extra + ['--output-dir', str(out)], row['name'])
    summary = read(out / 'summary.json')
    print('FINAL {} | test loss {:.6f} | test perplexity {:.6f}'.format(
        row['name'], summary['final_test_loss'], summary['final_test_perplexity']), flush=True)


if __name__ == '__main__':
    main()
