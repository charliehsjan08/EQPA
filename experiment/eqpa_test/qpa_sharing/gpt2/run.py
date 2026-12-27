#!/usr/bin/env python3
"""QPA + MLP sharing test (GPT-2, Fig. 2 setup of arXiv:2410.09846v2) on NCHC Nano4.

The paper's QPA circuit (RY + CNOT ladder, |0>^n) and training are unchanged; only the mapping MLP is
replaced by the EQPA v2 even/odd sharing mapper (qpa_src/qpa_share_lora.py). Row 0 of sweep.tsv is
plain QPA (authors' qpa_lora.py) as a same-node control.

    python run.py --check                     # 1-2 min: parameter counts + 5 real updates per sweep row
    python run.py --task 2                    # row 2 of sweep.tsv (used by job_pack.sbatch)
    python run.py --method qpa_share --chunk 2048 --sharing 0.5

Settings identical to experiment\\eqpa_fig2\\v1\\gpt2 (rank 4, L = 8, 3 epochs, dropout 0.05,
LR 1e-5 linear, batch 1, seed 2025, fp16 autocast). The test perplexity after EVERY epoch is written
to outputs/<run>/epoch_metrics.json, so epoch 1 is the early result.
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
MODEL = DATA / 'gpt2'
DATASET = DATA / 'wikitext-2-raw-v1'
TRAIN = Path('src') / 'train.py'
SOURCES = {'qpa': Path('qpa_src') / 'qpa_lora.py', 'qpa_share': Path('qpa_src') / 'qpa_share_lora.py',
           'qpa_fixed': Path('qpa_src') / 'qpa_fixed_lora.py'}   # qpa_fixed: dense mapper, fixed index bits (ablation)

COMMON = ['--epochs', '3', '--dropout', '0.05', '--learning-rate', '1e-5',
          '--train-batch-size', '1', '--eval-batch-size', '2', '--seq-length', '512',
          '--seed', '2025', '--log-every', '1000', '--model', str(MODEL)]


def read_rows():
    rows = []
    for line in Path('sweep.tsv').read_text().splitlines()[1:]:
        if line.strip():
            _, method, rank, chunk, sharing = line.split()
            rows.append((method, int(rank), int(chunk), None if sharing == '-' else float(sharing)))
    return rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true', help='short test of every sweep row')
    p.add_argument('--method', choices=sorted(SOURCES), default='qpa_share')
    p.add_argument('--rank', type=int, default=4)
    p.add_argument('--chunk', type=int, default=2048, help='n_mlp')
    p.add_argument('--sharing', type=float, default=0.5)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--task', type=int)
    p.add_argument('--out', type=Path, default=Path('outputs'))
    args = p.parse_args()
    if args.task is not None:
        args.method, args.rank, args.chunk, args.sharing = read_rows()[args.task]
    if args.method in ('qpa', 'qpa_fixed'):
        args.sharing = None
    elif not 0.0 <= args.sharing <= 1.0:
        p.error('--sharing must be in [0, 1]')
    return args


def method_args(method, rank, chunk, depth):
    return COMMON + ['--qpa', '--qpa-file', str(SOURCES[method]), '--rank', str(rank),
                     '--chunk-size', str(chunk), '--qnn-depth', str(depth)]


def run_name(method, rank, chunk, depth, sharing):
    if method == 'qpa_share':
        name = 'qpa_share_s{:g}_n{}'.format(sharing, chunk)
    else:
        name = '{}_n{}'.format(method, chunk)
    if rank != 4:
        name += '_r{}'.format(rank)
    if depth != 8:
        name += '_L{}'.format(depth)
    return name


def train(cli, extra, label, sharing):
    cmd = [sys.executable, '-u', str(TRAIN)] + extra
    env = dict(os.environ, PYTHONIOENCODING='utf-8', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               HF_HUB_OFFLINE='1', HF_HOME=str((cli.out / '.hf_home').resolve()))
    if sharing is not None:
        env['QPA_SHARING'] = repr(float(sharing))
    threads = os.environ.get('SLURM_CPUS_PER_TASK', '4')
    env.setdefault('OMP_NUM_THREADS', threads)
    env.setdefault('MKL_NUM_THREADS', threads)
    print('\n=== {} (QPA_SHARING={}) ===\n$ {}'.format(label, env.get('QPA_SHARING', '-'), ' '.join(cmd)), flush=True)
    start = time.time()
    code = subprocess.call(cmd, env=env)
    print('=== {} finished in {:.1f} s (exit {}) ==='.format(label, time.time() - start, code), flush=True)
    if code != 0:
        sys.exit('FAILED: {} (exit code {})'.format(label, code))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_assets():
    missing = [str(p) for p in (MODEL / 'pytorch_model.bin', MODEL / 'vocab.json', DATASET / 'dataset_dict.json', TRAIN)
               + tuple(SOURCES.values()) if not p.exists()]
    if missing:
        sys.exit('Missing inputs: {}. Run `bash setup.sh` on the login node first.'.format(missing))


def check_config(run_dir, method, sharing):
    config = read(Path(run_dir) / 'run_config.json')
    want = 'sharing' if method == 'qpa_share' else 'dense'
    if config.get('mapper') != want or (sharing is not None and abs(config.get('sharing') - sharing) > 1e-12):
        sys.exit('run_config.json in {} says mapper={} sharing={}, expected {} {}'.format(
            run_dir, config.get('mapper'), config.get('sharing'), want, sharing))
    return config


def check(cli):
    root = cli.out / 'check'
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    report = {}
    for method, rank, chunk, sharing in read_rows():
        name = run_name(method, rank, chunk, 8, sharing)
        if name in report:
            continue
        run_dir = root / name
        train(cli, method_args(method, rank, chunk, 8) + [
            '--dataset', str(DATASET), '--smoke', '--warmup-steps', '5', '--measure-steps', '20',
            '--eval-steps', '5', '--output-dir', str(run_dir)], 'check: ' + name, sharing)
        config = check_config(run_dir, method, sharing)
        summary = read(run_dir / 'summary.json')
        report[name] = dict(status=summary['status'], qubits=config.get('qubits'),
                            trainable_parameters=config['trainable_parameters'],
                            seconds_per_update=round(summary['training']['seconds_per_update'], 4),
                            projected_full_run_hours_alone=round(summary['projected_full_run_compute_hours'], 2))
    ok = all(r['status'] == 'PASS' for r in report.values())
    print('\nCHECK REPORT ({})\n{}'.format('PASS' if ok else 'FAIL', json.dumps(report, indent=2)), flush=True)
    (root / 'check_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if not ok:
        sys.exit('CHECK FAILED')


def main():
    cli = parse_args()
    check_assets()
    cli.out.mkdir(parents=True, exist_ok=True)
    if cli.check:
        check(cli)
        return
    name = run_name(cli.method, cli.rank, cli.chunk, cli.depth, cli.sharing)
    out = cli.out / name
    extra = method_args(cli.method, cli.rank, cli.chunk, cli.depth) + ['--dataset', str(DATASET)]
    print('run.py:', json.dumps(dict(method=cli.method, rank=cli.rank, chunk=cli.chunk, sharing=cli.sharing,
                                     depth=cli.depth, out=str(out))), flush=True)
    if (out / 'summary.json').exists() and read(out / 'summary.json').get('status') == 'COMPLETE':
        print('{} is already complete; nothing to do.'.format(out), flush=True)
    elif (out / 'checkpoint_latest.pt').exists():
        train(cli, extra + ['--resume', str(out / 'checkpoint_latest.pt')], name + ' (resume)', cli.sharing)
    else:
        if out.exists() and any(out.iterdir()):
            sys.exit('{} has files but no checkpoint. Move it away to start over.'.format(out))
        train(cli, extra + ['--output-dir', str(out)], name, cli.sharing)
    check_config(out, cli.method, cli.sharing)
    summary = read(out / 'summary.json')
    print('FINAL {} | test loss {:.6f} | test perplexity {:.6f}'.format(
        name, summary['final_test_loss'], summary['final_test_perplexity']), flush=True)


if __name__ == '__main__':
    main()
