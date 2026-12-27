#!/usr/bin/env python3
"""Single entry point for the GPT-2 + plain LoRA reproduction job (NCHC Nano4).

    python run.py --quick     # < 5 min on a GPU: smoke test + tiny 2-epoch run + resume check
    python run.py             # full run: 3 epochs on WikiText-2, results in outputs/full/
    python run.py --resume    # continue outputs/full/ from its last completed epoch

The science lives, unchanged, in src/train.py (byte-identical to the script that
produced the reference result, sha256 d18f9f30...). This wrapper only fixes the
paper's hyperparameters, points train.py at relative data/ and outputs/ paths,
switches Hugging Face to offline mode and builds the quick test.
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
os.chdir(HERE)  # every path below is relative to the job folder

DATA = Path('data')
MODEL = DATA / 'gpt2'
DATASET = DATA / 'wikitext-2-raw-v1'
TRAIN = Path('src') / 'train.py'

# arXiv:2410.09846v2 Table 2 row 1 / Appendix C Table 4 (same flags as the original run.ps1).
PAPER_ARGS = ['--no-qpa', '--epochs', '3', '--rank', '4', '--dropout', '0.05',
              '--learning-rate', '1e-5', '--train-batch-size', '1', '--eval-batch-size', '2',
              '--seq-length', '512', '--seed', '2025', '--log-every', '100',
              '--model', str(MODEL)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quick', action='store_true', help='tiny run that exercises the whole pipeline')
    p.add_argument('--resume', action='store_true', help='resume outputs/full from checkpoint_latest.pt')
    p.add_argument('--out', type=Path, default=Path('outputs'), help='output root (default: outputs/)')
    p.add_argument('--cpu-shim', action='store_true',
                   help='LAPTOP TESTING ONLY: run train.py on CPU through tools/cpu_shim.py. Never on the cluster.')
    args = p.parse_args()
    if args.quick and args.resume:
        p.error('--quick and --resume cannot be combined')
    return args


def train(cli, extra, label):
    """Run src/train.py in its own process so each run starts clean."""
    launcher = [str(Path('tools') / 'cpu_shim.py')] if cli.cpu_shim else []
    cmd = [sys.executable, '-u'] + launcher + [str(TRAIN)] + extra
    env = dict(os.environ, PYTHONIOENCODING='utf-8', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               HF_HUB_OFFLINE='1', HF_HOME=str((cli.out / '.hf_home').resolve()))
    # Slurm gives us N cores; keep torch's CPU threads within them (the original run used 4).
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


def check_assets():
    missing = [str(p) for p in (MODEL / 'pytorch_model.bin', MODEL / 'vocab.json',
                                DATASET / 'dataset_dict.json', TRAIN) if not p.exists()]
    if missing:
        sys.exit('Missing inputs: {}. Run `bash get_data.sh` on the login node first.'.format(missing))


def quick(cli):
    """Whole pipeline, small: smoke timing run, tiny full run with checkpoints, resume check."""
    root = cli.out / 'quick'
    if root.exists():
        shutil.rmtree(root)  # the quick test is disposable; always start fresh
    root.mkdir(parents=True)

    # 1) The authors' own smoke mode: 40 real updates + 10 test batches + a full-run time projection.
    train(cli, PAPER_ARGS + ['--dataset', str(DATASET), '--smoke', '--warmup-steps', '10',
                             '--measure-steps', '30', '--eval-steps', '10',
                             '--output-dir', str(root / 'smoke')], 'quick 1/3: smoke')

    # 2) Full-mode code path (epoch loop, test eval, checkpoints, summary, adapter export)
    #    on a 24-row train / 8-row test subset, 2 epochs instead of 3.
    from datasets import DatasetDict, load_from_disk
    full = load_from_disk(str(DATASET))
    tiny_dir = root / 'tiny_dataset'
    DatasetDict(train=full['train'].select(range(24)),
                test=full['test'].select(range(8))).save_to_disk(str(tiny_dir))
    tiny_args = [a for a in PAPER_ARGS]
    tiny_args[tiny_args.index('--epochs') + 1] = '2'
    tiny_args[tiny_args.index('--log-every') + 1] = '8'
    tiny_args += ['--dataset', str(tiny_dir)]
    train(cli, tiny_args + ['--output-dir', str(root / 'tiny_full')], 'quick 2/3: tiny 2-epoch run')

    # 3) Resume: restart from the epoch-1 checkpoint in a fresh folder and finish epoch 2.
    #    It should land on the same final test loss as the uninterrupted run.
    resume_dir = root / 'tiny_resume'
    resume_dir.mkdir()
    shutil.copyfile(root / 'tiny_full' / 'checkpoint_epoch_001.pt', resume_dir / 'checkpoint_latest.pt')
    train(cli, tiny_args + ['--resume', str(resume_dir / 'checkpoint_latest.pt')], 'quick 3/3: resume')

    smoke, straight, resumed = (read(root / d / 'summary.json') for d in ('smoke', 'tiny_full', 'tiny_resume'))
    difference = abs(straight['final_test_loss'] - resumed['final_test_loss'])
    report = dict(
        status='PASS' if smoke['status'] == 'PASS' and resumed['status'] == 'COMPLETE' else 'FAIL',
        gpu=read(root / 'smoke' / 'run_config.json')['gpu'],
        smoke_seconds_per_update=smoke['training']['seconds_per_update'],
        smoke_seconds_per_test_batch=smoke['test']['seconds_per_batch'],
        projected_full_run_compute_hours=smoke['projected_full_run_compute_hours'],
        tiny_final_test_loss_straight=straight['final_test_loss'],
        tiny_final_test_loss_resumed=resumed['final_test_loss'],
        resume_loss_difference=difference,
        resume_reproduces_straight_run=difference <= 1e-4 * max(1.0, abs(straight['final_test_loss'])),
        note='Quick-test losses are not results. Only outputs/full/summary.json is.')
    (root / 'quick_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('\nQUICK TEST REPORT\n' + json.dumps(report, indent=2), flush=True)
    if report['status'] != 'PASS':
        sys.exit('QUICK TEST FAILED')
    if not report['resume_reproduces_straight_run']:
        print('WARNING: resumed run differs from the straight run (see quick_report.json).', flush=True)


def main():
    cli = parse_args()
    check_assets()
    cli.out.mkdir(parents=True, exist_ok=True)
    print('run.py config:', json.dumps(dict(quick=cli.quick, resume=cli.resume, out=str(cli.out),
                                            cpu_shim=cli.cpu_shim, paper_args=PAPER_ARGS,
                                            dataset=str(DATASET))), flush=True)
    if cli.quick:
        quick(cli)
        return
    full_dir = cli.out / 'full'
    if cli.resume:
        latest = full_dir / 'checkpoint_latest.pt'
        if not latest.exists():
            sys.exit('No {} yet (no epoch finished). Start over with a fresh `python run.py`.'.format(latest))
        train(cli, PAPER_ARGS + ['--dataset', str(DATASET), '--resume', str(latest)], 'full run (resume)')
    else:
        if full_dir.exists() and any(full_dir.iterdir()):
            sys.exit('{} is not empty. Use --resume, or move it away to start over.'.format(full_dir))
        train(cli, PAPER_ARGS + ['--dataset', str(DATASET), '--output-dir', str(full_dir)], 'full run')
    summary = read(full_dir / 'summary.json')
    print('FINAL test loss {:.6f} | test perplexity {:.6f} (paper: 1.595)'.format(
        summary['final_test_loss'], summary['final_test_perplexity']), flush=True)


if __name__ == '__main__':
    main()
