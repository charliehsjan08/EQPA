#!/usr/bin/env python3
"""eqpa_test: v1 (EQPA without Sharing) with ONLY the LR schedule changed to linear warm-up
(3% or 10% of all updates) + cosine decay to 0 (Ian's rule). Outputs go to outputs/w3/ or outputs/w10/.
sweep.tsv has a 5th column `warmup` (percent); `--warmup 3|10` for single runs.

Single entry point for Fig. 2 (second panel, Gemma) + EQPA, on NCHC Nano4.

Rerun of the Gemma panel on google/gemma-2-2b (the model that reproduces the paper's LoRA PPL;
see ../../fig2_gemma_check). Three groups (+ optional EQPA |0>^n, rows 18-23) on Gemma-2 (google/gemma-2-2b) / WikiText-2, LoRA on lm_head, 5 epochs (arXiv:2410.09846v2
Sec. 4.1 and Table 4: dropout 0.0, LR 1e-5 linear, batch 1, alpha = 2r):
    lora   plain LoRA,           rank r in {1, 2, 4, 8, 16, 32}
    qpa    authors' QPA-LoRA,    rank 4, n_mlp in {1024, 4096, 8192, 16258, 32768, 65536}, RY+CNOT, L = 8
    eqpa   our EQPA-LoRA,        same as qpa, circuit swapped for E1 (RZZ + RX, |+>^n), L = 8
    eqpa0  optional: EQPA with |0>^n input (qpa_src/eqpa_zero_lora.py; one line differs)
(16258 is the paper's printed value; its Table 9 parameter count 575,154 confirms it was used.)

    python run.py --quick                        # circuit self-test + 3 smoke runs + resume check
    python run.py --method qpa --chunk 8192      # one full run -> outputs/qpa_n8192/
    python run.py --task 7 --gpu 1               # row 7 of sweep.tsv on GPU 1 (used by job_pack.sbatch)

src/train.py is Charlie's reproduction script with one edit (the trainable-parameter check
accepts a circuit other than RY+CNOT). qpa_src/qpa_lora.py is the authors' file, unchanged;
qpa_src/eqpa_lora.py differs from it only in class QLayer.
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
MODEL = DATA / 'gemma-2-2b'
DATASET = DATA / 'wikitext-2-raw-v1'
TRAIN = Path('src') / 'train.py'
SOURCES = {'qpa': Path('qpa_src') / 'qpa_lora.py', 'eqpa': Path('qpa_src') / 'eqpa_lora.py',
           'eqpa0': Path('qpa_src') / 'eqpa_zero_lora.py'}

# arXiv:2410.09846v2 Appendix C Table 4 (LoRA and QPA LoRA share these), same as the LoRA job.
COMMON = ['--epochs', '5', '--dropout', '0.0', '--learning-rate', '1e-5',
          '--train-batch-size', '1', '--eval-batch-size', '2', '--seq-length', '512',
          '--seed', '2025', '--log-every', '1000', '--model', str(MODEL)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quick', action='store_true', help='short test of the whole pipeline')
    p.add_argument('--method', choices=['lora', 'qpa', 'eqpa', 'eqpa0'])
    p.add_argument('--rank', type=int, default=4)
    p.add_argument('--chunk', type=int, default=8192, help='n_mlp (qpa/eqpa only)')
    p.add_argument('--depth', type=int, default=8, help='circuit repetitions L (qpa/eqpa only)')
    p.add_argument('--task', type=int, help='run row TASK of sweep.tsv (0-based, header excluded)')
    p.add_argument('--warmup', type=int, default=3, choices=[3, 10],
                   help='eqpa_test: LR warm-up percent before cosine decay')
    p.add_argument('--resume', action='store_true', help='resume from checkpoint_latest.pt')
    p.add_argument('--gpu', default='0', help='GPU index passed to train.py (Slurm-visible index)')
    p.add_argument('--out', type=Path, default=Path('outputs'))
    args = p.parse_args()
    if args.task is not None:
        rows = [line.split() for line in Path('sweep.tsv').read_text().splitlines()[1:] if line.strip()]
        _, args.method, rank, chunk, warmup = rows[args.task]
        args.rank, args.chunk, args.warmup = int(rank), int(chunk), int(warmup)
    if not args.quick and args.method is None:
        p.error('give --quick, --method or --task')
    return args


def method_args(method, rank, chunk, depth, warmup=3):
    return base_method_args(method, rank, chunk, depth) + [
        '--lr-schedule', 'cosine', '--warmup-ratio', '{:.2f}'.format(warmup / 100)]


def base_method_args(method, rank, chunk, depth):
    if method == 'lora':
        return COMMON + ['--no-qpa', '--rank', str(rank)]
    return COMMON + ['--qpa', '--qpa-file', str(SOURCES[method]), '--rank', str(rank),
                     '--chunk-size', str(chunk), '--qnn-depth', str(depth)]


def run_name(method, rank, chunk, depth):
    if method == 'lora':
        return 'lora_r{}'.format(rank)
    name = '{}_n{}'.format(method, chunk)
    if rank != 4:
        name += '_r{}'.format(rank)
    if depth != 8:
        name += '_L{}'.format(depth)
    return name


def train(cli, extra, label):
    """Run src/train.py in its own process so each run starts clean."""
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


def check_assets():
    missing = [str(p) for p in (MODEL / 'config.json', MODEL / 'tokenizer.json',
                                DATASET / 'dataset_dict.json', TRAIN) if not p.exists()]
    if missing:
        sys.exit('Missing inputs: {}. Run `bash setup.sh` on the login node first.'.format(missing))
    if not list(MODEL.glob('*.safetensors')):
        sys.exit('No Gemma weights in {}. Run `bash setup.sh` with HF_TOKEN set.'.format(MODEL))


def quick(cli):
    root = cli.out / 'quick'
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    # 1) Circuit self-test: gate conventions, parameter counts, Z2 symmetry, gradients.
    code = subprocess.call([sys.executable, '-u', str(Path('tools') / 'check_circuits.py')])
    if code != 0:
        sys.exit('QUICK TEST FAILED: circuit self-test')

    # 2) Smoke runs (40 real updates + 10 test batches) with a full-run time projection.
    smokes = {}
    for method, chunk in (('lora', 0), ('qpa', 1024), ('eqpa', 1024)):   # n_mlp 1024 = 10 qubits, the slowest
        name = run_name(method, 4, chunk, 8)
        train(cli, method_args(method, 4, chunk, 8) + [
            '--dataset', str(DATASET), '--smoke', '--warmup-steps', '10', '--measure-steps', '30',
            '--eval-steps', '10', '--output-dir', str(root / ('smoke_' + name))], 'quick smoke: ' + name)
        smokes[name] = read(root / ('smoke_' + name) / 'summary.json')

    # 3) EQPA full-mode code path on 24 train / 8 test rows, 2 epochs, then resume from epoch 1.
    from datasets import DatasetDict, load_from_disk
    full = load_from_disk(str(DATASET))
    tiny_dir = root / 'tiny_dataset'
    DatasetDict(train=full['train'].select(range(24)),
                test=full['test'].select(range(8))).save_to_disk(str(tiny_dir))
    tiny = method_args('eqpa', 4, 8192, 8)
    tiny[tiny.index('--epochs') + 1] = '2'
    tiny[tiny.index('--log-every') + 1] = '8'
    tiny += ['--dataset', str(tiny_dir)]
    train(cli, tiny + ['--output-dir', str(root / 'tiny_full')], 'quick: tiny 2-epoch EQPA run')
    resume_dir = root / 'tiny_resume'
    resume_dir.mkdir()
    shutil.copyfile(root / 'tiny_full' / 'checkpoint_epoch_001.pt', resume_dir / 'checkpoint_latest.pt')
    train(cli, tiny + ['--resume', str(resume_dir / 'checkpoint_latest.pt')], 'quick: EQPA resume')
    straight, resumed = read(root / 'tiny_full' / 'summary.json'), read(root / 'tiny_resume' / 'summary.json')
    difference = abs(straight['final_test_loss'] - resumed['final_test_loss'])

    report = dict(
        status='PASS' if all(s['status'] == 'PASS' for s in smokes.values()) and resumed['status'] == 'COMPLETE'
        else 'FAIL',
        gpu=read(root / 'smoke_lora_r4' / 'run_config.json')['gpu'],
        trainable_parameters={k: read(root / ('smoke_' + k) / 'run_config.json')['trainable_parameters']
                              for k in smokes},
        seconds_per_update={k: s['training']['seconds_per_update'] for k, s in smokes.items()},
        projected_full_run_hours={k: round(s['projected_full_run_compute_hours'], 2) for k, s in smokes.items()},
        resume_loss_difference=difference,
        note='Smoke losses are not results. Use the projections to set --time in job_sweep.sbatch.')
    (root / 'quick_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('\nQUICK TEST REPORT\n' + json.dumps(report, indent=2), flush=True)
    if report['status'] != 'PASS':
        sys.exit('QUICK TEST FAILED')


def main():
    cli = parse_args()
    check_assets()
    cli.out.mkdir(parents=True, exist_ok=True)
    if cli.quick:
        quick(cli)
        return
    name = run_name(cli.method, cli.rank, cli.chunk, cli.depth)
    out = cli.out / 'w{}'.format(cli.warmup) / name
    extra = method_args(cli.method, cli.rank, cli.chunk, cli.depth, cli.warmup) + ['--dataset', str(DATASET)]
    print('run.py:', json.dumps(dict(warmup_percent=cli.warmup, method=cli.method, rank=cli.rank, chunk=cli.chunk, depth=cli.depth,
                                     out=str(out), resume=cli.resume)), flush=True)
    if (out / 'summary.json').exists() and read(out / 'summary.json').get('status') == 'COMPLETE':
        print('{} is already complete; nothing to do.'.format(out), flush=True)
    elif cli.resume or (out / 'checkpoint_latest.pt').exists():
        latest = out / 'checkpoint_latest.pt'
        if not latest.exists():
            sys.exit('No {} yet (no epoch finished). Move {} away and start again.'.format(latest, out))
        train(cli, extra + ['--resume', str(latest)], name + ' (resume)')
    else:
        if out.exists() and any(out.iterdir()):
            sys.exit('{} has files but no checkpoint. Move it away to start over.'.format(out))
        train(cli, extra + ['--output-dir', str(out)], name)
    summary = read(out / 'summary.json')
    print('FINAL w{} {} | test loss {:.6f} | test perplexity {:.6f}'.format(
        cli.warmup, name, summary['final_test_loss'], summary['final_test_perplexity']), flush=True)


if __name__ == '__main__':
    main()
