#!/usr/bin/env python3
"""QISKIT PORT of the main result (Fig. 2, GPT-2 panel): QPA and EQPA v2 with the quantum circuits
implemented in Qiskit and executed on the Qiskit Aer simulator (qpa_src/qiskit_circuits.py).

    python run.py --quick                         # Qiskit-vs-TorchQuantum check + self-test + smoke runs + resume check
    python run.py --task 0                        # row 0 of sweep.tsv (used by job_pack.sbatch)
    python run.py --method eqpa_v2 --chunk 2048   # one full run -> outputs/qiskit_eqpa_v2_s0.5_n2048/
    python run.py --method qpa --chunk 2048       # authors' QPA circuit in Qiskit -> outputs/qiskit_qpa_n2048/

Everything except the circuit is identical to ../../eqpa_fig2/v2_sharing/gpt2 (EQPA v2) and
../../eqpa_fig2/v1/gpt2 (QPA): GPT-2, WikiText-2, LoRA on lm_head, rank 4, L = 8, 3 epochs,
dropout 0.05, LR 1e-5 linear, batch 1, seed 2025, fp16 autocast.
  qpa_src/eqpa_v2_qiskit_lora.py = eqpa_v2_lora.py with QLayer -> Qiskit E1 circuit
  qpa_src/qpa_qiskit_lora.py     = authors' qpa_lora.py with QLayer -> Qiskit RY+CNOT circuit
The sharing ratio s reaches the EQPA source through the environment variable EQPA_SHARING.
QISKIT_SHOTS (default 0 = exact probabilities) switches to sampled probabilities.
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
SOURCES = {'eqpa_v2': Path('qpa_src') / 'eqpa_v2_qiskit_lora.py', 'qpa': Path('qpa_src') / 'qpa_qiskit_lora.py'}

COMMON = ['--epochs', '3', '--dropout', '0.05', '--learning-rate', '1e-5',
          '--train-batch-size', '1', '--eval-batch-size', '2', '--seq-length', '512',
          '--seed', '2025', '--log-every', '1000', '--model', str(MODEL)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quick', action='store_true', help='short test of the whole pipeline')
    p.add_argument('--method', choices=sorted(SOURCES), default='eqpa_v2')
    p.add_argument('--rank', type=int, default=4)
    p.add_argument('--chunk', type=int, default=2048, help='n_mlp')
    p.add_argument('--sharing', type=float, default=0.5, help='fraction of even channels, 0..1')
    p.add_argument('--depth', type=int, default=8, help='circuit repetitions L')
    p.add_argument('--gpu', default='0', help='GPU index passed to train.py (Slurm-visible index)')
    p.add_argument('--task', type=int, help='run row TASK of sweep.tsv (0-based, header excluded)')
    p.add_argument('--resume', action='store_true', help='resume from checkpoint_latest.pt')
    p.add_argument('--out', type=Path, default=Path('outputs'))
    args = p.parse_args()
    if args.task is not None:
        rows = [line.split() for line in Path('sweep.tsv').read_text().splitlines()[1:] if line.strip()]
        _, method, rank, chunk, sharing = rows[args.task]
        assert method in SOURCES, method
        args.method, args.rank, args.chunk = method, int(rank), int(chunk)
        args.sharing = float(sharing) if method == 'eqpa_v2' else 0.5
    if not 0.0 <= args.sharing <= 1.0:
        p.error('--sharing must be in [0, 1]')
    return args


def method_args(rank, chunk, depth, method='eqpa_v2'):
    return COMMON + ['--qpa', '--qpa-file', str(SOURCES[method]), '--rank', str(rank),
                     '--chunk-size', str(chunk), '--qnn-depth', str(depth)]


def run_name(rank, chunk, depth, sharing, method='eqpa_v2'):
    name = ('qiskit_eqpa_v2_s{:g}_n{}'.format(sharing, chunk) if method == 'eqpa_v2'
            else 'qiskit_qpa_n{}'.format(chunk))
    if rank != 4:
        name += '_r{}'.format(rank)
    if depth != 8:
        name += '_L{}'.format(depth)
    return name


def train(cli, extra, label, sharing):
    """Run src/train.py in its own process so each run starts clean."""
    cmd = [sys.executable, '-u', str(TRAIN)] + extra
    env = dict(os.environ, PYTHONIOENCODING='utf-8', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               HF_HUB_OFFLINE='1', HF_HOME=str((cli.out / '.hf_home').resolve()), EQPA_SHARING=repr(float(sharing)))
    threads = os.environ.get('SLURM_CPUS_PER_TASK', '4')
    env.setdefault('OMP_NUM_THREADS', threads)
    env.setdefault('MKL_NUM_THREADS', threads)
    print('\n=== {} (EQPA_SHARING={}) ===\n$ {}'.format(label, env['EQPA_SHARING'], ' '.join(cmd)), flush=True)
    start = time.time()
    code = subprocess.call(cmd, env=env)
    print('=== {} finished in {:.1f} s (exit {}) ==='.format(label, time.time() - start, code), flush=True)
    if code != 0:
        sys.exit('FAILED: {} (exit code {})'.format(label, code))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_assets():
    missing = [str(p) for p in (MODEL / 'pytorch_model.bin', MODEL / 'vocab.json', DATASET / 'dataset_dict.json', TRAIN) + tuple(SOURCES.values()) if not p.exists()]
    if missing:
        sys.exit('Missing inputs: {}. Run `bash setup.sh` on the login node first.'.format(missing))


def check_config(run_dir, sharing, method='eqpa_v2'):
    config = read(Path(run_dir) / 'run_config.json')
    if not str(config.get('quantum_backend', '')).startswith('qiskit_aer'):
        sys.exit('run_config.json in {} says quantum_backend={}, expected Qiskit Aer'.format(
            run_dir, config.get('quantum_backend')))
    if method == 'qpa':
        if config.get('mapper') != 'dense' or config.get('ansatz') != 'RY_CNOT':
            sys.exit('run_config.json in {} is not the QPA circuit'.format(run_dir))
        return config
    if config.get('mapper') != 'sharing' or abs(config.get('sharing') - sharing) > 1e-12:
        sys.exit('run_config.json in {} says mapper={} sharing={}, expected sharing {}'.format(
            run_dir, config.get('mapper'), config.get('sharing'), sharing))
    return config


def quick(cli):
    root = cli.out / 'quick'
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    # 0) Qiskit circuits vs the TorchQuantum originals: same angles, probabilities, gradients.
    code = subprocess.call([sys.executable, '-u', str(Path('tools') / 'check_qiskit.py')])
    if code != 0:
        sys.exit('QUICK TEST FAILED: tools/check_qiskit.py')

    # 1) Self-test of the v2 mapper: parameter counts, complement relations, gradients.
    code = subprocess.call([sys.executable, '-u', str(Path('tools') / 'check_v2.py')])
    if code != 0:
        sys.exit('QUICK TEST FAILED: tools/check_v2.py')

    # 2) Smoke runs (real updates + test batches) with a full-run time projection.
    smokes = {}
    for method, chunk, sharing in (('eqpa_v2', 256, 0.5), ('eqpa_v2', 2048, 0.5), ('qpa', 2048, 0.5), ('qpa', 256, 0.5)):
        name = run_name(4, chunk, 8, sharing, method)
        train(cli, method_args(4, chunk, 8, method) + [
            '--dataset', str(DATASET), '--smoke', '--warmup-steps', '10', '--measure-steps', '30',
            '--eval-steps', '10', '--output-dir', str(root / ('smoke_' + name))], 'quick smoke: ' + name, sharing)
        check_config(root / ('smoke_' + name), sharing, method)
        smokes[name] = read(root / ('smoke_' + name) / 'summary.json')

    # 3) Full-mode code path on 24 train / 8 test rows, 2 epochs, then resume from epoch 1.
    from datasets import DatasetDict, load_from_disk
    full = load_from_disk(str(DATASET))
    tiny_dir = root / 'tiny_dataset'
    DatasetDict(train=full['train'].select(range(24)),
                test=full['test'].select(range(8))).save_to_disk(str(tiny_dir))
    tiny = method_args(4, 2048, 8)
    tiny[tiny.index('--epochs') + 1] = '2'
    tiny[tiny.index('--log-every') + 1] = '8'
    tiny += ['--dataset', str(tiny_dir)]
    train(cli, tiny + ['--output-dir', str(root / 'tiny_full')], 'quick: tiny 2-epoch EQPA v2 run', 0.5)
    resume_dir = root / 'tiny_resume'
    resume_dir.mkdir()
    shutil.copyfile(root / 'tiny_full' / 'checkpoint_epoch_001.pt', resume_dir / 'checkpoint_latest.pt')
    train(cli, tiny + ['--resume', str(resume_dir / 'checkpoint_latest.pt')], 'quick: EQPA v2 resume', 0.5)
    straight, resumed = read(root / 'tiny_full' / 'summary.json'), read(root / 'tiny_resume' / 'summary.json')
    difference = abs(straight['final_test_loss'] - resumed['final_test_loss'])

    report = dict(
        status='PASS' if all(s['status'] == 'PASS' for s in smokes.values()) and resumed['status'] == 'COMPLETE'
        else 'FAIL',
        trainable_parameters={k: read(root / ('smoke_' + k) / 'run_config.json')['trainable_parameters']
                              for k in smokes},
        seconds_per_update={k: s['training']['seconds_per_update'] for k, s in smokes.items()},
        projected_full_run_hours={k: round(s['projected_full_run_compute_hours'], 2) for k, s in smokes.items()},
        resume_loss_difference=difference,
        note='Smoke losses are not results.')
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
    name = run_name(cli.rank, cli.chunk, cli.depth, cli.sharing, cli.method)
    out = cli.out / name
    extra = method_args(cli.rank, cli.chunk, cli.depth, cli.method) + ['--dataset', str(DATASET)]
    print('run.py:', json.dumps(dict(method=cli.method, backend='qiskit_aer', rank=cli.rank, chunk=cli.chunk, sharing=cli.sharing,
                                     depth=cli.depth, out=str(out), resume=cli.resume)), flush=True)
    if (out / 'summary.json').exists() and read(out / 'summary.json').get('status') == 'COMPLETE':
        print('{} is already complete; nothing to do.'.format(out), flush=True)
    elif cli.resume or (out / 'checkpoint_latest.pt').exists():
        latest = out / 'checkpoint_latest.pt'
        if not latest.exists():
            sys.exit('No {} yet (no epoch finished). Move {} away and start again.'.format(latest, out))
        train(cli, extra + ['--resume', str(latest)], name + ' (resume)', cli.sharing)
    else:
        if out.exists() and any(out.iterdir()):
            sys.exit('{} has files but no checkpoint. Move it away to start over.'.format(out))
        train(cli, extra + ['--output-dir', str(out)], name, cli.sharing)
    check_config(out, cli.sharing, cli.method)
    summary = read(out / 'summary.json')
    print('FINAL {} | test loss {:.6f} | test perplexity {:.6f}'.format(
        name, summary['final_test_loss'], summary['final_test_perplexity']), flush=True)


if __name__ == '__main__':
    main()
