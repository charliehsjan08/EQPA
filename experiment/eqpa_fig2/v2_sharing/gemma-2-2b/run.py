#!/usr/bin/env python3
"""EQPA v2 (E1 circuit + MLP sharing) for Fig. 2 of arXiv:2410.09846v2, Gemma panel on google/gemma-2-2b, on NCHC Nano4.

Only EQPA v2 is run here. LoRA and QPA are NOT rerun: the plot reuses our earlier results
(baseline/fig2_gemma-2-2b_lora_qpa.csv, copied from ../../eqpa_fig2/gemma-2-2b).

    python run.py --quick                              # self-test + smoke runs (r=16) + resume check
    python run.py --chunk 8192                         # one full run, r 16, sharing 0.75 -> outputs/eqpa_v2_s0.75_n8192_r16/
    python run.py --chunk 8192 --sharing 0             # another sharing ratio -> outputs/eqpa_v2_s0_n8192_r16/
    python run.py --task 3 --gpu 1                              # row 3 of sweep.tsv (used by job_pack.sbatch)

2026-12-08: Fig. 2 rerun at rank r = 16 (best gemma-2-2b rank from eqpa_test/rank_sweep), two sharing
values s = 0.75 (rows 0-5) and s = 0 (rows 6-11) x 6 n_mlp. Run folders get the suffix _r16, so the
older r = 4, s = 0.5 runs in outputs/ are not touched.

Settings are identical to ../../eqpa_fig2/gemma-2-2b (gemma-2-2b, WikiText-2, LoRA on lm_head, rank 16 (was 4 before 2026-12-08), L = 8, 5 epochs, dropout 0.0, LR 1e-5 linear, batch 1, seed 2025, bf16 autocast).
The only differences: qpa_src/eqpa_v2_lora.py (the E1 circuit is unchanged; the dense mapper is
replaced by the even/odd sharing mapper) and two marked edits in src/train.py.
The sharing ratio s reaches qpa_src/eqpa_v2_lora.py through the environment variable EQPA_SHARING.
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
SOURCE = Path('qpa_src') / 'eqpa_v2_lora.py'

COMMON = ['--epochs', '5', '--dropout', '0.0', '--learning-rate', '1e-5',
          '--train-batch-size', '1', '--eval-batch-size', '2', '--seq-length', '512',
          '--seed', '2025', '--log-every', '1000', '--model', str(MODEL)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quick', action='store_true', help='short test of the whole pipeline')
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--chunk', type=int, default=8192, help='n_mlp')
    p.add_argument('--sharing', type=float, default=0.75, help='fraction of even channels, 0..1')
    p.add_argument('--depth', type=int, default=8, help='circuit repetitions L')
    p.add_argument('--gpu', default='0', help='GPU index passed to train.py (Slurm-visible index)')
    p.add_argument('--task', type=int, help='run row TASK of sweep.tsv (0-based, header excluded)')
    p.add_argument('--resume', action='store_true', help='resume from checkpoint_latest.pt')
    p.add_argument('--out', type=Path, default=Path('outputs'))
    args = p.parse_args()
    if args.task is not None:
        rows = [line.split() for line in Path('sweep.tsv').read_text().splitlines()[1:] if line.strip()]
        _, method, rank, chunk, sharing = rows[args.task]
        assert method == 'eqpa_v2', method
        args.rank, args.chunk, args.sharing = int(rank), int(chunk), float(sharing)
    if not 0.0 <= args.sharing <= 1.0:
        p.error('--sharing must be in [0, 1]')
    return args


def method_args(rank, chunk, depth):
    return COMMON + ['--qpa', '--qpa-file', str(SOURCE), '--rank', str(rank),
                     '--chunk-size', str(chunk), '--qnn-depth', str(depth)]


def run_name(rank, chunk, depth, sharing):
    name = 'eqpa_v2_s{:g}_n{}'.format(sharing, chunk)
    if rank != 4:
        name += '_r{}'.format(rank)
    if depth != 8:
        name += '_L{}'.format(depth)
    return name


def train(cli, extra, label, sharing):
    """Run src/train.py in its own process so each run starts clean."""
    cmd = [sys.executable, '-u', str(TRAIN), '--gpu', str(cli.gpu)] + extra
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
    missing = [str(p) for p in (MODEL / 'config.json', MODEL / 'tokenizer.json', DATASET / 'dataset_dict.json', TRAIN, SOURCE) if not p.exists()]
    if missing:
        sys.exit('Missing inputs: {}. Run `bash setup.sh` on the login node first.'.format(missing))


def check_config(run_dir, sharing):
    config = read(Path(run_dir) / 'run_config.json')
    if config.get('mapper') != 'sharing' or abs(config.get('sharing') - sharing) > 1e-12:
        sys.exit('run_config.json in {} says mapper={} sharing={}, expected sharing {}'.format(
            run_dir, config.get('mapper'), config.get('sharing'), sharing))
    return config


def quick(cli):
    root = cli.out / 'quick'
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    # 1) Self-test of the v2 mapper: parameter counts, complement relations, gradients.
    code = subprocess.call([sys.executable, '-u', str(Path('tools') / 'check_v2.py')])
    if code != 0:
        sys.exit('QUICK TEST FAILED: tools/check_v2.py')

    # 2) Smoke runs (real updates + test batches) with a full-run time projection.
    smokes = {}
    # r = 16: n_mlp 1024 -> 12 qubits (largest circuit of the sweep), 65536 -> 6 qubits
    for chunk, sharing in ((1024, 0.0), (65536, 0.75)):
        name = run_name(16, chunk, 8, sharing)
        train(cli, method_args(16, chunk, 8) + [
            '--dataset', str(DATASET), '--smoke', '--warmup-steps', '10', '--measure-steps', '30',
            '--eval-steps', '10', '--output-dir', str(root / ('smoke_' + name))], 'quick smoke: ' + name, sharing)
        check_config(root / ('smoke_' + name), sharing)
        smokes[name] = read(root / ('smoke_' + name) / 'summary.json')

    # 3) Full-mode code path on 24 train / 8 test rows, 2 epochs, then resume from epoch 1.
    from datasets import DatasetDict, load_from_disk
    full = load_from_disk(str(DATASET))
    tiny_dir = root / 'tiny_dataset'
    DatasetDict(train=full['train'].select(range(24)),
                test=full['test'].select(range(8))).save_to_disk(str(tiny_dir))
    tiny = method_args(16, 8192, 8)
    tiny[tiny.index('--epochs') + 1] = '2'
    tiny[tiny.index('--log-every') + 1] = '8'
    tiny += ['--dataset', str(tiny_dir)]
    train(cli, tiny + ['--output-dir', str(root / 'tiny_full')], 'quick: tiny 2-epoch EQPA v2 run', 0.75)
    resume_dir = root / 'tiny_resume'
    resume_dir.mkdir()
    shutil.copyfile(root / 'tiny_full' / 'checkpoint_epoch_001.pt', resume_dir / 'checkpoint_latest.pt')
    train(cli, tiny + ['--resume', str(resume_dir / 'checkpoint_latest.pt')], 'quick: EQPA v2 resume', 0.75)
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
    name = run_name(cli.rank, cli.chunk, cli.depth, cli.sharing)
    out = cli.out / name
    extra = method_args(cli.rank, cli.chunk, cli.depth) + ['--dataset', str(DATASET)]
    print('run.py:', json.dumps(dict(method='eqpa_v2', rank=cli.rank, chunk=cli.chunk, sharing=cli.sharing,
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
    check_config(out, cli.sharing)
    summary = read(out / 'summary.json')
    print('FINAL {} | test loss {:.6f} | test perplexity {:.6f}'.format(
        name, summary['final_test_loss'], summary['final_test_perplexity']), flush=True)


if __name__ == '__main__':
    main()
