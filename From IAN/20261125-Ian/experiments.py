#!/usr/bin/env python3
r"""Train and evaluate lm_head adapters for GPT-2 and Gemma 2 (Python 3.9+).

Place utility.py and lora_models.py alongside this script. Install the datasets
with dataset_install.py. Device selection defaults to CUDA when available, then
CPU. QPA/EQPA also need TorchQuantum.
Gemma 2 needs a Transformers release that supports it, such as 4.44.2.
Use --temperature for training-only QPA/EQPA probability perturbations (default:
0.0, which preserves the original probabilities). Evaluation uses unperturbed
probabilities. This is separate from generation
sampling temperature; its value is saved and restored with the run settings.
EQPA uses --sharing (default: 1.0, range: 0.0 to 1.0) for the fraction of
even/shared channels in each mapping layer. The remaining channels change sign
under index complementation. Only complementary representatives pass through
the mapper; chunks retain the original A/B ordering. At 0.0 the outputs are
O/-O; at 1.0 they are E/E; otherwise they are E+O/E-O. Quantum probability
conditions both learned components. For N qubits, the even branch takes N
inputs [q, b1*b2, ..., b_(N-1)*b_N], and the odd branch takes N inputs q * bits,
where q is the processed quantum probability and bits are signed index bits.
External inputs, hidden/output widths, and the quantum circuit are unchanged.
QPA retains its original dense mapper. Pure odd outputs are not mean-centered after cropping.
--sharing and --temperature are mutually exclusive. --temperature alone selects
EQPA's original dense mapper. Older runs without a sharing setting retain that
mapper when resumed or evaluated. Both options are restored from checkpoints.

Examples:
    python -u experiments.py --model gpt2 --adapter qpa --train wikitext-2-raw-v1 --smoke
    python -u experiments.py --model gemma2 --model-path /models/gemma-2-2b \
        --adapter eqpa --train-mode cpt --train openwebmath --eval gsm8k hellaswag winogrande arc-challenge
    python -u experiments.py --model gpt2 --adapter lora \
        --train magicoder-evol-instruct-110k --eval humaneval
    python -u experiments.py --train-mode cpt --train starcoder-python \
        --dataset ~/Desktop/datasets/starcoder-python-first-1000-rows
    python -u experiments.py --eval hellaswag gsm8k --run-dir runs/my_training_run
    python -u experiments.py --model gpt2 --eval hellaswag

The WikiText path keeps one padded sequence per row, includes EOS padding in
loss, and averages test batch losses. StarCoder-Python and OpenWebMath use
document windows with masked padding. Instruction datasets mask prompt and
padding tokens. If a non-WikiText dataset only has train, a deterministic
holdout is drawn before tokenization.

With --train and --eval, benchmarks run after each epoch. With --eval alone,
score the unmodified base model or each saved checkpoint from --run-dir.
Forgetting scores are also compared with the original base model. The local
evaluations approximate the paper's
protocols using the downloaded splits and the prompts in this file. HumanEval
runs its tests in Docker. Make the configured image available locally first
(e.g. docker pull python:3.9-slim). The evaluation uses this local image only.
Use --eval-limit for short checks. Smoke defaults to at most 10 examples per
benchmark and one generation per HumanEval problem.

Checkpoints are stored under <run>/checkpoints/. The default --train-mode ift
saves one checkpoint per epoch. --train-mode cpt runs one epoch and saves at
1.25%, 2.5%, 5%, 10%, 20%, 40%, 80%, and 100% of that epoch's input tokens.
Each CPT checkpoint is taken at the first optimizer update to reach its target,
and records both the target and the actual count. Smoke runs skip these saves.
Token counts exclude padding and include any repeated input tokens.
Use --learning-rate to select the peak LR for either schedule (default: 1e-5).
The default linear schedule decays from that rate to zero. --lr-schedule cosine
linearly warms up to that rate, then uses cosine decay to zero. --warmup-ratio
sets the fraction of planned optimizer updates used for cosine warmup, with
defaults of 0.03 (3%) for CPT and 0.10 (10%) for IFT. Set it to 0 to disable
warmup. Run metadata records the schedule, peak LR, warmup ratio, and warmup steps.
Use --resume <checkpoint> to restore the original run settings, optimizer, LR
schedule, RNGs, and position within the epoch. A completed run is finalized
without further updates. Older adapter exports use a matching training
checkpoint from their run directory when available.
Legacy pickle-based tokenizer IDs are migrated after checking the original
model, data, and training settings. New checkpoints use canonical tokenizer IDs.
The legacy GPT-2 QPA path is available through --qpa-file.
Ctrl+C saves checkpoint_interrupted_training.pt or checkpoint_interrupted_evaluation.pt.
Use --resume with that file to continue training or evaluation. The active
optimizer update, held-out batch, or benchmark generation batch finishes before saving.
Checkpoints additionally store materialized_lora['A'] and ['B']: the exact
factors used in the latest training forward, including its temperature noise.
Saving copies these tensors without rerunning the generator or sampling noise.
The original optimizer/hypernetwork state still records the completed update.
Evaluation loads the saved factors and runs only the classical LoRA head.
Older checkpoints without factors are materialized once for evaluation. If no
forward has run yet, the checkpoint records materialized_lora=None.
"""

# Block 1. Start timing before importing the machine learning dependencies.
import time

PROCESS_START = time.perf_counter()

import argparse
from contextlib import nullcontext
from functools import partial
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
from datetime import datetime, timezone
import pickle
import random
import re
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

from utility import (
    InterruptCheckpoint, capture_rng, copy_checkpoint, epoch_checkpoints, load_checkpoint,
    report_summary, restore_rng, safe_perplexity, save_torch, seed_rng, sha256, write_json,
)

# Define the local dataset names and default checkpoint locations.
WIKITEXT = 'wikitext-2-raw-v1'
TRAIN_DATASETS = (
    WIKITEXT, 'starcoder-python', 'openwebmath',
    'magicoder-evol-instruct-110k', 'metamathqa',
)
FORGETTING_TASKS = ('hellaswag', 'winogrande', 'arc-challenge')
BENCHMARKS = (*FORGETTING_TASKS, 'humaneval', 'gsm8k')
BASE_FOLDERS = {'gpt2': ('GPT2',), 'gemma2': ('Gemma2-2B',)}
ADAPTER_METHODS = {'lora': 'lora', 'qpa': 'qpa_lora', 'eqpa': 'eqpa_lora'}
COSINE_WARMUP_RATIOS = {'cpt': 0.03, 'ift': 0.10}
# Integers in basis points keep checkpoint names and token thresholds exact.
CPT_MILESTONES = (125, 250, 500, 1000, 2000, 4000, 8000, 10000)
# Permit the attached pre-materialization model source to resume after this update.
PRE_MATERIALIZATION_SOURCE_SHA256 = '2f240acaeafbf8720fc0b92540d1afbe69186b32bf43c3f418f9c40f976237f2'
# Also allow resuming files saved by the preceding materialized-adapter version.
PRE_FORWARD_SNAPSHOT_SOURCE_SHA256 = '13b489f099a057b1a1c6473214577a8330f5c42e54fcff1fb8032609154b2c87'
PRE_SHARING_SOURCE_SHA256 = 'b0f37c939de81cdbb8249ca3390b11b2a4682c20cecd2c188340aea447bcda20'

# Parse workload options and resolve the paths before allocating model memory.
def parse_args(description, argv=None):
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model',
                        help='Base model family (gpt2 or gemma2) or a local checkpoint directory.')
    parser.add_argument('--model-path', type=Path, help='Local checkpoint for the selected family.')
    parser.add_argument('--adapter', '--architecture', type=str.lower, choices=('lora', 'qpa', 'eqpa'),
                        help='Adapter method (default: qpa).')
    parser.add_argument('--qpa', action=argparse.BooleanOptionalAction, default=None,
                        help='Legacy aliases for --adapter qpa and --adapter lora.')
    parser.add_argument('--qpa-file', type=Path,
                        help='Use the original QPA source with GPT-2 for a legacy run or checkpoint.')
    parser.add_argument('--train', type=str.lower, choices=TRAIN_DATASETS,
                        help='Training dataset. With neither --train nor --eval, defaults to WikiText-2.')
    parser.add_argument('--train-mode', dest='training_mode', type=str.lower, choices=('ift', 'cpt'),
                        help='IFT saves per epoch (default). CPT makes one pass and saves at token milestones.')
    parser.add_argument('--eval', nargs='+', type=lambda name: name.lower().replace('_', '-'),
                        choices=(*BENCHMARKS, 'all'), default=[],
                        help='Benchmarks to score after each training epoch or in evaluation-only mode.')
    parser.add_argument('--run-dir', type=Path,
                        help='Evaluate each saved checkpoint from this trusted training run.')
    parser.add_argument('--datasets-dir', type=Path, default=Path.home() / 'Desktop' / 'datasets',
                        help='Parent of local DatasetDict directories created by dataset_install.py.')
    parser.add_argument('--dataset', type=Path, help='Override the local training DatasetDict path.')
    parser.add_argument('--eval-limit', type=int, help='Cap evaluation examples per benchmark.')
    parser.add_argument('--generation-tokens', type=int, default=2048, help='Maximum new tokens per completion.')
    parser.add_argument('--humaneval-samples', type=int, default=50, help='Samples per HumanEval problem.')
    parser.add_argument('--humaneval-image', default='python:3.9-slim',
                        help='Local Docker image with Python for isolated HumanEval scoring.')
    parser.add_argument('--output-dir', type=Path, help='Override the timestamped run directory.')
    parser.add_argument('--json-out', type=Path, help='Also write the final summary to this path.')
    parser.add_argument('--resume', type=Path,
                        help='Resume a trusted training or evaluation checkpoint using its original settings.')
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto',
                        help='Auto selects CUDA when available and CPU otherwise.')
    parser.add_argument('--gpu', default='0', help='One physical GPU index, exposed as cuda:0.')
    parser.add_argument('--epochs', type=int, help='Training epochs (default: 3 for IFT, 1 for CPT).')
    parser.add_argument('--train-batch-size', type=int, default=1)
    parser.add_argument('--eval-batch-size', type=int, default=2)
    parser.add_argument('--seq-length', type=int, default=512)
    parser.add_argument('--dropout', type=float, help='Adapter dropout (GPT-2: 0.05, Gemma 2: 0.0).')
    parser.add_argument('--learning-rate', type=float, default=1e-5,
                        help='Peak learning rate for linear or cosine decay (default: 1e-5).')
    parser.add_argument('--lr-schedule', choices=('linear', 'cosine'), default='linear',
                        help='Linear decay (default) or linear warmup followed by cosine decay.')
    parser.add_argument('--warmup-ratio', type=float,
                        help='Cosine warmup fraction in [0, 1]: CPT defaults to 0.03 (3%%), '
                             'IFT to 0.10 (10%%). Use 0 to disable warmup.')
    parser.add_argument('--rank', type=int, default=4)
    parser.add_argument('--qnn-depth', type=int, default=8, help='QPA/EQPA circuit depth.')
    perturbation = parser.add_mutually_exclusive_group()
    perturbation.add_argument('--temperature', type=float,
                              help='QPA/EQPA training-only probability perturbation (default: 0.0); selects the original dense EQPA mapper and excludes --sharing.')
    perturbation.add_argument('--sharing', type=float,
                              help='EQPA even/shared hidden-channel fraction in [0, 1] (default: 1.0); '
                                   'each branch has N inputs (even: q and adjacent bit products; '
                                   'odd: q times signed bits); excludes --temperature.')
    parser.add_argument('--chunk-size', type=int, help='Generated weights per chunk (GPT-2: 2048, Gemma 2: 8192).')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--fp32', action='store_true', default=None,
                        help='Use FP32 base weights and disable training autocast.')
    parser.add_argument('--smoke', action='store_true', help='Run only the specified warm-up and measured updates.')
    parser.add_argument('--warmup-steps', type=int, default=10, help='Timing warm-up updates (smoke only).')
    parser.add_argument('--measure-steps', type=int, default=100, help='Measured training updates (smoke only).')
    parser.add_argument('--eval-steps', type=int, default=10, help='Number of held-out batches (smoke only).')
    args = parser.parse_args(argv)
    requested_sharing = args.sharing
    temperature_requested = args.temperature is not None
    if args.temperature is None:
        args.temperature = 0.0
    args._sharing_restored = False
    restore_run_arguments(parser, args)

    legacy_adapter = None if args.qpa is None else ('qpa' if args.qpa else 'lora')
    if args.adapter and legacy_adapter and args.adapter != legacy_adapter:
        parser.error('--adapter and the legacy QPA flag disagree.')
    requested_adapter = args.adapter or legacy_adapter
    args.eval = list(BENCHMARKS) if 'all' in args.eval else list(dict.fromkeys(args.eval))
    args.eval_only = getattr(
        args, 'resuming_eval_only', args.train is None and bool(args.eval) and args.resume is None)
    args.checkpoints = []
    run_config = {}

    if args.run_dir:
        if not args.eval_only:
            parser.error('--run-dir requires --eval in evaluation-only mode.')
        args.run_dir = args.run_dir.expanduser().resolve()
        try:
            run_config = json.loads((args.run_dir / 'run_config.json').read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            parser.error(f'Cannot read run_config.json from --run-dir: {error}')
        if not isinstance(run_config, dict) or not isinstance(run_config.get('model'), str):
            parser.error('The run config must identify the saved base model.')
        saved_mode = run_config.get('training_mode', 'ift')
        if saved_mode not in ('ift', 'cpt'):
            parser.error('The run config must specify a valid training mode.')
        if args.training_mode not in (None, saved_mode):
            parser.error('--train-mode must match the saved run.')
        args.training_mode = saved_mode
        if saved_mode == 'cpt':
            directory = args.run_dir / 'checkpoints'
            for milestone in CPT_MILESTONES:
                path = directory / cpt_checkpoint_name(milestone)
                if path.is_file():
                    args.checkpoints.append((milestone, path))
        else:
            args.checkpoints = epoch_checkpoints(args.run_dir)
        if not args.checkpoints:
            parser.error(f'No {saved_mode.upper()} checkpoints found in {args.run_dir}.')
        methods = {method: adapter for adapter, method in ADAPTER_METHODS.items()}
        args.adapter = methods.get(run_config.get('adapter_method', 'qpa_lora'))
        if args.adapter is None or requested_adapter not in (None, args.adapter):
            parser.error('--adapter must match the saved run adapter.')
        args.train = run_config.get('train', WIKITEXT)
        for key in ('rank', 'qnn_depth', 'chunk_size', 'dropout'):
            if key in run_config:
                setattr(args, key, run_config[key])
        args.temperature = run_config.get('temperature', 0.0)
        args.sharing = run_config.get('sharing')
        args._sharing_restored = True
        source_file = run_config.get('source_file')
        if args.qpa_file is None and args.adapter == 'qpa' and source_file:
            if Path(source_file).name != 'lora_models.py':
                args.qpa_file = Path(source_file)
        if args.model is None:
            args.model = run_config.get('model_family', 'gpt2')
        if args.model_path is None and args.model.lower().replace('-', '') in BASE_FOLDERS:
            args.model_path = Path(run_config['model'])
    elif args.eval_only:
        if requested_adapter:
            parser.error('Use --run-dir to evaluate a trained adapter.')
        args.adapter = None
    else:
        args.train = args.train or WIKITEXT
        args.adapter = requested_adapter or 'qpa'

    if requested_sharing is not None and args.adapter != 'eqpa':
        parser.error('--sharing applies only to EQPA.')
    if args._sharing_restored:
        if requested_sharing is not None and requested_sharing != args.sharing:
            parser.error('--sharing must match the saved run; the mapper architecture cannot change on resume/evaluation.')
        if temperature_requested and args.sharing is not None:
            parser.error('--temperature cannot be used with a saved sharing mapper.')
    elif args.adapter == 'eqpa' and args.sharing is None and not temperature_requested:
        args.sharing = 1.0

    args.training_mode = args.training_mode or 'ift'
    if args.warmup_ratio is None:
        args.warmup_ratio = COSINE_WARMUP_RATIOS[args.training_mode]
    if args.training_mode == 'cpt':
        if not args.eval_only and args.epochs not in (None, 1):
            parser.error('--train-mode cpt requires one epoch.')
    if args.epochs is None:
        args.epochs = 1 if args.training_mode == 'cpt' else 3

    if args.seed is None:
        args.seed = run_config.get('seed', 2025)
    if args.fp32 is None:
        args.fp32 = run_config.get('fp32', False)
    args.run_config = run_config
    args.model = args.model or 'gpt2'
    family = args.model.lower().replace('-', '')
    if family in BASE_FOLDERS:
        args.model_family = family
        if args.model_path is None:
            root = Path.home() / 'Desktop' / 'LLM Models'
            candidates = [root / name for name in BASE_FOLDERS[family]]
            args.model_path = next((path for path in candidates if path.is_dir()), candidates[0])
    else:
        if args.model_path is not None:
            parser.error('Use a family name with --model-path.')
        args.model_path = Path(args.model)
        try:
            args.model_family = json.loads(
                (args.model_path.expanduser() / 'config.json').read_text())['model_type']
        except (OSError, ValueError, KeyError):
            parser.error('Use --model gpt2 or gemma2 with --model-path pointing to a local checkpoint.')
        if args.model_family not in BASE_FOLDERS:
            parser.error('Only GPT-2 and Gemma 2 checkpoints are supported.')

    args.model = str(args.model_path.expanduser().resolve())
    if run_config and args.model_family != run_config.get('model_family', 'gpt2'):
        parser.error('--model must match the base model family in the saved run.')
    args.datasets_dir = args.datasets_dir.expanduser().resolve()
    if args.eval_only:
        if args.dataset:
            parser.error('--dataset is a training override and requires --train when --eval is set.')
    else:
        dataset = (args.dataset or args.datasets_dir / args.train).expanduser().resolve()
        benchmark_paths = {(args.datasets_dir / name).resolve() for name in BENCHMARKS}
        if dataset.name in BENCHMARKS or dataset in benchmark_paths:
            parser.error(f'{dataset} is a benchmark dataset. Select it with --eval.')
        args.dataset = str(dataset)
    if args.dropout is None:
        args.dropout = 0.05 if args.model_family == 'gpt2' else 0.0
    if args.chunk_size is None:
        args.chunk_size = 2048 if args.model_family == 'gpt2' else 8192
    if args.qpa_file:
        if (args.model_family, args.adapter) != ('gpt2', 'qpa'):
            parser.error('--qpa-file requires --model gpt2 --adapter qpa.')
        args.qpa_file = args.qpa_file.expanduser().resolve()
        if not args.qpa_file.is_file():
            parser.error('Cannot find the source specified by --qpa-file.')
        if args.dropout != 0.05:
            parser.error('The legacy --qpa-file implementation fixes dropout at 0.05.')
        if args.temperature != 0.0:
            parser.error('Nonzero --temperature requires the new lora_models.py; omit --qpa-file.')

    positive = ('epochs', 'train_batch_size', 'eval_batch_size', 'rank', 'log_every',
                'warmup_steps', 'measure_steps', 'eval_steps', 'qnn_depth', 'chunk_size',
                'humaneval_samples', 'generation_tokens')
    if any(getattr(args, name) < 1 for name in positive) or (args.eval_limit is not None and args.eval_limit < 1):
        parser.error('Batch sizes, dimensions, limits, epochs and step counts must be positive.')
    if args.seq_length < 2:
        parser.error('--seq-length must be at least 2.')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('--learning-rate must be finite and positive.')
    if not math.isfinite(args.warmup_ratio) or not 0 <= args.warmup_ratio <= 1:
        parser.error('--warmup-ratio must be finite and in [0, 1].')
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error('--temperature must be finite and nonnegative.')
    if args.temperature != 0.0 and args.adapter not in ('qpa', 'eqpa'):
        parser.error('--temperature applies only to QPA and EQPA adapters.')
    if args.sharing is not None:
        if args.adapter != 'eqpa':
            parser.error('A saved sharing setting requires EQPA.')
        if not math.isfinite(args.sharing) or not 0.0 <= args.sharing <= 1.0:
            parser.error('--sharing must be finite and between 0.0 and 1.0.')
        if args.temperature != 0.0:
            parser.error('Sharing and nonzero temperature cannot be combined.')
    if not 0 <= args.dropout <= 1:
        parser.error('--dropout must be in [0, 1].')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32).')
    if args.device != 'cpu' and not args.gpu.isdigit():
        parser.error('--gpu must specify one non-negative physical GPU index.')
    if args.resume:
        args.resume = args.resume.expanduser().resolve()
        if not args.resume.is_file():
            parser.error('--resume checkpoint does not exist.')
    required_paths = [('Model checkpoint', Path(args.model))]
    if not args.eval_only:
        required_paths.append(('Training dataset', Path(args.dataset)))
    required_paths.extend((name, args.datasets_dir / name) for name in args.eval)
    for label, path in required_paths:
        if not path.is_dir():
            parser.error(f'{label} directory does not exist at {path}')

    if args.output_dir is None:
        if args.resume:
            parent = args.resume.parent
            args.output_dir = parent.parent if parent.name == 'checkpoints' else parent
        else:
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            if args.eval_only:
                root = args.run_dir / 'evaluations' if args.run_dir else Path('runs')
                args.output_dir = root / f'{args.model_family}_eval_{stamp}_{os.getpid()}'
            else:
                workload = 'smoke' if args.smoke else 'full'
                if args.training_mode == 'cpt':
                    workload = f'cpt_{workload}'
                settings = f'r{args.rank}'
                if args.adapter != 'lora':
                    settings = f'L{args.qnn_depth}_{settings}_n_mlp{args.chunk_size}'
                if args.adapter == 'eqpa' and args.sharing is not None:
                    settings += f'_sharing{args.sharing:g}'
                stem = f'{args.model_family}_{args.adapter}_{args.train}_{workload}_{settings}'
                args.output_dir = Path('runs') / f'{stem}_{stamp}_{os.getpid()}'
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and (not args.output_dir.is_dir() or
                                    (any(args.output_dir.iterdir()) and not args.resume)):
        parser.error('--output-dir must be empty for a new run. Use a new directory or --resume.')
    return args


def cpt_checkpoint_name(basis_points):
    return f'checkpoint_cpt_{basis_points / 100:06.2f}pct.pt'


def tokenization_fingerprint(tokenizer, transformers_version):
    """Hash canonical tokenizer files and preprocessing code across processes."""
    files = {}
    with TemporaryDirectory(prefix='qpa_tokenizer_') as directory:
        tokenizer.save_pretrained(directory)
        for path in sorted(Path(directory).rglob('*')):
            if not path.is_file():
                continue
            contents = path.read_bytes()
            if path.suffix == '.json':
                contents = json.dumps(json.loads(contents), sort_keys=True,
                                      ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            files[path.relative_to(directory).as_posix()] = hashlib.sha256(contents).hexdigest()
    settings = {name: getattr(tokenizer, name, None) for name in (
        'padding_side', 'truncation_side', 'model_max_length',
        'clean_up_tokenization_spaces', 'split_special_tokens',
        'add_prefix_space', 'add_bos_token', 'add_eos_token', 'legacy')}
    identity = dict(version=2, files=files, settings=settings,
                    tokenizer_class=type(tokenizer).__name__, transformers=transformers_version,
                    preprocessing=inspect.getsource(prepare_training_data))
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode('utf-8')).hexdigest()


RUN_ARGUMENTS = (
    'train', 'training_mode', 'epochs', 'train_batch_size', 'eval_batch_size',
    'seq_length', 'dropout', 'learning_rate', 'lr_schedule', 'warmup_ratio', 'rank', 'qnn_depth',
    'chunk_size', 'temperature', 'sharing', 'seed', 'fp32', 'datasets_dir', 'eval_limit', 'generation_tokens',
    'humaneval_samples', 'humaneval_image', 'log_every', 'device', 'gpu',
    'warmup_steps', 'measure_steps', 'eval_steps',
)


def restore_run_arguments(parser, args):
    """Read trusted checkpoints before resolving model and data paths."""
    args.resume_checkpoint = None
    if args.resume is None:
        return
    args.resume = args.resume.expanduser().resolve()
    if not args.resume.is_file():
        parser.error('--resume checkpoint does not exist.')
    if args.run_dir:
        parser.error('--run-dir selects evaluation. Use --resume alone to continue training.')

    import torch

    checkpoint = load_checkpoint(torch, args.resume)
    if 'resume_arguments' in checkpoint:
        output_dir, json_out = args.output_dir, args.json_out
        for name, value in checkpoint['resume_arguments'].items():
            setattr(args, name, value)
        # Earlier cosine runs used 3% warmup for both CPT and IFT.
        saved_ratio = checkpoint.get('signature', {}).get(
            'warmup_ratio', 0.03 if args.lr_schedule == 'cosine' else 0.0)
        args.warmup_ratio = checkpoint['resume_arguments'].get('warmup_ratio', saved_ratio)
        args.temperature = checkpoint['resume_arguments'].get('temperature', 0.0)
        args.sharing = checkpoint['resume_arguments'].get('sharing')
        args._sharing_restored = True
        args.model = args.model_family
        for name in ('model_path', 'qpa_file', 'run_dir', 'datasets_dir', 'dataset'):
            if getattr(args, name) is not None:
                setattr(args, name, Path(getattr(args, name)))
        args.qpa = None
        args.output_dir, args.json_out = output_dir, json_out
        args.resume_checkpoint = checkpoint if checkpoint.get('mode') != 'setup' else None
        args.resuming_eval_only = args.eval_only
        return
    parent = args.resume.parent
    run_dir = parent.parent if parent.name == 'checkpoints' else parent
    config_path = run_dir / 'run_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.is_file() else {}
    config.update(checkpoint.get('config', {}))
    if 'optimizer' not in checkpoint:
        # Older adapter exports can recover the exact optimizer state from their run.
        state_key = 'lora' if checkpoint.get('adapter_method') == 'lora' else 'hypernetwork'
        candidates = [run_dir / 'checkpoints' / 'checkpoint_latest.pt']
        candidates.extend(sorted(run_dir.glob('checkpoints/checkpoint_*.pt'), reverse=True))
        candidates.extend(sorted(run_dir.glob('checkpoint_*.pt'), reverse=True))
        for path in dict.fromkeys(candidates):
            if not path.is_file():
                continue
            candidate = load_checkpoint(torch, path)
            exported = checkpoint.get(state_key, {})
            saved = candidate.get(state_key, {})
            if (candidate.get('global_step') == checkpoint.get('global_step')
                    and exported.keys() == saved.keys() and exported
                    and all(torch.equal(exported[key], saved[key]) for key in exported)):
                checkpoint = candidate
                break
    required = ('signature', 'optimizer', 'scheduler', 'rng', 'global_step')
    missing = [key for key in required if key not in checkpoint]
    if missing:
        parser.error(f'This file lacks resume state {missing}. Use its run\'s matching training checkpoint.')
    config.update(checkpoint.get('config', {}))
    config.update(checkpoint['signature'])
    if 'model' not in config:
        parser.error('The checkpoint must identify its original base model.')

    original, _ = parser.parse_known_args(config.get('command', [])[1:])
    saved_arguments = {**vars(original), **config, **config.get('arguments', {})}
    saved_arguments['gpu'] = config.get('arguments', {}).get('gpu', original.gpu)
    saved_arguments.setdefault('training_mode', 'ift')
    for name in RUN_ARGUMENTS:
        value = saved_arguments.get(name)
        if value is not None:
            setattr(args, name, value)
    args.training_mode = saved_arguments.get('training_mode') or 'ift'
    args.lr_schedule = config.get('lr_schedule', 'linear')
    args.warmup_ratio = config.get(
        'warmup_ratio', 0.03 if args.lr_schedule == 'cosine' else 0.0)
    args.sharing = config.get('sharing', config.get('arguments', {}).get('sharing'))
    args._sharing_restored = True
    args.datasets_dir = Path(args.datasets_dir)
    args.dataset = Path(config['dataset'])
    args.model = config.get('model_family', 'gpt2')
    args.model_path = Path(config['model'])
    methods = {method: adapter for adapter, method in ADAPTER_METHODS.items()}
    args.adapter = methods[checkpoint.get('adapter_method', 'qpa_lora')]
    args.qpa = None
    args.qpa_file = None
    source_file = config.get('source_file')
    if args.adapter == 'qpa' and source_file and Path(source_file).name != 'lora_models.py':
        args.qpa_file = Path(source_file)
    args.eval = list(config.get('benchmark_order', []))
    args.smoke = checkpoint.get('mode') == 'smoke'
    args.resume_checkpoint = checkpoint

# Block 2. Reproduce the historical Transformers AdamW update used by the source.
def make_optimizer(torch, parameters, learning_rate):
    # Legacy AdamW adds epsilon before bias correction, unlike PyTorch AdamW.
    # Reference: transformers v4.20.1, src/transformers/optimization.py (AdamW).
    class SourceAdamW(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, dict(lr=learning_rate, betas=(0.9, 0.999),
                                          eps=1e-6, weight_decay=0.0))

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                beta1, beta2 = group['betas']
                for parameter in group['params']:
                    gradient = parameter.grad
                    if gradient is None:
                        continue
                    if gradient.is_sparse:
                        raise RuntimeError('SourceAdamW requires dense gradients.')
                    state = self.state[parameter]
                    if not state:
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(parameter)
                        state['exp_avg_sq'] = torch.zeros_like(parameter)
                    state['step'] += 1
                    mean, variance = state['exp_avg'], state['exp_avg_sq']
                    mean.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
                    variance.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
                    denominator = variance.sqrt().add_(group['eps'])
                    step_size = group['lr'] * math.sqrt(1.0 - beta2**state['step'])
                    step_size /= 1.0 - beta1**state['step']
                    parameter.addcdiv_(mean, denominator, value=-step_size)
                    if group['weight_decay']:
                        parameter.add_(parameter, alpha=-group['lr'] * group['weight_decay'])
            return loss

    return SourceAdamW(parameters)


# Block 3. Load the frozen backbone and attach the selected lm_head adapter.
def load_model(torch, args, device):
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    gemma = args.model_family == 'gemma2'
    training_dtype = torch.float16
    if gemma:
        from transformers import AutoTokenizer, Gemma2ForCausalLM

        if not args.fp32 and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
            raise ValueError('Gemma 2 requires a BF16-capable GPU for mixed precision. Use --fp32 otherwise.')
        training_dtype = torch.float32 if args.fp32 else torch.bfloat16
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        base = Gemma2ForCausalLM.from_pretrained(
            args.model, local_files_only=True, attn_implementation='eager',
            torch_dtype=torch.float32 if args.fp32 else training_dtype)
    else:
        tokenizer = GPT2Tokenizer.from_pretrained(args.model, local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        base = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=True)
        if (base.config.vocab_size, base.config.n_embd, base.config.n_layer) != (50257, 768, 12):
            raise ValueError('Use standard GPT-2: vocabulary 50257, hidden size 768, 12 layers.')
    if tokenizer.pad_token_id is None or args.train == WIKITEXT:
        tokenizer.pad_token = tokenizer.eos_token
    if not args.eval_only and args.seq_length > base.config.max_position_embeddings:
        raise ValueError(f'--seq-length exceeds the {base.config.max_position_embeddings}-token model context.')
    if any(task in args.eval for task in ('humaneval', 'gsm8k')):
        if args.generation_tokens >= base.config.max_position_embeddings:
            raise ValueError('--generation-tokens must leave room for the evaluation prompt.')

    if args.adapter is None:
        base.requires_grad_(False)
        base.to(device).eval()
        return base, base, tokenizer, None, training_dtype, None
    if device.type == 'cpu':
        base.config.use_cache = False

    alpha = 2 * args.rank
    constructor_args = dict(n_sub_hypernetwork=1, LoRA_rank=args.rank,
                            chunk_size=args.chunk_size, qnn_depth=args.qnn_depth)
    if args.qpa_file:
        spec = importlib.util.spec_from_file_location('qpa_training_source', args.qpa_file)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        if 'use_reentrant' in inspect.signature(source.checkpoint).parameters:
            source.checkpoint = partial(source.checkpoint, use_reentrant=True)
        model = source.QPA_LoRAGPT2(base, **constructor_args)
        model.requires_grad_(False)
        adapter = base.lm_head.grand_hypernetwork
        adapter.requires_grad_(True)
        model_source = args.qpa_file
    else:
        import lora_models

        if gemma:
            classes = dict(lora=lora_models.LoRAGemma2, qpa=lora_models.QPA_LoRAGemma2,
                           eqpa=lora_models.EQPA_LoRAGemma2)
        else:
            classes = dict(lora=lora_models.LoRAGPT2, qpa=lora_models.QPA_LoRAGPT2,
                           eqpa=lora_models.EQPA_LoRAGPT2)
        constructor = classes[args.adapter]
        if args.adapter == 'eqpa':
            constructor_args['sharing'] = args.sharing
        if args.adapter == 'lora':
            model = constructor(base, rank=args.rank, alpha=alpha, dropout=args.dropout)
        elif gemma:
            model = constructor(base, dropout=args.dropout, temperature=args.temperature, **constructor_args)
        else:
            model = constructor(base, temperature=args.temperature, **constructor_args)
            base.lm_head.dropout.p = args.dropout
        adapter = model.adapter
        model_source = Path(lora_models.__file__)
    model.to(device)
    return model, base, tokenizer, adapter, training_dtype, model_source


# Block 4. Split the training corpus and build labels for each training objective.
def load_training_splits(load_from_disk, args):
    data = load_from_disk(args.dataset)
    if not hasattr(data, 'keys') or 'train' not in data or not len(data['train']):
        raise ValueError('Training input must be a DatasetDict with a nonempty train split.')
    if args.train == WIKITEXT:
        if 'test' not in data or not len(data['test']):
            raise ValueError('WikiText requires a nonempty test split.')
        return data['train'], data['test'], 'test'
    for split in ('validation', 'test'):
        if split in data and len(data[split]):
            return data['train'], data[split], split
    if len(data['train']) < 2:
        raise ValueError('Need at least two rows to create a held-out split.')
    size = min(1024, max(1, math.ceil(0.01 * len(data['train']))))
    splits = data['train'].train_test_split(test_size=size, seed=args.seed)
    return splits['train'], splits['test'], 'train_holdout'


def prepare_training_data(dataset, tokenizer, args):
    seq_length = args.seq_length
    fingerprint = hashlib.sha256(pickle.dumps(
        (dataset._fingerprint, args.tokenization_id, args.train, args.model_family, seq_length)
    )).hexdigest()
    if args.train == WIKITEXT:
        def tokenize(examples):
            return tokenizer(examples['text'], padding='max_length', truncation=True,
                             max_length=seq_length)

        result = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names,
                             new_fingerprint=fingerprint)
        result.set_format(type='torch', columns=['input_ids', 'attention_mask'])
        return result

    from datasets import Features, Sequence, Value

    if args.train == 'starcoder-python':
        columns = ('content',)
    elif args.train == 'openwebmath':
        columns = ('text',)
    elif args.train == 'magicoder-evol-instruct-110k':
        columns = ('instruction', 'response')
    else:
        columns = ('query', 'response')
    if any(column not in dataset.column_names for column in columns):
        raise ValueError(f'{args.train} requires the columns {columns}.')
    bos = [tokenizer.bos_token_id] if args.model_family == 'gemma2' else []
    eos = tokenizer.eos_token_id

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def tokenize(examples):
        result = {'input_ids': [], 'labels': []}
        if len(columns) == 1:
            for document in examples[columns[0]]:
                if not document or not document.strip():
                    continue
                tokens = bos + encode(document) + [eos]
                for start in range(0, len(tokens) - 1, seq_length - 1):
                    window = tokens[start:start + seq_length]
                    result['input_ids'].append(window)
                    result['labels'].append(window)
        else:
            for instruction, response in zip(examples[columns[0]], examples[columns[1]]):
                if not instruction or not response or not response.strip():
                    continue
                prompt = bos + encode(f'Instruction:\n{instruction}\n\nResponse:\n')
                answer = (encode(response) + [eos])[:seq_length - 1]
                prompt = prompt[-(seq_length - len(answer)):]
                result['input_ids'].append(prompt + answer)
                result['labels'].append([-100] * len(prompt) + answer)
        return result

    features = Features({key: Sequence(Value('int32')) for key in ('input_ids', 'labels')})
    return dataset.map(tokenize, batched=True, batch_size=32,
                       remove_columns=dataset.column_names, features=features,
                       new_fingerprint=fingerprint)


def prepare_smoke_subset(dataset, tokenizer, args, target, shuffled=False):
    if shuffled:
        dataset = dataset.shuffle(seed=args.seed)
    raw_count = min(max(32, target), len(dataset))
    while True:
        prepared = prepare_training_data(dataset.select(range(raw_count)), tokenizer, args)
        if len(prepared) >= target or raw_count == len(dataset):
            if not len(prepared):
                raise ValueError(f'{args.train} has no usable examples after tokenization.')
            estimated_size = math.ceil(len(prepared) * len(dataset) / raw_count)
            return prepared.select(range(min(target, len(prepared)))), estimated_size
        raw_count = min(2 * raw_count, len(dataset))


def pad_training_batch(torch, pad_id, examples):
    width = max(len(row['input_ids']) for row in examples)
    inputs, masks, labels = [], [], []
    for row in examples:
        count = len(row['input_ids'])
        inputs.append(row['input_ids'] + [pad_id] * (width - count))
        masks.append([1] * count + [0] * (width - count))
        labels.append(row['labels'] + [-100] * (width - count))
    return {'input_ids': torch.tensor(inputs), 'attention_mask': torch.tensor(masks),
            'labels': torch.tensor(labels)}


# Block 5. Select labeled evaluation splits and score multiple-choice continuations.
BENCHMARK_SPLITS = {
    'hellaswag': 'validation', 'winogrande': 'validation', 'arc-challenge': 'test',
    'humaneval': 'test', 'gsm8k': 'test',
}
FEWSHOT = {'hellaswag': 0, 'winogrande': 5, 'arc-challenge': 3, 'gsm8k': 5}


def load_benchmarks(load_from_disk, args):
    tasks = {}
    for name in args.eval:
        data = load_from_disk(str(args.datasets_dir / name))
        split = BENCHMARK_SPLITS[name]
        if not hasattr(data, 'keys') or split not in data or not len(data[split]):
            raise ValueError(f'{name} needs a nonempty labeled {split} split.')
        evaluation = data[split]
        limit = args.eval_limit if args.eval_limit is not None else (10 if args.smoke else len(evaluation))
        evaluation = evaluation.select(range(min(limit, len(evaluation))))
        count = FEWSHOT.get(name, 0)
        demos = None
        if count:
            if 'train' not in data or len(data['train']) < count:
                raise ValueError(f'{name} needs {count} training examples for few-shot prompts.')
            demos = data['train']
        tasks[name] = (evaluation, demos)
    return tasks


def fewshot_rows(demos, count, seed, index):
    if demos is None:
        return []
    indices = random.Random(seed + index).sample(range(len(demos)), count)
    return [demos[i] for i in indices]


def hellaswag_text(text):
    text = text.strip().replace(' [title]', '. ')
    return ' '.join(re.sub(r'\[.*?\]', '', text).split())


def choice_pairs(task, row):
    if task == 'hellaswag':
        context = f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}"
        prompt = hellaswag_text(context)
        return [(prompt, ' ' + hellaswag_text(item)) for item in row['endings']], int(row['label'])
    if task == 'winogrande':
        left, right = row['sentence'].split('_', 1)
        candidates = [(left + row[key], right) for key in ('option1', 'option2')]
        return candidates, int(row['answer']) - 1
    choices = row['choices']
    prompt = f"Question: {row['question'].strip()}\nAnswer:"
    return [(prompt, ' ' + text.strip()) for text in choices['text']], choices['label'].index(row['answerKey'])


def continuation_tokens(tokenizer, prompt, answer, context_length):
    # Encode across the boundary so a leading space belongs to the answer token.
    bare = prompt.rstrip()
    prefix = tokenizer.encode(bare, verbose=False)
    combined = tokenizer.encode(prompt + answer, verbose=False)
    boundary = 0
    while boundary < min(len(prefix), len(combined)) and prefix[boundary] == combined[boundary]:
        boundary += 1
    continuation = combined[boundary:]
    if not continuation or len(continuation) >= context_length:
        raise ValueError('An answer continuation cannot be scored within the model context.')
    if not boundary:
        combined = [tokenizer.eos_token_id] + combined
    inputs = combined[-context_length:]
    return inputs, len(continuation)


def score_choices(torch, model, tokenizer, examples, context_length):
    encoded = [continuation_tokens(tokenizer, prompt, answer, context_length)
               for prompt, answer in examples]
    width = max(len(tokens) for tokens, _ in encoded)
    device = next(model.parameters()).device
    ids = torch.tensor([tokens + [tokenizer.pad_token_id] * (width - len(tokens))
                        for tokens, _ in encoded], device=device)
    mask = torch.tensor([[1] * len(tokens) + [0] * (width - len(tokens))
                         for tokens, _ in encoded], device=device)
    # Score all options in one forward so randomized QPA factors are shared.
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    raw, normalized = [], []
    for i, (tokens, count) in enumerate(encoded):
        end = len(tokens)
        value = -torch.nn.functional.cross_entropy(
            logits[i, end - count - 1:end - 1].float(), ids[i, end - count:end], reduction='sum').item()
        raw.append(value)
        normalized.append(value / count)
    if not all(math.isfinite(value) for value in raw):
        raise RuntimeError('Non-finite multiple-choice score.')
    return max(range(len(raw)), key=raw.__getitem__), max(range(len(raw)), key=normalized.__getitem__)


def evaluate_choices(torch, model, tokenizer, task, rows, demos, seed, progress=None):
    progress = progress if progress is not None else {}
    progress.setdefault('raw_correct', 0)
    progress.setdefault('normalized_correct', 0)
    for index, row in enumerate(rows, start=progress.get('completed', 0)):
        examples, gold = choice_pairs(task, row)
        demonstrations = []
        for demo in fewshot_rows(demos, FEWSHOT[task], seed, index):
            candidates, expected = choice_pairs(task, demo)
            demonstrations.append(''.join(candidates[expected]))
        prefix = '\n\n'.join(demonstrations) + '\n\n' if demonstrations else ''
        examples = [(prefix + context, continuation) for context, continuation in examples]
        prediction, normalized = score_choices(
            torch, model, tokenizer, examples, model.config.max_position_embeddings)
        progress['raw_correct'] += prediction == gold
        progress['normalized_correct'] += normalized == gold
    return dict(accuracy=progress['normalized_correct'] / len(rows),
                accuracy_raw=progress['raw_correct'] / len(rows),
                correct=progress['normalized_correct'], examples=len(rows), fewshot=FEWSHOT[task],
                split=BENCHMARK_SPLITS[task], scoring='mean_continuation_token_log_probability')


# Block 6. Generate and score GSM8K answers and HumanEval Python completions.
def generate_completions(torch, model, tokenizer, context, max_tokens, count=1, sampling=False):
    width = model.config.max_position_embeddings - max_tokens
    ids = tokenizer.encode(context, verbose=False)[-width:]
    inputs = torch.tensor([ids], device=next(model.parameters()).device)
    config = dict(
        max_new_tokens=max_tokens, do_sample=sampling, num_return_sequences=count,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id, use_cache=True)
    if sampling:
        config.update(temperature=0.2, top_p=0.95)
    output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                            **config)
    return tokenizer.batch_decode(output[:, len(ids):].cpu(), skip_special_tokens=True)


GSM8K_NUMBER = re.compile(r'#### (-?[0-9.,]+)')


def gsm8k_answer(text):
    match = GSM8K_NUMBER.search(text)
    return match.group(1).replace(',', '').rstrip('.') if match else None


def evaluate_gsm8k(torch, model, tokenizer, rows, demos, args, progress=None):
    progress = progress if progress is not None else {}
    progress.setdefault('correct', 0)
    for index, row in enumerate(rows, start=progress.get('completed', 0)):
        prefix = ''.join(f"Question: {demo['question']}\nAnswer: {demo['answer']}\n\n"
                         for demo in fewshot_rows(demos, FEWSHOT['gsm8k'], args.seed, index))
        prompt = prefix + f"Question: {row['question']}\nAnswer:"
        completion, = generate_completions(torch, model, tokenizer, prompt, args.generation_tokens)
        candidate = gsm8k_answer(re.split(r'Question:|</s>|<\|im_end\|>', completion, maxsplit=1)[0])
        expected = gsm8k_answer(row['answer'])
        if expected is None:
            raise ValueError('A GSM8K label is missing its #### answer delimiter.')
        progress['correct'] += candidate == expected
    return dict(accuracy=progress['correct'] / len(rows),
                exact_match_strict=progress['correct'] / len(rows),
                correct=progress['correct'], examples=len(rows), split='test', fewshot=FEWSHOT['gsm8k'],
                decoding='greedy', max_new_tokens=args.generation_tokens)


# Launch generated code only in the local Docker image, with no mounts or network.
HUMANEVAL_RUNNER = r"""
import json
import subprocess
import sys

results = []
for code in json.load(sys.stdin):
    try:
        source = 'exec(compile(' + repr(code) + ', "<candidate>", "exec"), {"__name__": "__main__"})\n'
        source += 'raise SystemExit(77)'
        proc = subprocess.run([sys.executable, '-I', '-c', source], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        results.append(proc.returncode == 77)
    except subprocess.TimeoutExpired:
        results.append(False)
print(json.dumps(results), flush=True)
"""


def require_humaneval_runner(image):
    if image.startswith('-') or not shutil.which('docker'):
        raise RuntimeError('HumanEval requires Docker and a valid local Python image.')
    try:
        subprocess.run(['docker', 'image', 'inspect', image], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True, timeout=15)
    except (subprocess.SubprocessError, OSError) as error:
        raise RuntimeError(f'Cannot access the local HumanEval image {image!r}.') from error


def run_humaneval_tests(image, programs):
    name = f'adapter-humaneval-{uuid.uuid4().hex}'
    command = ['docker', 'run', '--rm', '--pull=never', '--name', name, '-i',
               '--network=none', '--read-only', '--memory=256m', '--cpus=1', '--pids-limit=32',
               '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
               '--entrypoint', 'python', image, '-I', '-c', HUMANEVAL_RUNNER]
    try:
        result = subprocess.run(command, input=json.dumps(programs), capture_output=True,
                                text=True, check=True, timeout=20 + 4 * len(programs),
                                start_new_session=True)
    except subprocess.TimeoutExpired as error:
        subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=10, check=False)
        raise RuntimeError('The HumanEval test container timed out.') from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f'HumanEval container failed: {error.stderr.strip()}') from error
    outcomes = json.loads(result.stdout)
    if len(outcomes) != len(programs) or any(type(value) is not bool for value in outcomes):
        raise RuntimeError('Invalid results from the HumanEval test container.')
    return outcomes


def evaluate_humaneval(torch, model, tokenizer, rows, args, progress=None):
    count = 1 if args.smoke else args.humaneval_samples
    progress = progress if progress is not None else {}
    progress.setdefault('passed', 0)
    stop = re.compile(r'\n(?:class |def |#|@|if __name__|print\()|\x60\x60\x60|<\|endoftext\|>')
    for row in rows:
        samples = progress.setdefault('samples', [])
        for offset in range(len(samples), count, args.eval_batch_size):
            samples.extend(generate_completions(
                torch, model, tokenizer, row['prompt'], args.generation_tokens,
                count=min(args.eval_batch_size, count - offset), sampling=True))
            if hasattr(args, 'interruption'):
                import numpy as np

                progress['rng'] = capture_rng(torch, np, args.device == 'cuda')
                args.interruption.check()
        programs = [row['prompt'] + stop.split(sample, maxsplit=1)[0] + '\n\n' +
                    row['test'] + f"\ncheck({row['entry_point']})\n" for sample in samples]
        progress['passed'] += sum(run_humaneval_tests(args.humaneval_image, programs))
        progress.pop('samples')
    return {'pass@1': progress['passed'] / (len(rows) * count),
            'passed_completions': progress['passed'],
            'examples': len(rows), 'samples_per_problem': count, 'split': 'test', 'fewshot': 0,
            'temperature': 0.2, 'top_p': 0.95, 'max_new_tokens': args.generation_tokens}

# Block 7. Keep additional evaluation RNGs separate from the original training stream.
def evaluate_benchmarks(torch, np, base, tokenizer, tasks, args, baseline=False, progress=None):
    if baseline:
        return {}
    from lora_models import classical_lora_evaluation

    if args.adapter is not None and not hasattr(base.lm_head, 'original_layer'):
        raise RuntimeError('Benchmark evaluation requires the selected adapter on model.lm_head.')
    interruption = getattr(args, 'interruption', None)
    check_interrupt = interruption.check if interruption is not None else lambda: None

    class ProgressRows:
        def __init__(self, rows, task, task_state):
            self.rows = rows
            self.task = task
            self.task_state = task_state

        def __len__(self):
            return len(self.rows)

        def __iter__(self):
            total = len(self.rows)
            for index in range(self.task_state.get('completed', 0), total):
                check_interrupt()
                yield self.rows[index]
                completed = index + 1
                self.task_state.update(completed=completed, rng=capture_rng(torch, np, use_cuda))
                # Report every 10 evaluated examples independently of training logging.
                if completed % 10 == 0 or completed == total:
                    print(f"{self.task} | {completed}/{total}", flush=True)
                check_interrupt()

    use_cuda = args.device == 'cuda'
    state = capture_rng(torch, np, use_cuda)
    progress = progress if progress is not None else {}
    results = progress.setdefault('results', {})

    try:
        base.eval()
        with classical_lora_evaluation(base), torch.no_grad():
            for task, (rows, demos) in tasks.items():
                if task in results:
                    continue
                task_state = progress.setdefault('tasks', {}).setdefault(task, {})
                if 'rng' in task_state:
                    restore_rng(torch, np, task_state['rng'], use_cuda)
                else:
                    seed_rng(torch, np, args.seed, use_cuda)
                    task_state['rng'] = capture_rng(torch, np, use_cuda)
                started = time.perf_counter()
                print(f"Evaluating {task} ({len(rows)} examples) ...", flush=True)
                print(f"{task} | {task_state.get('completed', 0)}/{len(rows)}", flush=True)
                progress_rows = ProgressRows(rows, task, task_state)

                if task == 'gsm8k':
                    metrics = evaluate_gsm8k(
                        torch, base, tokenizer, progress_rows, demos, args, progress=task_state
                    )
                elif task == 'humaneval':
                    metrics = evaluate_humaneval(
                        torch, base, tokenizer, progress_rows, args, progress=task_state
                    )
                else:
                    metrics = evaluate_choices(
                        torch, base, tokenizer, task, progress_rows, demos, args.seed, progress=task_state
                    )

                results[task] = dict(metrics, seconds=task_state.get('seconds', 0.0) +
                                    time.perf_counter() - started)
                score = metrics.get('pass@1', metrics.get('accuracy'))
                print(f"{task} | {score:.6f}", flush=True)
    except KeyboardInterrupt:
        task_state['seconds'] = task_state.get('seconds', 0.0) + time.perf_counter() - started
        raise
    finally:
        restore_rng(torch, np, state, use_cuda)

    return results


def forgetting_metrics(benchmarks, baseline):
    selected = {task: scores['accuracy'] for task, scores in benchmarks.items() if task in baseline}
    if not selected:
        return {}
    delta = {task: baseline[task]['accuracy'] - accuracy for task, accuracy in selected.items()}
    return dict(selected_tasks=list(selected), mean_accuracy=statistics.mean(selected.values()),
                accuracy_drop=delta, mean_accuracy_drop=statistics.mean(delta.values()))


# Block 8. Evaluate the base model or replay saved adapter checkpoints.
def evaluate_saved_run(torch, np, base, tokenizer, adapter, tasks, args, model_source=None):
    from lora_models import load_materialized_lora, materialize_lora

    resumed = args.resume_checkpoint or {}
    progress = resumed.get('evaluation_state', {})
    signature = dict(
        model=args.model, adapter=args.adapter,
        source_sha256=sha256(model_source) if model_source else None,
        benchmarks={name: dict(rows=len(rows), fingerprint=rows._fingerprint,
                               fewshot_fingerprint=demos._fingerprint if demos is not None else None)
                    for name, (rows, demos) in tasks.items()},
        checkpoints=[(point, str(path)) for point, path in args.checkpoints])
    if args.adapter == 'eqpa':
        signature['sharing'] = args.sharing
    saved_signature = dict(resumed.get('evaluation_signature', signature))
    if 'sharing' in signature:
        saved_signature.setdefault('sharing', None)
    if (not args.qpa_file
            and saved_signature.get('source_sha256') in (
                PRE_MATERIALIZATION_SOURCE_SHA256, PRE_FORWARD_SNAPSHOT_SOURCE_SHA256,
                PRE_SHARING_SOURCE_SHA256)):
        saved_signature['source_sha256'] = signature['source_sha256']
    if saved_signature != signature:
        raise ValueError('Evaluation checkpoints, model source, or datasets differ from the saved run.')
    args.interruption.phase = 'evaluation'
    active_checkpoint = None
    source_head = base.lm_head
    state_key = 'lora' if args.adapter == 'lora' else 'hypernetwork'

    def evaluation_checkpoint_state():
        value = dict(format_version=2, mode='eval', evaluation_state=progress,
                     evaluation_signature=signature)
        if active_checkpoint is not None:
            value.update(evaluation_adapter_checkpoint=active_checkpoint,
                         materialized_lora=materialize_lora(source_head, allow_generate=False))
            value[state_key] = adapter.state_dict()
        return value

    args.interruption.state = evaluation_checkpoint_state
    args.interruption.check()
    result = dict(status='COMPLETE', mode='eval', model=args.model_family, model_path=args.model,
                  device=args.device, evaluation_precision=str(base.dtype).replace('torch.', ''),
                  eval=args.eval, output_dir=str(args.output_dir))
    if args.adapter == 'eqpa':
        result['sharing'] = args.sharing
    if not args.run_dir:
        result['benchmarks'] = evaluate_benchmarks(
            torch, np, base, tokenizer, tasks, args, progress=progress.setdefault('benchmarks', {}))
        return result

    adapter_method = ADAPTER_METHODS[args.adapter]
    baseline = {}
    if any(task in FORGETTING_TASKS for task in tasks):
        baseline = evaluate_benchmarks(torch, np, base, tokenizer, tasks, args, baseline=True)
        write_json(args.output_dir / 'benchmark_baseline.json', baseline)

    cpt = args.training_mode == 'cpt'
    metrics_path = args.output_dir / ('checkpoint_metrics.json' if cpt else 'epoch_metrics.json')
    history = progress.setdefault('history', [])
    for checkpoint_index, (point, path) in enumerate(args.checkpoints):
        if checkpoint_index < len(history):
            continue
        checkpoint = load_checkpoint(torch, path)
        epoch = 1 if cpt else point
        completed_epochs = int(point == CPT_MILESTONES[-1]) if cpt else epoch
        if (checkpoint.get('format_version') not in (1, 2) or checkpoint.get('mode') != 'full'
                or checkpoint.get('completed_epochs') != completed_epochs
                or checkpoint.get('adapter_method', 'qpa_lora') != adapter_method
                or (cpt and checkpoint.get('cpt_basis_points') != point)
                or state_key not in checkpoint):
            raise ValueError(f'Incompatible {args.adapter} checkpoint: {path}')
        saved = checkpoint['signature']
        if saved.get('training_mode', 'ift') != args.training_mode:
            raise ValueError(f'{path} disagrees with run_config.json about training_mode.')
        for key in ('model', 'model_family', 'rank', 'qnn_depth', 'chunk_size', 'sharing', 'source_sha256'):
            if key in saved and key in args.run_config and saved[key] != args.run_config[key]:
                raise ValueError(f'{path} disagrees with run_config.json about {key}.')
        row = dict(epoch=epoch, global_step=checkpoint.get('global_step'), checkpoint=str(path),
                   training_tokens_seen=checkpoint.get('training_tokens_seen'))
        label = f'epoch {epoch}'
        if cpt:
            row.update(target_token_percent=point / 100,
                       target_training_tokens=checkpoint['target_training_tokens'])
            label = f'{point / 100:g}% of training tokens ({row["training_tokens_seen"]:,} processed)'
        adapter.load_state_dict(checkpoint[state_key])
        factors = checkpoint.get('materialized_lora')
        if resumed.get('evaluation_adapter_checkpoint') == str(path):
            factors = resumed.get('materialized_lora', factors)
        load_materialized_lora(source_head, factors)
        active_checkpoint = str(path)
        del checkpoint
        print(f'Evaluating checkpoint for {label}: {path.name}', flush=True)
        progress['current_checkpoint'] = str(path)
        args.interruption.check()
        benchmarks = evaluate_benchmarks(
            torch, np, base, tokenizer, tasks, args, progress=progress.setdefault('benchmarks', {}))
        history.append(dict(row, benchmarks=benchmarks, forgetting=forgetting_metrics(benchmarks, baseline)))
        progress.pop('benchmarks', None)
        write_json(metrics_path, history)
        args.interruption.check()
    return dict(result, run_dir=str(args.run_dir), adapter_method=adapter_method,
                training_mode=args.training_mode, benchmark_baseline=baseline, history=history)


# Verify that the restored run still uses the original model, data, and schedule.
def check_resume(checkpoint, signature, args, adapter_method):
    version = checkpoint.get('format_version')
    if version not in (1, 2) or checkpoint.get('mode') not in ('full', 'smoke'):
        raise ValueError('Expected a CPT/IFT checkpoint with training state.')
    if checkpoint.get('adapter_method', 'qpa_lora') != adapter_method:
        raise ValueError(f"Checkpoint adapter is {checkpoint.get('adapter_method', 'qpa_lora')}.")
    saved = {'lr_schedule': 'linear', 'lr_warmup_steps': 0, 'training_mode': 'ift',
             **checkpoint['signature']}
    saved.setdefault('warmup_ratio', 0.03 if saved['lr_schedule'] == 'cosine' else 0.0)
    if 'temperature' in signature:
        saved.setdefault('temperature', 0.0)
    if 'sharing' in signature:
        saved.setdefault('sharing', None)
    current = dict(signature)
    if (not args.qpa_file and (
            ('materialized_lora' not in checkpoint
             and saved.get('source_sha256') == PRE_MATERIALIZATION_SOURCE_SHA256)
            or saved.get('source_sha256') == PRE_FORWARD_SNAPSHOT_SOURCE_SHA256
            or (saved.get('source_sha256') == PRE_SHARING_SOURCE_SHA256
                and saved.get('sharing') is None and current.get('sharing') is None))):
        saved['source_sha256'] = current.get('source_sha256')
        print('Migrating a supported model-source update; all other resume checks remain active.',
              flush=True)
    if saved.get('tokenization_id_version', 1) == 1:
        # Legacy IDs hash a pickled Python tokenizer, which can change between
        # processes. Its original contents cannot be recovered from that hash.
        saved.pop('tokenization_id', None)
        saved.pop('tokenization_id_version', None)
        current.pop('tokenization_id', None)
        current.pop('tokenization_id_version', None)
        print('Resuming legacy checkpoint with model, data, and training-setting checks. '
              'New checkpoints will use a stable tokenizer fingerprint.', flush=True)
    if version == 1:
        if args.device == 'cpu':
            raise ValueError('Legacy CUDA checkpoints must resume on CUDA.')
        if args.model_family != 'gpt2' or args.train != WIKITEXT:
            raise ValueError('Legacy checkpoints require the GPT-2 WikiText training path.')
        if args.adapter == 'qpa' and not args.qpa_file:
            raise ValueError('Pass --qpa-file with the original source used by this legacy checkpoint.')
        parent = args.resume.parent
        original_config = (parent.parent if parent.name == 'checkpoints' else parent) / 'run_config.json'
        if original_config.is_file():
            dropout = json.loads(original_config.read_text()).get('dropout', 0.05)
        else:
            dropout = 0.05
        if args.dropout != dropout:
            raise ValueError(f'Legacy checkpoint requires --dropout {dropout}.')
        changed = [key for key, value in saved.items() if current.get(key) != value]
    else:
        changed = [key for key in sorted(set(saved) | set(current))
                   if saved.get(key) != current.get(key)]
    if changed:
        raise ValueError(f'The saved run no longer matches its model, data, or environment: {changed}.')


# Block 9. Initialize the selected device, then dispatch evaluation or training.
def main(argv=None):
    args = parse_args(__doc__, argv)
    import torch

    with InterruptCheckpoint(torch, args) as interruption:
        interruption.arguments['warmup_ratio'] = args.warmup_ratio
        interruption.arguments['temperature'] = args.temperature
        interruption.arguments['sharing'] = args.sharing
        args.interruption = interruption
        try:
            result = run(args)
            interruption.check()
            return result
        except KeyboardInterrupt:
            interruption.save()
            raise SystemExit(130)


def run(args):
    if args.device != 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    import numpy as np
    import torch
    from lora_models import classical_lora_evaluation, load_materialized_lora, materialize_lora
    from datasets import load_from_disk
    from importlib.metadata import PackageNotFoundError, version

    cuda_available = args.device != 'cpu' and torch.cuda.is_available()
    if args.device == 'cuda' and not cuda_available:
        raise RuntimeError('CUDA is unavailable. Use --device auto or --device cpu.')
    if args.device == 'auto' and not cuda_available:
        print('CUDA is unavailable. Running on CPU.', flush=True)
    args.device = 'cuda' if cuda_available else 'cpu'
    use_cuda = args.device == 'cuda'
    device = torch.device('cuda:0' if use_cuda else 'cpu')
    if use_cuda:
        torch.cuda.set_device(device)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    seed_rng(torch, np, args.seed, use_cuda)
    if 'humaneval' in args.eval:
        require_humaneval_runner(args.humaneval_image)
    tasks = load_benchmarks(load_from_disk, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    versions = {'python': sys.version.split()[0], 'cuda_runtime': torch.version.cuda}
    packages = ('torch', 'transformers', 'datasets', 'numpy')
    if args.adapter in ('qpa', 'eqpa'):
        packages += ('torchquantum',)
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = 'unknown/editable'

    model, base, tokenizer, adapter, autocast_dtype, model_source = load_model(torch, args, device)
    args.interruption.check()
    if args.eval_only:
        result = evaluate_saved_run(torch, np, base, tokenizer, adapter, tasks, args, model_source)
        result.update(versions=versions, seed=args.seed, elapsed_seconds=time.perf_counter() - PROCESS_START)
        return report_summary(args, result)

    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    alpha = 2 * args.rank
    quantum = args.adapter != 'lora'
    adapter_method = ADAPTER_METHODS[args.adapter]
    adapter_state_key = 'hypernetwork' if quantum else 'lora'
    health_name = 'quantum' if quantum else 'lora'
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    n_trainable = sum(parameter.numel() for parameter in parameters)
    health_parameters = parameters
    if quantum:
        health_parameters = [parameter for net in adapter for parameter in net.QuantumNN.parameters()]
        if not health_parameters:
            raise ValueError('No trainable quantum parameters found.')
        if (args.model_family, args.adapter, args.rank, args.chunk_size, args.qnn_depth) == (
                'gpt2', 'qpa', 4, 2048, 8) and n_trainable != 106264:
            raise ValueError(f'Expected 106264 GPT-2 QPA parameters, found {n_trainable}.')

    # Block 10. Keep the original WikiText loaders and build the other corpus loaders.
    raw_train, raw_test, heldout_split = load_training_splits(load_from_disk, args)
    # Canonical tokenizer files keep cache identities stable across processes.
    args.tokenization_id = tokenization_fingerprint(tokenizer, versions['transformers'])
    wikitext = args.train == WIKITEXT
    train_rows = (args.warmup_steps + args.measure_steps) * args.train_batch_size
    test_rows = args.eval_steps * args.eval_batch_size
    if wikitext:
        full_train_rows, full_test_rows = len(raw_train), len(raw_test)
        train_data, test_data = raw_train, raw_test
        if args.smoke:
            if train_rows > full_train_rows or test_rows > full_test_rows:
                raise ValueError('Requested smoke-test subsets exceed the WikiText dataset size.')
            train_data = raw_train.shuffle(seed=args.seed).select(range(train_rows))
            test_data = raw_test.select(range(test_rows))
        train_data = prepare_training_data(train_data, tokenizer, args)
        test_data = prepare_training_data(test_data, tokenizer, args)
    elif args.smoke:
        train_data, full_train_rows = prepare_smoke_subset(
            raw_train, tokenizer, args, train_rows, shuffled=True)
        test_data, full_test_rows = prepare_smoke_subset(raw_test, tokenizer, args, test_rows)
        if len(train_data) < train_rows:
            raise ValueError('Requested smoke updates exceed the available training sequences.')
    else:
        train_data = prepare_training_data(raw_train, tokenizer, args)
        test_data = prepare_training_data(raw_test, tokenizer, args)
        full_train_rows, full_test_rows = len(train_data), len(test_data)
        if min(full_train_rows, full_test_rows) == 0:
            raise ValueError('Training and held-out data must both have usable tokenized examples.')
    full_train_batches = math.ceil(full_train_rows / args.train_batch_size)
    full_test_batches = math.ceil(full_test_rows / args.eval_batch_size)
    cpt_targets = {}
    if args.training_mode == 'cpt' and not args.smoke:
        if wikitext:
            token_data = train_data.select_columns(['attention_mask']).with_format(None)
            epoch_tokens = sum(sum(mask) for batch in token_data.iter(batch_size=1024)
                               for mask in batch['attention_mask'])
        else:
            from pyarrow.compute import list_value_length, sum as arrow_sum

            # Count Arrow list lengths without decoding the corpus into Python token IDs.
            token_data = train_data.select_columns(['input_ids']).with_format('arrow')
            epoch_tokens = sum(arrow_sum(list_value_length(batch['input_ids'])).as_py()
                               for batch in token_data.iter(batch_size=16384))
        if epoch_tokens <= 0:
            raise ValueError('CPT needs a nonempty training split after tokenization.')
        cpt_targets = {point: (epoch_tokens * point + 9999) // 10000 for point in CPT_MILESTONES}
    collate = None if wikitext else partial(pad_training_batch, torch, tokenizer.pad_token_id)
    train_loader = DataLoader(train_data, batch_size=args.train_batch_size,
                              shuffle=not args.smoke, num_workers=0, collate_fn=collate)
    test_loader = DataLoader(test_data, batch_size=args.eval_batch_size,
                             shuffle=False, num_workers=0, collate_fn=collate)

    # Block 11. Set the optimizer and selected LR schedule and record run identity.
    optimizer = make_optimizer(torch, parameters, args.learning_rate)
    total_steps = full_train_batches * args.epochs
    lr_warmup_steps = 0
    if args.lr_schedule == 'cosine':
        lr_warmup_steps = max(1, round(args.warmup_ratio * total_steps)) if args.warmup_ratio else 0
        peak_step = max(0, lr_warmup_steps - 1)

        def lr_multiplier(step):
            # LambdaLR step 0 supplies the LR for optimizer update 1.
            if step < peak_step:
                return (step + 1) / lr_warmup_steps
            progress = min(1.0, (step - peak_step) / (total_steps - peak_step))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    if args.smoke and len(train_loader) > total_steps:
        raise ValueError('Smoke workload exceeds the full-run LR schedule.')
    task_data = {name: dict(rows=len(rows), fingerprint=rows._fingerprint,
                           fewshot_fingerprint=demos._fingerprint if demos is not None else None)
                 for name, (rows, demos) in tasks.items()}
    signature = {name: getattr(args, name) for name in (
        'epochs', 'train_batch_size', 'eval_batch_size', 'seq_length', 'learning_rate',
        'rank', 'seed', 'fp32', 'model', 'dataset', 'model_family', 'train', 'dropout', 'training_mode')}
    signature.update(lr_schedule=args.lr_schedule, lr_warmup_steps=lr_warmup_steps,
                     warmup_ratio=args.warmup_ratio if args.lr_schedule == 'cosine' else 0.0,
                     versions=versions, source_sha256=sha256(model_source),
                     tokenization_id=args.tokenization_id, tokenization_id_version=2,
                     train_rows=full_train_rows, test_rows=full_test_rows, heldout_split=heldout_split,
                     train_fingerprint=raw_train._fingerprint, test_fingerprint=raw_test._fingerprint,
                     benchmarks=task_data, benchmark_order=args.eval,
                     generation_tokens=args.generation_tokens if tasks.keys() & {'gsm8k', 'humaneval'} else None,
                     humaneval_samples=args.humaneval_samples if 'humaneval' in tasks else None,
                     humaneval_image=args.humaneval_image if 'humaneval' in tasks else None)
    if quantum:
        signature.update(qnn_depth=args.qnn_depth, chunk_size=args.chunk_size,
                         temperature=args.temperature)
    if args.adapter == 'eqpa':
        signature['sharing'] = args.sharing
    if not use_cuda:
        signature['device'] = 'cpu'
    training_precision = 'fp32'
    if use_cuda and not args.fp32:
        training_precision = str(autocast_dtype).replace('torch.', '') + '_autocast_no_scaler'
    elif not use_cuda and base.dtype == torch.bfloat16:
        training_precision = 'bf16_backbone_fp32_adapter_parameters'
    config = dict(signature, mode='smoke' if args.smoke else 'full', adapter_method=adapter_method,
                  alpha=alpha, target_module='lm_head', trainable_parameters=n_trainable,
                  total_scheduler_steps=total_steps, optimizer='legacy_transformers_AdamW',
                  adamw_epsilon=1e-6, weight_decay=0.0,
                  script_sha256=sha256(__file__), source_file=str(model_source),
                  device=args.device, gpu=torch.cuda.get_device_name(0) if use_cuda else None,
                  command=sys.argv, training_precision=training_precision,
                  evaluation_precision=str(base.dtype).replace('torch.', ''),
                  training_token_count='Non-padding input tokens in completed optimizer updates.',
                  labels_include_eos_padding=wikitext,
                  evaluation_loss='unweighted_mean_of_batch_losses' if wikitext else 'target_token_weighted',
                  corpus_sizes_estimated=args.smoke and not wikitext,
                  smoke_warmup_steps=args.warmup_steps if args.smoke else 0,
                  smoke_measure_steps=args.measure_steps if args.smoke else 0,
                  smoke_eval_batches=args.eval_steps if args.smoke else 0)
    config['arguments'] = {name: str(getattr(args, name)) if isinstance(getattr(args, name), Path)
                           else getattr(args, name) for name in RUN_ARGUMENTS}
    if args.resume_checkpoint is not None:
        config['command'] = args.resume_checkpoint.get('config', {}).get('command', sys.argv)
    if cpt_targets:
        config.update(epoch_training_tokens=epoch_tokens,
                      checkpoint_targets=[dict(target_token_percent=point / 100,
                                               target_training_tokens=tokens)
                                          for point, tokens in cpt_targets.items()])
    if quantum:
        config.update(sub_hypernetworks=1, qubits=adapter[0].n_qubit,
                      basis_features='randomized_each_forward_as_in_supplied_source')
    if args.adapter == 'eqpa' and args.sharing is not None:
        config.update(basis_features='canonical_complement_pairs',
                      quantum_conditioning=True,
                      sharing_input_features=dict(
                          even='processed_probability_and_nearest_neighbor_bit_products',
                          odd='processed_probability_times_signed_index_bits'),
                      sharing_input_sizes=dict(even=adapter[0].n_qubit,
                                               odd=adapter[0].n_qubit),
                      sharing_channels=[dict(even=even, odd=odd)
                                        for even, odd in adapter[0].MappingNetwork.splits])

    # Block 12. Load training and RNG state when continuing an earlier run.
    completed_epochs, global_step, history = 0, 0, []
    training_tokens_seen = 0
    baseline, checkpoint = {}, None
    epoch_start_rng = capture_rng(torch, np, use_cuda)
    epoch_training = None
    resume_epoch_updates = 0
    continuation = {}
    if args.resume_checkpoint is not None:
        checkpoint = args.resume_checkpoint
        del args.resume_checkpoint
        check_resume(checkpoint, signature, args, adapter_method)
        adapter.load_state_dict(checkpoint[adapter_state_key])
        load_materialized_lora(base.lm_head, checkpoint.get('materialized_lora'))
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        global_step, history = checkpoint['global_step'], checkpoint.get('history', [])
        completed_epochs = len(history)
        if not args.smoke:
            resume_epoch_updates = global_step - completed_epochs * full_train_batches
            if not (0 <= global_step <= total_steps and 0 <= resume_epoch_updates <= full_train_batches):
                raise ValueError('Checkpoint step and epoch history disagree with the original run length.')
        if scheduler.last_epoch != global_step:
            raise ValueError('Checkpoint scheduler step differs from its completed optimizer updates.')
        if optimizer.param_groups[0]['lr'] != scheduler.get_last_lr()[0]:
            raise ValueError('Checkpoint optimizer and scheduler learning rates disagree.')
        epoch_training = checkpoint.get('epoch_training')
        if checkpoint.get('epoch_start_rng') is not None:
            epoch_start_rng = checkpoint['epoch_start_rng']
        elif resume_epoch_updates and completed_epochs:
            raise ValueError('This intermediate epoch checkpoint lacks the RNG state needed to restore its batch order.')
        baseline = checkpoint.get('benchmark_baseline', {})
        continuation = checkpoint.get('continuation', {})
        training_tokens_seen = checkpoint.get('training_tokens_seen')
        if training_tokens_seen is None:
            # Full epochs visit every tokenized example once, regardless of batch order.
            if wikitext:
                epoch_tokens = sum(row['attention_mask'].sum().item() for row in train_data)
            else:
                epoch_tokens = sum(len(row['input_ids']) for row in train_data)
            training_tokens_seen = checkpoint['completed_epochs'] * epoch_tokens
            for row in history:
                row['training']['training_tokens'] = epoch_tokens
                row['training_tokens_seen'] = row['epoch'] * epoch_tokens
    config['resumed_from'] = str(args.resume) if args.resume else None
    config['starting_epoch'] = completed_epochs + 1
    config['starting_global_step'] = global_step
    write_json(args.output_dir / 'run_config.json', config)

    # Block 13. Define synchronized timers and one complete training update.
    def sync():
        if use_cuda:
            torch.cuda.synchronize()

    def autocast():
        if not use_cuda or args.fp32:
            return nullcontext()
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
            return torch.amp.autocast('cuda', dtype=autocast_dtype)
        return torch.cuda.amp.autocast(dtype=autocast_dtype)

    def train_step(batch):
        optimizer.zero_grad(set_to_none=True)
        inputs = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = inputs.clone() if wikitext else batch['labels'].to(device)
        with autocast():
            loss = model(inputs, attention_mask=attention_mask, labels=labels).loss
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError('Non-finite training loss. --fp32 changes precision and starts a different run.')
        loss.backward()
        gradients = [parameter.grad.reshape(-1) for parameter in parameters if parameter.grad is not None]
        if not gradients or not torch.isfinite(torch.cat(gradients)).all().item():
            raise RuntimeError('Missing or non-finite adapter gradients; update was not applied.')
        optimizer.step()
        # Retain generated_weights_A/B from this forward, including temperature noise.
        # Clear only the previous CPU snapshot so the next save copies these tensors.
        load_materialized_lora(base.lm_head, None)
        scheduler.step()
        return value

    # Verify that training updates the circuit parameters or plain LoRA matrices.
    def adapter_health(initial):
        gradients = [parameter.grad for parameter in health_parameters if parameter.grad is not None]
        norm = math.sqrt(sum(gradient.float().square().sum().item() for gradient in gradients))
        changed = any(not torch.equal(before, after.detach())
                      for before, after in zip(initial, health_parameters))
        if not math.isfinite(norm) or norm == 0 or not changed:
            raise RuntimeError('Invalid {} gradients or no parameter update.'.format(health_name))
        return {'{}_gradient_norm'.format(health_name): norm,
                '{}_parameters_changed'.format(health_name): changed}

    # Block 14. Time training phases including loading, transfers and backward.
    def train_updates(iterator, count, label, check_adapter=False, after_update=None, state=None):
        nonlocal global_step, training_tokens_seen
        args.interruption.phase = 'training'
        args.interruption.check()
        model.train()
        if state is None:
            state = dict(updates=0, training_tokens=0, losses=[], durations=[], seconds=0.0,
                         health={}, peak_allocated_GiB=None)
        initial = [parameter.detach().clone() for parameter in health_parameters] if check_adapter and count else None
        health_at = min(10, count)
        first_update, prior_seconds = state['updates'], state['seconds']
        checkpoint_seconds = 0.0
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        sync()
        phase_start = time.perf_counter()
        for index in range(count):
            args.interruption.check()
            step_start = time.perf_counter()
            batch = next(iterator)
            batch_tokens = batch['attention_mask'].sum().item()
            value = train_step(batch)
            global_step += 1
            training_tokens_seen += batch_tokens
            state['updates'] += 1
            state['training_tokens'] += batch_tokens
            sync()
            duration = time.perf_counter() - step_start
            state['durations'].append(duration)
            state['losses'].append(value)
            if check_adapter and index + 1 == health_at:
                state['health'] = adapter_health(initial)
            if state['updates'] % args.log_every == 0 or index + 1 == count:
                print('{} | update {}/{} | global {} | tokens {:,} | loss {:.6f} | {:.4f} s/update | lr {:.3g}'.format(
                    label, state['updates'], first_update + count, global_step, training_tokens_seen,
                    value, duration, scheduler.get_last_lr()[0]), flush=True)
            if use_cuda:
                state['peak_allocated_GiB'] = max(state['peak_allocated_GiB'] or 0,
                                                torch.cuda.max_memory_allocated() / 2**30)
            state['seconds'] = prior_seconds + time.perf_counter() - phase_start - checkpoint_seconds
            if after_update is not None:
                checkpoint_start = time.perf_counter()
                after_update()
                checkpoint_seconds += time.perf_counter() - checkpoint_start
            args.interruption.check()
        sync()
        if count:
            state['seconds'] = prior_seconds + time.perf_counter() - phase_start - checkpoint_seconds
        measured = len(state['losses'])
        metrics = dict(updates=state['updates'], training_tokens=state['training_tokens'],
                       mean_loss=statistics.mean(state['losses']) if measured else None,
                       last_loss=state['losses'][-1] if measured else None,
                       seconds=state['seconds'],
                       seconds_per_update=state['seconds'] / measured if measured else None,
                       median_seconds_per_update=statistics.median(state['durations']) if measured else None,
                       peak_allocated_GiB=state['peak_allocated_GiB'], **state['health'])
        if measured != state['updates']:
            metrics.update(statistics_scope='Updates measured after resuming this older checkpoint.',
                           measured_updates=measured)
        return metrics

    # Block 15. Record held-out loss, perplexity, and causal next-token accuracy.
    def evaluate():
        args.interruption.phase = 'evaluation'
        state = continuation.setdefault('heldout', dict(
            losses=[], weighted_loss=0.0, correct=0, targets=0, seconds=0.0,
            peak_allocated_GiB=None, iterator_rng=capture_rng(torch, np, use_cuda)))
        args.interruption.check()
        model.eval()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        sync()
        start = time.perf_counter()
        current_rng = state.get('rng')
        if current_rng is not None:
            restore_rng(torch, np, state['iterator_rng'], use_cuda)
        iterator = iter(test_loader)
        for _ in range(len(state['losses'])):
            next(iterator)
        if current_rng is not None:
            restore_rng(torch, np, current_rng, use_cuda)
        try:
            with classical_lora_evaluation(base), torch.no_grad():
                for batch in iterator:
                    args.interruption.check()
                    inputs = batch['input_ids'].to(device)
                    mask = batch['attention_mask'].to(device)
                    labels = inputs.clone() if wikitext else batch['labels'].to(device)
                    output = model(inputs, attention_mask=mask, labels=labels)
                    value = output.loss.item()
                    if not math.isfinite(value):
                        raise RuntimeError('Non-finite held-out loss.')
                    shifted = labels[:, 1:]
                    scored = shifted != -100
                    count = scored.sum().item()
                    correct = ((output.logits[:, :-1].argmax(dim=-1) == shifted) & scored).sum().item()
                    state['losses'].append(value)
                    state['targets'] += count
                    state['weighted_loss'] += count * value
                    state['correct'] += correct
                    state['rng'] = capture_rng(torch, np, use_cuda)
                    if use_cuda:
                        state['peak_allocated_GiB'] = max(
                            state['peak_allocated_GiB'] or 0, torch.cuda.max_memory_allocated() / 2**30)
                    args.interruption.check()
            sync()
        finally:
            state['seconds'] += time.perf_counter() - start
        mean_loss = (statistics.mean(state['losses']) if wikitext
                     else state['weighted_loss'] / state['targets'])
        return dict(loss=mean_loss, perplexity=safe_perplexity(mean_loss), batches=len(state['losses']),
                    token_accuracy=state['correct'] / state['targets'],
                    correct_tokens=state['correct'], scored_tokens=state['targets'],
                    seconds=state['seconds'], seconds_per_batch=state['seconds'] / len(state['losses']),
                    peak_allocated_GiB=state['peak_allocated_GiB'])

    # Block 16. Save adapter checkpoints with the complete training continuation state.
    def checkpoint_state():
        value = dict(format_version=2, mode=config['mode'], adapter_method=adapter_method,
                     signature=signature, config=config,
                     completed_epochs=global_step // full_train_batches if not args.smoke else 0,
                     global_step=global_step, history=history, epoch_training=epoch_training,
                     epoch_start_rng=epoch_start_rng, training_tokens_seen=training_tokens_seen,
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     benchmark_baseline=baseline, rng=capture_rng(torch, np, use_cuda))
        value['continuation'] = continuation
        if cpt_targets:
            value['cpt_basis_points'] = saved_cpt_point
        value[adapter_state_key] = adapter.state_dict()
        value['materialized_lora'] = materialize_lora(base.lm_head, allow_generate=False)
        return value

    def save_checkpoint(completed_epochs, cpt_point=None):
        nonlocal saved_cpt_point
        directory = args.output_dir / 'checkpoints'
        directory.mkdir(exist_ok=True)
        value = checkpoint_state()
        value['completed_epochs'] = completed_epochs
        if cpt_point is None:
            path = directory / f'checkpoint_epoch_{completed_epochs:03d}.pt'
        else:
            path = directory / cpt_checkpoint_name(cpt_point)
            value.update(cpt_basis_points=cpt_point, target_training_tokens=cpt_targets[cpt_point])
        save_torch(torch, path, value)
        copy_checkpoint(path, directory / 'checkpoint_latest.pt')
        if cpt_point is not None:
            saved_cpt_point = cpt_point
            print(f'Saved CPT checkpoint at {cpt_point / 100:g}% | tokens {training_tokens_seen:,} '
                  f'/ {epoch_tokens:,} | {path.name}', flush=True)

    saved_cpt_point = checkpoint.get('cpt_basis_points', 0) if checkpoint else 0
    args.interruption.state = checkpoint_state
    args.interruption.phase = 'training'
    pending_cpt_points = iter(point for point in CPT_MILESTONES[:-1] if point > saved_cpt_point)
    next_cpt_point = next(pending_cpt_points, None)

    def save_cpt_milestones():
        nonlocal next_cpt_point
        while next_cpt_point is not None and training_tokens_seen >= cpt_targets[next_cpt_point]:
            save_checkpoint(0, cpt_point=next_cpt_point)
            next_cpt_point = next(pending_cpt_points, None)

    sync()
    setup_seconds = time.perf_counter() - PROCESS_START
    print(json.dumps(dict(mode=config['mode'], training_mode=args.training_mode,
                          model=args.model_family, adapter_method=adapter_method,
                          train=args.train, eval=args.eval, device=args.device, gpu=config['gpu'], versions=versions,
                          trainable_parameters=n_trainable, qubits=config.get('qubits'),
                          setup_seconds=setup_seconds, output_dir=str(args.output_dir)), indent=2), flush=True)
    if checkpoint is not None:
        restore_rng(torch, np, checkpoint['rng'], use_cuda)
        print(f'Resuming {args.training_mode.upper()} | step {global_step}/{total_steps} '
              f'| next learning rate {optimizer.param_groups[0]["lr"]:.9g}', flush=True)
    args.interruption.check()
    if tasks.keys() & set(FORGETTING_TASKS) and not baseline:
        baseline = evaluate_benchmarks(torch, np, base, tokenizer, tasks, args, baseline=True)
    if baseline:
        write_json(args.output_dir / 'benchmark_baseline.json', baseline)

    # Block 17. Run the smoke workload or the full training loop.
    if args.smoke:
        if checkpoint is not None and 'smoke_result' in checkpoint:
            result = checkpoint.get('smoke_result')
            result.update(resumed_from=str(args.resume), elapsed_to_report_seconds=time.perf_counter() - PROCESS_START)
            return report_summary(args, result)
        if global_step or continuation.get('train_iterator_started'):
            current_rng = capture_rng(torch, np, use_cuda)
            restore_rng(torch, np, epoch_start_rng, use_cuda)
            iterator = iter(train_loader)
            for _ in range(global_step):
                next(iterator)
            restore_rng(torch, np, current_rng, use_cuda)
        else:
            iterator = iter(train_loader)
        continuation['train_iterator_started'] = True
        for name, count, label in (
                ('warmup', args.warmup_steps, 'Smoke warm-up'),
                ('training', args.measure_steps, 'Smoke measured')):
            epoch_training = continuation.setdefault(name + '_state', dict(
                updates=0, training_tokens=0, losses=[], durations=[], seconds=0.0,
                health={}, peak_allocated_GiB=None))
            continuation[name] = train_updates(
                iterator, count - epoch_training['updates'], label,
                check_adapter=name == 'warmup', state=epoch_training)
        warmup, training = continuation['warmup'], continuation['training']
        args.interruption.phase = 'evaluation'
        if 'testing' not in continuation:
            continuation['testing'] = evaluate()
        testing = continuation['testing']
        benchmarks = evaluate_benchmarks(
            torch, np, base, tokenizer, tasks, args,
            progress=continuation.setdefault('benchmarks', {})) if tasks else {}
        projected_train = total_steps * training['seconds_per_update']
        projected_eval = args.epochs * full_test_batches * testing['seconds_per_batch']
        result = dict(status='PASS', mode='smoke', setup_seconds=setup_seconds,
                      warmup=warmup, training=training, test=testing, benchmarks=benchmarks,
                      forgetting=forgetting_metrics(benchmarks, baseline),
                      global_step=global_step, full_train_rows=full_train_rows, full_test_rows=full_test_rows,
                      corpus_sizes_estimated=args.smoke and not wikitext,
                      projected_full_training_seconds=projected_train,
                      projected_full_evaluation_seconds=projected_eval,
                      projected_full_run_compute_hours=(projected_train + projected_eval) / 3600,
                      notes='Projection covers training and held-out corpus evaluation. '
                            'It excludes additional benchmarks, preprocessing, and checkpoint I/O.')
    else:
        for epoch in range(completed_epochs + 1, args.epochs + 1):
            skipped = resume_epoch_updates if epoch == completed_epochs + 1 else 0
            resume_iterator = continuation.get('train_iterator_started', False)
            if not skipped and not resume_iterator:
                epoch_start_rng = capture_rng(torch, np, use_cuda)
                epoch_training = None
            if epoch_training is None:
                previous_tokens = history[-1]['training_tokens_seen'] if history else 0
                epoch_training = dict(updates=skipped, training_tokens=training_tokens_seen - previous_tokens,
                                      losses=[], durations=[], seconds=0.0, health={}, peak_allocated_GiB=None)
            iterator = None
            if skipped < len(train_loader):
                if skipped or resume_iterator:
                    # Rebuild the sampler from its epoch-start RNG, then restore the
                    # checkpoint RNG after skipping consumed batches without training.
                    current_rng = capture_rng(torch, np, use_cuda)
                    restore_rng(torch, np, epoch_start_rng, use_cuda)
                    iterator = iter(train_loader)
                    for _ in range(skipped):
                        next(iterator)
                    restore_rng(torch, np, current_rng, use_cuda)
                else:
                    iterator = iter(train_loader)
                continuation['train_iterator_started'] = True
            if cpt_targets:
                save_cpt_milestones()
            training = train_updates(iterator, len(train_loader) - skipped,
                                     f'Epoch {epoch}/{args.epochs}', check_adapter=True,
                                     after_update=save_cpt_milestones if cpt_targets else None,
                                     state=epoch_training)
            if cpt_targets:
                if training_tokens_seen != epoch_tokens:
                    raise RuntimeError('CPT processed token count differs from the planned one-epoch total.')
                save_checkpoint(epoch, cpt_point=CPT_MILESTONES[-1])
            args.interruption.phase = 'evaluation'
            if 'testing' not in continuation:
                continuation['testing'] = evaluate()
            testing = continuation['testing']
            benchmarks = evaluate_benchmarks(
                torch, np, base, tokenizer, tasks, args,
                progress=continuation.setdefault('benchmarks', {})) if tasks else {}
            history.append(dict(epoch=epoch, global_step=global_step, training=training, test=testing,
                                training_tokens_seen=training_tokens_seen,
                                benchmarks=benchmarks, forgetting=forgetting_metrics(benchmarks, baseline)))
            continuation.clear()
            print(f"Epoch {epoch} | held-out loss {testing['loss']:.6f} | perplexity "
                  f"{testing['perplexity']} | token accuracy {testing['token_accuracy']:.6f}", flush=True)
            if not cpt_targets:
                save_checkpoint(epoch)
            write_json(args.output_dir / 'epoch_metrics.json', history)
            resume_epoch_updates = 0
        final = history[-1]
        result = dict(status='COMPLETE', mode='full', setup_seconds=setup_seconds,
                      completed_epochs=args.epochs, global_step=global_step,
                      final_test_loss=final['test']['loss'],
                      final_test_perplexity=final['test']['perplexity'],
                      final_token_accuracy=final['test']['token_accuracy'],
                      benchmarks=final['benchmarks'], forgetting=final['forgetting'],
                      total_training_seconds=sum(row['training']['seconds'] for row in history),
                      total_evaluation_seconds=sum(row['test']['seconds'] for row in history),
                      total_benchmark_seconds=sum(metric['seconds'] for row in history
                                                  for metric in row.get('benchmarks', {}).values()),
                      history=history, resumed_from=config['resumed_from'])

    # Block 18. Export the adapter and publish the complete timing and metrics.
    adapter_name = 'adapter_smoke.pt' if args.smoke else 'adapter_final.pt'
    sync()
    result.update(model=args.model_family, adapter_method=adapter_method, device=args.device,
                  training_mode=args.training_mode,
                  lr_schedule=args.lr_schedule, lr_warmup_steps=lr_warmup_steps,
                  training_tokens_seen=training_tokens_seen,
                  train=args.train, heldout_split=heldout_split, benchmark_baseline=baseline,
                  elapsed_to_report_seconds=time.perf_counter() - PROCESS_START,
                  timing_scope='Elapsed covers this invocation through adapter export. '
                               'On resume, epoch totals include completed epochs from prior invocations.')
    if args.adapter == 'eqpa':
        result['sharing'] = args.sharing
    adapter_export = checkpoint_state()
    if args.smoke:
        adapter_export['smoke_result'] = dict(result)
    save_torch(torch, args.output_dir / adapter_name, adapter_export)
    sync()
    result['elapsed_to_report_seconds'] = time.perf_counter() - PROCESS_START
    return report_summary(args, result)


# Block 19. Run the selected workload when this file is executed directly.
if __name__ == '__main__':
    main()
