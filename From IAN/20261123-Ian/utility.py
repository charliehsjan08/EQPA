"""Run I/O and RNG utilities for experiments.py (Python 3.9+)."""

import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import sys

# Write metadata and checkpoints atomically and record file identities.
def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def report_summary(args, result):
    write_json(args.output_dir / 'summary.json', result)
    if args.json_out:
        write_json(args.json_out, result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return result


def save_torch(torch, path, value):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def copy_checkpoint(path, latest):
    temporary = latest.with_name(latest.name + '.tmp')
    shutil.copyfile(path, temporary)
    os.replace(temporary, latest)


def load_checkpoint(torch, path):
    options = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        options['weights_only'] = False
    return torch.load(path, **options)


def epoch_checkpoints(run_dir):
    """Find one checkpoint per epoch, including runs with the older layout."""
    checkpoints = {}
    for directory in (run_dir, run_dir / 'checkpoints'):
        for path in directory.glob('checkpoint_epoch_*.pt'):
            match = re.fullmatch(r'checkpoint_epoch_([0-9]+)\.pt', path.name)
            if match and path.is_file():
                checkpoints[int(match[1])] = path
    return sorted(checkpoints.items())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_perplexity(loss):
    return math.exp(loss) if loss < math.log(sys.float_info.max) else None


# Seed and preserve all RNGs for epoch-boundary continuation.
def seed_rng(torch, np, seed, use_cuda):
    random.seed(seed)
    np.random.seed(seed)
    if use_cuda:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    else:
        torch.random.default_generator.manual_seed(seed)


def capture_rng(torch, np, use_cuda):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if use_cuda else []}


def restore_rng(torch, np, state, use_cuda):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if use_cuda:
        torch.cuda.set_rng_state_all(state['cuda'])


# Defer Ctrl+C until a completed operation can be checkpointed consistently.
class InterruptCheckpoint:
    def __init__(self, torch, args):
        self.torch = torch
        self.args = args
        self.pending = False
        self.phase = 'setup'
        resume_checkpoint = args.resume_checkpoint
        self.state = lambda: resume_checkpoint or dict(format_version=2, mode='setup')
        names = (
            'model_family', 'model_path', 'adapter', 'qpa_file', 'train', 'training_mode',
            'eval', 'run_dir', 'datasets_dir', 'dataset', 'eval_limit', 'generation_tokens',
            'humaneval_samples', 'humaneval_image', 'device', 'gpu', 'epochs',
            'train_batch_size', 'eval_batch_size', 'seq_length', 'dropout',
            'learning_rate', 'lr_schedule', 'rank', 'qnn_depth', 'chunk_size', 'seed',
            'log_every', 'fp32', 'smoke', 'warmup_steps', 'measure_steps', 'eval_steps',
            'eval_only',
        )
        self.arguments = {name: getattr(args, name) for name in names}
        self.arguments = {name: str(value) if isinstance(value, Path) else value
                          for name, value in self.arguments.items()}

    def __enter__(self):
        self.previous_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self.request)
        return self

    def __exit__(self, *exception):
        signal.signal(signal.SIGINT, self.previous_handler)

    def request(self, signum, frame):
        if not self.pending:
            self.requested_phase = self.phase
        self.pending = True

    def check(self):
        if self.pending:
            raise KeyboardInterrupt

    def save(self):
        directory = self.args.output_dir / 'checkpoints'
        directory.mkdir(parents=True, exist_ok=True)
        phase = getattr(self, 'requested_phase', self.phase)
        path = directory / f'checkpoint_interrupted_{phase}.pt'
        value = dict(self.state(), resume_arguments=self.arguments, interrupted_phase=phase)
        save_torch(self.torch, path, value)
        copy_checkpoint(path, directory / 'checkpoint_latest.pt')
        print(f'Interrupted during {phase}. Saved checkpoint: {path}\n'
              f'Resume with: python experiments.py --resume "{path}"', flush=True)
        return path
