#!/usr/bin/env python3
"""EQPA v2 copy: two edits marked "EQPA v2 edit" (GPT-2 classical-parameter check skips the sharing mapper;
run_config.json records mapper and sharing). Everything else is identical to ../../eqpa_fig2/gpt2/src/train.py.

Reproduce the paper's GPT-2 plain LoRA baseline (QPA disabled by default).

Requires Python 3.9+, PyTorch with CUDA, local GPT-2 and WikiText-2 saved
with DatasetDict.save_to_disk(). The default QPA mode also needs the authors'
qpa_lora.py and TorchQuantum.

Examples:
    python -u train.py --no-qpa --output-dir runs/full
    python -u train.py --no-qpa --smoke --output-dir runs/smoke_new
    python -u train.py --no-qpa --resume runs/full/checkpoint_latest.pt

New runs without --output-dir use timestamped names in runs/. QPA names
include circuit depth L, rank r and chunk size n_mlp. Plain LoRA names
include rank r. Resume defaults to the checkpoint's directory.

Defaults follow arXiv:2410.09846v2 Appendix C, Table 4 and train_GPT2.py:
3 epochs, training batch size 1, LR 1e-5, linear decay, zero LR warm-up,
rank 4, alpha 8, QNN depth 8, chunk size 2048, one sub-hypernetwork.
Sequence length 512 and test batch size 2 follow the supplied training script.

For comparison with that implementation, deliberately preserve:
* one padded/truncated sequence per dataset row, including empty rows;
* EOS padding in labels, so padding contributes to loss;
* randomized basis features on every QPA forward pass;
* FP16 training autocast without GradScaler, and FP32 test evaluation;
* checkpointed mapping layers and the source's empty_cache() calls;
* test evaluation after each epoch, with exp(mean(batch losses)) as perplexity.

The reported perplexity is the source's padded-row metric, not the usual
padding-masked, sliding-window WikiText metric. Compare the final epoch;
this script does not select a checkpoint using test performance.

Checkpoints contain adapter, optimizer, scheduler and RNG states. They use
the same frozen local GPT-2 weights and, in QPA mode, the same QPA source.
Resume from this script's checkpoint files at completed epoch boundaries
using the original settings and mode.
Include --no-qpa when resuming a plain LoRA run.
"""

# Block 1: Start the clock before importing the ML dependencies.
import time

PROCESS_START = time.perf_counter()

import argparse
from datetime import datetime, timezone
from functools import partial
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import sys


# Block 2: Define full-training defaults and the optional smoke workload.
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--qpa', action=argparse.BooleanOptionalAction, default=False,
                        help='Plain LoRA is the default. This reproduction uses --no-qpa explicitly.')
    parser.add_argument('--smoke', action='store_true',
                        help='Only 10 warm-up + 100 measured updates and 10 test batches.')
    parser.add_argument('--qpa-file', type=Path, default='qpa_lora.py',
                        help="Path to the authors' QPA source. Defaults to a search in cwd and the script directory.")
    parser.add_argument('--model', default=str(Path(__file__).resolve().parent / 'assets' / 'gpt2'))
    parser.add_argument('--dataset', default=str(Path(__file__).resolve().parent / 'assets' / 'wikitext-2-raw-v1'),
                        help='Local DatasetDict saved with save_to_disk(), containing train and test.')
    parser.add_argument('--output-dir', type=Path,
                        help='Override the timestamped run directory named using the adapter settings.')
    parser.add_argument('--json-out', type=Path, help='Also write the final summary to this JSON path.')
    parser.add_argument('--resume', type=Path, help='Resume a trusted full-run checkpoint at an epoch boundary.')
    parser.add_argument('--gpu', default='0', help='One physical GPU index; exposed as cuda:0.')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--train-batch-size', type=int, default=1)
    parser.add_argument('--eval-batch-size', type=int, default=2)
    parser.add_argument('--seq-length', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.05, help='0.05 for GPT2, 0.0 for Gemma.')
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--rank', type=int, default=4)
    parser.add_argument('--qnn-depth', type=int, default=8, help='QPA only: circuit depth.')
    parser.add_argument('--chunk-size', type=int, default=2048, help='QPA only: generated weights per chunk.')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--fp32', action='store_true',
                        help='Disable training autocast; changes the supplied training precision.')
    parser.add_argument('--warmup-steps', type=int, default=10,
                        help='Smoke only: real updates excluded from timing averages; NOT LR warm-up.')
    parser.add_argument('--measure-steps', type=int, default=100, help='Smoke only: measured training updates.')
    parser.add_argument('--eval-steps', type=int, default=10, help='Smoke only: measured test batches.')
    args = parser.parse_args(argv)

    # Reject invalid workloads before allocating GPU memory.
    positive = ('epochs', 'train_batch_size', 'eval_batch_size', 'rank',
                'log_every', 'warmup_steps', 'measure_steps', 'eval_steps')
    if args.qpa:
        positive += ('qnn_depth', 'chunk_size')
    if any(getattr(args, name) < 1 for name in positive):
        parser.error('Epochs, batch sizes, model dimensions and step counts must be positive.')
    if not 2 <= args.seq_length <= 1024:
        parser.error('--seq-length must be between 2 and GPT-2\'s 1024-token context length.')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('--learning-rate must be finite and positive.')
    if not 0 <= args.dropout < 1:
        parser.error('--dropout must be in [0, 1).')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32).')
    if not args.gpu.isdigit():
        parser.error('--gpu must specify one non-negative physical GPU index.')
    if args.smoke and args.resume:
        parser.error('--resume is only supported for full training, not --smoke.')
    if args.resume and not args.resume.is_file():
        parser.error('--resume checkpoint does not exist.')

    # Locate the authors' source only when QPA is selected.
    if args.qpa:
        if args.qpa_file is None:
            roots = (Path.cwd(), Path(__file__).resolve().parent)
            candidates = [root / name for root in roots for name in ('qpa_lora(1).py', 'qpa_lora (1).py', 'qpa_lora.py')]
            args.qpa_file = next((path for path in candidates if path.is_file()), candidates[0])
        if not args.qpa_file.is_file():
            parser.error('Cannot find QPA source. Set --qpa-file to the supplied qpa_lora.py.')
        args.qpa_file = args.qpa_file.resolve()
    for name in ('model', 'dataset'):
        path = Path(getattr(args, name)).expanduser().resolve()
        if not path.is_dir():
            parser.error('--{} must be an existing local directory: {}'.format(name, path))
        setattr(args, name, str(path))
    # Name new runs from the settings in use. Resume beside the checkpoint by default.
    if args.output_dir is None:
        if args.resume:
            args.output_dir = args.resume.resolve().parent
        else:
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            workload = 'smoke' if args.smoke else 'full'
            if args.qpa:
                run_name = f'gpt2_{workload}_L{args.qnn_depth}_r{args.rank}_n_mlp{args.chunk_size}'
            else:
                run_name = f'gpt2_lora_{workload}_r{args.rank}'
            args.output_dir = Path('runs') / f'{run_name}_{stamp}_{os.getpid()}'
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and (not args.output_dir.is_dir() or
                                    (any(args.output_dir.iterdir()) and not args.resume)):
        parser.error('--output-dir must be empty for a new run. Use a new directory or --resume.')
    return args


# Block 3: Write metadata and checkpoints atomically to avoid partial files.
def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(str(temporary), str(path))


def save_torch(torch, path, value):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    os.replace(str(temporary), str(path))


def safe_perplexity(loss):
    # JSON has no infinity; retain the finite loss if exp(loss) overflows.
    return math.exp(loss) if loss < math.log(sys.float_info.max) else None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Block 4: Reproduce the historical Transformers AdamW update used by the source.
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


# Block 5: Capture and restore all RNGs for epoch-boundary continuation.
def capture_rng(torch, np):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(torch, np, state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


# Plain LoRA uses the authors' LoRALayer math and initialization without importing TorchQuantum.
def attach_plain_lora(torch, model, rank, alpha, dropout):
    class LoRAHead(torch.nn.Module):
        def __init__(self, original_layer):
            super().__init__()
            self.original_layer = original_layer
            self.dropout = torch.nn.Dropout(p=dropout)
            vocab_size, hidden_size = original_layer.weight.shape
            self.lora = torch.nn.ParameterDict({
                'A': torch.nn.Parameter(torch.randn(vocab_size, rank) * 0.01),
                'B': torch.nn.Parameter(torch.randn(rank, hidden_size) * 0.01),
            })

        def forward(self, inputs):
            # Paper Table 4 specifies p=0.05 for GPT-2, overriding source p=0.
            batch_size, seq_length, hidden_size = inputs.shape
            flattened = self.dropout(inputs).reshape(-1, hidden_size)
            a, b = self.lora['A'], self.lora['B']
            delta = ((flattened @ b.t()) @ a.t()) * (alpha / rank)
            return self.original_layer(inputs) + delta.reshape(batch_size, seq_length, a.shape[0])

    # freeze-all implementation (original)
    model.requires_grad_(False)
    model.lm_head = LoRAHead(model.lm_head)
    
    # qpa_lora implementation
    # model.requires_grad_(True)
    # model.lm_head.requires_grad_(False)
    # model.lm_head = LoRAHead(model.lm_head)
    
    return model.lm_head.lora


# Block 6: Initialize CUDA, dependencies and seeds after parsing the command line.
def main(argv=None):
    args = parse_args(argv)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    from datasets import load_from_disk
    from importlib.metadata import PackageNotFoundError, version
    from torch.utils.data import DataLoader
    from transformers import GPT2LMHeadModel, GPT2Tokenizer, get_linear_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError('This training script requires a CUDA GPU. CUDA is unavailable.')
    torch.cuda.set_device(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Record the dependency environment for reproducibility.
    versions = {'python': sys.version.split()[0], 'cuda_runtime': torch.version.cuda}
    packages = ('torch', 'transformers', 'datasets', 'numpy')
    if args.qpa:
        packages += ('torchquantum',)
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = 'unknown/editable'

    # Block 7: Load GPT-2, freeze the base weights and select the lm_head adapter.
    if args.qpa:
        spec = importlib.util.spec_from_file_location('qpa_training_source', args.qpa_file)
        qpa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(qpa)
        if 'use_reentrant' in inspect.signature(qpa.checkpoint).parameters:
            qpa.checkpoint = partial(qpa.checkpoint, use_reentrant=True)
    tokenizer = GPT2Tokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    base = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=True)
    if (base.config.vocab_size, base.config.n_embd, base.config.n_layer) != (50257, 768, 12):
        raise ValueError('Use standard GPT-2: vocabulary 50257, hidden size 768, 12 layers.')
    alpha = 2 * args.rank
    if args.qpa:
        model = qpa.QPA_LoRAGPT2(base, n_sub_hypernetwork=1, LoRA_rank=args.rank,
                                chunk_size=args.chunk_size, qnn_depth=args.qnn_depth)
        model.requires_grad_(False)
        adapter = model.gpt2_model.lm_head.grand_hypernetwork
        adapter.requires_grad_(True)
        # EQPA v2 edit: keep the s=0 fc1 bias frozen (requires_grad_(True) above re-enables it)
        for _hn in adapter:
            if getattr(_hn, 'mapper', 'dense') != 'dense' and getattr(_hn, 'sharing', None) == 0.0:
                _hn.fc1.bias.requires_grad_(False)
        adapter_method, adapter_state_key, health_name = 'qpa_lora', 'hypernetwork', 'quantum'
    else:
        model = base
        adapter = attach_plain_lora(torch, model, args.rank, alpha, args.dropout)
        adapter_method, adapter_state_key, health_name = 'lora', 'lora', 'lora'
    model.cuda()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not args.qpa:
        expected = args.rank * (base.config.vocab_size + base.config.n_embd)
        if sum(p.numel() for p in parameters) != expected:
            raise ValueError('Only LoRA A/B must be trainable.')
        if any(p.requires_grad for name, p in model.named_parameters() if '.lora.' not in name):
            raise ValueError('A base GPT-2 parameter was unexpectedly unfrozen.')
    health_parameters = parameters
    n_trainable = sum(parameter.numel() for parameter in parameters)
    if args.qpa:
        health_parameters = [parameter for net in adapter for parameter in net.QuantumNN.parameters()]
        if not health_parameters:
            raise ValueError('No quantum parameters found in the supplied QPA source.')
        # EQPA edit: the circuit may differ from the authors' (n*L RY angles), so check the
        # quantum count against what the source declares, and the classical count separately.
        qlayer = adapter[0].QuantumNN
        n_quantum = sum(parameter.numel() for parameter in health_parameters)
        expected_quantum = getattr(qlayer, 'expected_n_params', adapter[0].n_qubit * args.qnn_depth)
        if n_quantum != expected_quantum:
            raise ValueError('Expected {} quantum parameters; found {}.'.format(expected_quantum, n_quantum))
        if (args.rank, args.chunk_size, args.qnn_depth) == (4, 2048, 8) and getattr(adapter[0], 'mapper', 'dense') == 'dense' and n_trainable - n_quantum != 106264 - 56:  # EQPA v2 edit: sharing mapper has fewer classical parameters
            raise ValueError('Expected 106208 classical parameters; found {}. Check QPA source.'.format(
                n_trainable - n_quantum))

    # Block 8: Load all training/test rows, or select small subsets for --smoke.
    datasets = load_from_disk(args.dataset)
    if not all(split in datasets for split in ('train', 'test')):
        raise ValueError('DatasetDict must contain train and test splits.')
    full_train, full_test = datasets['train'], datasets['test']
    if not len(full_train) or not len(full_test):
        raise ValueError('Training and test splits must both be nonempty.')
    full_train_batches = math.ceil(len(full_train) / args.train_batch_size)
    full_test_batches = math.ceil(len(full_test) / args.eval_batch_size)
    train_data, test_data = full_train, full_test
    if args.smoke:
        train_rows = (args.warmup_steps + args.measure_steps) * args.train_batch_size
        test_rows = args.eval_steps * args.eval_batch_size
        if train_rows > len(full_train) or test_rows > len(full_test):
            raise ValueError('Requested smoke-test subsets exceed dataset size.')
        train_data = full_train.shuffle(seed=args.seed).select(range(train_rows))
        test_data = full_test.select(range(test_rows))

    # Preserve row-wise padding, truncation and empty rows from train_GPT2.py.
    def tokenize(examples):
        return tokenizer(examples['text'], padding='max_length', truncation=True,
                         max_length=args.seq_length)

    def prepare(dataset):
        result = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
        result.set_format(type='torch', columns=['input_ids', 'attention_mask'])
        return result

    train_data, test_data = prepare(train_data), prepare(test_data)
    train_loader = DataLoader(train_data, batch_size=args.train_batch_size,
                              shuffle=not args.smoke, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=args.eval_batch_size,
                             shuffle=False, num_workers=0)

    # Block 9: Keep the full-run LR schedule even for short smoke timing runs.
    optimizer = make_optimizer(torch, parameters, args.learning_rate)
    total_steps = full_train_batches * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0,
                                               num_training_steps=total_steps)
    if args.smoke and len(train_loader) > total_steps:
        raise ValueError('Smoke workload exceeds the full-run LR schedule; reduce smoke steps.')
    run_settings = {name: getattr(args, name) for name in (
        'epochs', 'train_batch_size', 'eval_batch_size', 'seq_length', 'learning_rate',
        'rank', 'dropout', 'seed', 'fp32', 'model', 'dataset')}
    if args.qpa:
        run_settings.update(qnn_depth=args.qnn_depth, chunk_size=args.chunk_size,
                            source_sha256=sha256(args.qpa_file))
    signature = dict(run_settings, versions=versions,
                     train_rows=len(full_train), test_rows=len(full_test),
                     train_fingerprint=getattr(full_train, '_fingerprint', None),
                     test_fingerprint=getattr(full_test, '_fingerprint', None))
    config = dict(signature, trainable_parameter_names=[name for name, p in model.named_parameters() if p.requires_grad], target_layer_parameters=base.config.vocab_size * base.config.n_embd, parameter_ratio_percent=100 * n_trainable / (base.config.vocab_size * base.config.n_embd), base_dropout={k: getattr(base.config, k) for k in ('attn_pdrop', 'embd_pdrop', 'resid_pdrop')}, mode='smoke' if args.smoke else 'full', adapter_method=adapter_method,
                  alpha=alpha, target_module='lm_head',
                  trainable_parameters=n_trainable, total_scheduler_steps=total_steps,
                  optimizer='legacy_transformers_AdamW', adamw_epsilon=1e-6, weight_decay=0.0,
                  lr_warmup_steps=0, dropout=args.dropout,
                  script_sha256=sha256(__file__), gpu=torch.cuda.get_device_name(0),
                  command=sys.argv, training_precision='fp32' if args.fp32 else 'fp16_autocast_no_scaler',
                  evaluation_precision='fp32', labels_include_eos_padding=True,
                  evaluation_loss='unweighted_mean_of_batch_losses',
                  smoke_warmup_steps=args.warmup_steps if args.smoke else 0,
                  smoke_measure_steps=args.measure_steps if args.smoke else 0,
                  smoke_eval_batches=args.eval_steps if args.smoke else 0)
    if args.qpa:
        config.update(sub_hypernetworks=1, qubits=adapter[0].n_qubit,
                      ansatz=getattr(adapter[0].QuantumNN, 'ansatz', 'RY_CNOT'),
                      init_state=getattr(adapter[0].QuantumNN, 'init_state', 'zero'),
                      mapper=getattr(adapter[0], 'mapper', 'dense'), sharing=getattr(adapter[0], 'sharing', None),  # EQPA v2 edit
                      quantum_parameters=n_quantum,
                      source_file=str(args.qpa_file),
                      basis_features='randomized_each_forward_as_in_supplied_source')

    # Block 10: Restore checkpoints only with matching adapter, source, data and settings.
    completed_epochs, global_step, history = 0, 0, []
    checkpoint = None
    if args.resume:
        # RNG state includes Python/NumPy objects: load only your own trusted checkpoints.
        load_options = {'map_location': 'cpu'}
        if 'weights_only' in inspect.signature(torch.load).parameters:
            load_options['weights_only'] = False
        checkpoint = torch.load(args.resume, **load_options)
        if checkpoint.get('format_version') != 1 or checkpoint.get('mode') != 'full':
            raise ValueError('Not a supported full-training checkpoint.')
        # Older checkpoints only supported QPA and have no adapter_method field.
        saved_method = checkpoint.get('adapter_method', 'qpa_lora')
        if saved_method != adapter_method:
            raise ValueError('Checkpoint uses {}. Resume with {}.'.format(
                saved_method, '--no-qpa' if saved_method == 'lora' else '--qpa'))
        if checkpoint['signature'] != signature:
            changed = [key for key in signature if checkpoint['signature'].get(key) != signature[key]]
            raise ValueError('Resume settings differ: {}. Use original run arguments.'.format(changed))
        completed_epochs = checkpoint['completed_epochs']
        if not 0 < completed_epochs < args.epochs:
            raise ValueError('Checkpoint has no remaining epochs under the original training schedule.')
        adapter.load_state_dict(checkpoint[adapter_state_key])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        global_step, history = checkpoint['global_step'], checkpoint['history']
        if global_step != completed_epochs * full_train_batches:
            raise ValueError('Checkpoint is not at a completed epoch boundary.')
    config['resumed_from'] = str(args.resume.resolve()) if args.resume else None
    config['starting_epoch'] = completed_epochs + 1
    write_json(args.output_dir / 'run_config.json', config)

    # Block 11: Define synchronized timers and one complete training update.
    def sync():
        torch.cuda.synchronize()

    def autocast():
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
            return torch.amp.autocast('cuda', dtype=torch.float16, enabled=not args.fp32)
        return torch.cuda.amp.autocast(enabled=not args.fp32)

    def train_step(batch):
        optimizer.zero_grad(set_to_none=True)
        inputs = batch['input_ids'].cuda()
        attention_mask = batch['attention_mask'].cuda()
        labels = inputs.clone()  # Deliberately do not mask EOS padding with -100.
        with autocast():
            loss = model(inputs, attention_mask=attention_mask, labels=labels).loss
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError('Non-finite training loss. --fp32 changes precision and starts a different run.')
        loss.backward()
        gradients = [parameter.grad.reshape(-1) for parameter in parameters if parameter.grad is not None]
        if not gradients or not torch.isfinite(torch.cat(gradients)).all().item():
            raise RuntimeError('Missing or non-finite adapter gradients; update was not applied.')
        probe_now = PROBE_EVERY and (global_step % PROBE_EVERY == 0)
        if probe_now:
            before = {name: q.detach().clone() for name, q in probe_named}
        optimizer.step()
        if probe_now:
            probe_record(before, value)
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

    # s_probe edit: group the hypernetwork parameters into circuit / mapper-even / mapper-odd /
    # fc1-even columns / fc1-odd columns / fc1 bias and log |grad|, |actual Adam update|, |param|,
    # and the fraction of entries whose Adam denominator is dominated by eps (sqrt(v) < eps).
    PROBE_EVERY = int(os.environ.get('EQPA_PROBE', '0'))
    probe_named = [(n, q) for n, q in adapter.named_parameters() if q.requires_grad] if args.qpa else []
    probe_file = args.output_dir / 'probe.jsonl'

    def probe_groups(name, tensor, even_width):
        if 'QuantumNN' in name:
            return [('circuit', tensor)]
        if 'MappingNetwork' in name:
            return [('mapper_even' if '.even.' in name else 'mapper_odd', tensor)]
        if name.endswith('fc1.weight'):
            return [('fc1_even', tensor[:, :even_width]), ('fc1_odd', tensor[:, even_width:])]
        if name.endswith('fc1.bias'):
            return [('fc1_bias', tensor)]
        return [('other', tensor)]

    def probe_record(before, loss_value):
        even_width = adapter[0].MappingNetwork.output_even
        acc = {}
        for name, q in probe_named:
            g = q.grad if q.grad is not None else torch.zeros_like(q)
            st = optimizer.state.get(q, {})
            v = st.get('exp_avg_sq', torch.zeros_like(q))
            parts = zip(probe_groups(name, g.float(), even_width), probe_groups(name, (q.detach() - before[name]).float(), even_width),
                        probe_groups(name, q.detach().float(), even_width), probe_groups(name, v.float(), even_width))
            for (k, gg), (_, du), (_, pp), (_, vv) in parts:
                a = acc.setdefault(k, dict(grad2=0.0, upd2=0.0, par2=0.0, n=0, eps_dom=0))
                a['grad2'] += gg.square().sum().item(); a['upd2'] += du.square().sum().item()
                a['par2'] += pp.square().sum().item(); a['n'] += gg.numel()
                a['eps_dom'] += (vv.sqrt() < 1e-6).sum().item()
        row = dict(step=global_step, loss=loss_value, lr=scheduler.get_last_lr()[0])
        for k, a in acc.items():
            if a['n']:
                row[k] = dict(n=a['n'], grad=a['grad2'] ** .5, update=a['upd2'] ** .5, param=a['par2'] ** .5,
                              eps_dominated=a['eps_dom'] / a['n'])
        with open(probe_file, 'a') as fh:
            fh.write(json.dumps(row) + '\n')

    # Block 12: Time training phases including loading, transfers and backward.
    def train_updates(iterator, count, label, check_adapter=False):
        nonlocal global_step
        model.train()
        initial = [parameter.detach().clone() for parameter in health_parameters] if check_adapter else None
        health_at = min(10, count)
        losses, durations, health = [], [], {}
        torch.cuda.reset_peak_memory_stats()
        sync()
        phase_start = time.perf_counter()
        for index in range(count):
            step_start = time.perf_counter()
            value = train_step(next(iterator))
            global_step += 1
            sync()
            duration = time.perf_counter() - step_start
            durations.append(duration)
            losses.append(value)
            if check_adapter and index + 1 == health_at:
                health = adapter_health(initial)
            if (index + 1) % args.log_every == 0 or index + 1 == count:
                write_json(args.output_dir / 'progress.json', dict(
                    phase=label, update_in_epoch=index + 1, updates_in_epoch=count,
                    global_step=global_step, total_steps=total_steps,
                    loss=value, learning_rate=scheduler.get_last_lr()[0],
                    elapsed_phase_seconds=time.perf_counter() - phase_start,
                    updated_utc=datetime.now(timezone.utc).isoformat()))
                print('{} | update {}/{} | global {} | loss {:.6f} | {:.4f} s/update | lr {:.3g}'.format(
                    label, index + 1, count, global_step, value, duration,
                    scheduler.get_last_lr()[0]), flush=True)
        sync()
        elapsed = time.perf_counter() - phase_start
        return dict(updates=count, mean_loss=statistics.mean(losses), last_loss=losses[-1],
                    seconds=elapsed, seconds_per_update=elapsed / count,
                    median_seconds_per_update=statistics.median(durations),
                    peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30, **health)

    # Block 13: Evaluate in FP32 using the source's loss aggregation convention.
    def evaluate():
        model.eval()
        losses = []
        torch.cuda.reset_peak_memory_stats()
        sync()
        start = time.perf_counter()
        with torch.no_grad():
            for batch in test_loader:
                inputs = batch['input_ids'].cuda()
                mask = batch['attention_mask'].cuda()
                value = model(inputs, attention_mask=mask, labels=inputs.clone()).loss.item()
                if not math.isfinite(value):
                    raise RuntimeError('Non-finite test loss.')
                losses.append(value)
        sync()
        elapsed = time.perf_counter() - start
        mean_loss = statistics.mean(losses)
        return dict(loss=mean_loss, perplexity=safe_perplexity(mean_loss), batches=len(losses),
                    seconds=elapsed, seconds_per_batch=elapsed / len(losses),
                    peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30)

    # Block 14: Save resumable epoch checkpoints without frozen GPT-2 weights.
    def save_checkpoint(epoch):
        path = args.output_dir / 'checkpoint_epoch_{:03d}.pt'.format(epoch)
        value = dict(format_version=1, mode='full', adapter_method=adapter_method, signature=signature,
                     completed_epochs=epoch, global_step=global_step, history=history,
                     optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), rng=capture_rng(torch, np))
        value[adapter_state_key] = adapter.state_dict()
        save_torch(torch, path, value)
        latest = args.output_dir / 'checkpoint_latest.pt'
        temporary = latest.with_name(latest.name + '.tmp')
        shutil.copyfile(str(path), str(temporary))
        os.replace(str(temporary), str(latest))

    sync()
    setup_seconds = time.perf_counter() - PROCESS_START
    print(json.dumps(dict(mode=config['mode'], adapter_method=adapter_method, gpu=config['gpu'],
                          versions=versions, trainable_parameters=n_trainable, qubits=config.get('qubits'),
                          setup_seconds=setup_seconds, output_dir=str(args.output_dir)), indent=2), flush=True)
    if checkpoint is not None:
        restore_rng(torch, np, checkpoint['rng'])
        del checkpoint

    # Block 15: Dispatch --smoke to the short workload; otherwise train every epoch.
    if args.smoke:
        iterator = iter(train_loader)
        warmup = train_updates(iterator, args.warmup_steps, 'Smoke warm-up', check_adapter=True)
        training = train_updates(iterator, args.measure_steps, 'Smoke measured')
        testing = evaluate()
        projected_train = total_steps * training['seconds_per_update']
        projected_eval = args.epochs * full_test_batches * testing['seconds_per_batch']
        result = dict(status='PASS', mode='smoke', setup_seconds=setup_seconds,
                      warmup=warmup, training=training, test=testing,
                      global_step=global_step, full_train_rows=len(full_train), full_test_rows=len(full_test),
                      projected_full_training_seconds=projected_train,
                      projected_full_evaluation_seconds=projected_eval,
                      projected_full_run_compute_hours=(projected_train + projected_eval) / 3600,
                      notes='Projection excludes full-data preprocessing, checkpoint I/O and startup. '
                            'Smoke loss/perplexity is not a reproduced paper result.')
    else:
        for epoch in range(completed_epochs + 1, args.epochs + 1):
            training = train_updates(iter(train_loader), len(train_loader),
                                     'Epoch {}/{}'.format(epoch, args.epochs), check_adapter=True)
            testing = evaluate()
            history.append(dict(epoch=epoch, global_step=global_step, training=training, test=testing))
            print('Epoch {} | test loss {:.6f} | test perplexity {}'.format(
                epoch, testing['loss'], testing['perplexity']), flush=True)
            save_checkpoint(epoch)
            write_json(args.output_dir / 'epoch_metrics.json', history)
        result = dict(status='COMPLETE', mode='full', setup_seconds=setup_seconds,
                      completed_epochs=args.epochs, global_step=global_step,
                      final_test_loss=history[-1]['test']['loss'],
                      final_test_perplexity=history[-1]['test']['perplexity'],
                      total_training_seconds=sum(row['training']['seconds'] for row in history),
                      total_evaluation_seconds=sum(row['test']['seconds'] for row in history),
                      history=history, resumed_from=config['resumed_from'])

    # Block 16: Export the selected adapter and report elapsed time for this process.
    adapter_name = 'adapter_smoke.pt' if args.smoke else 'adapter_final.pt'
    adapter_export = dict(format_version=1, mode=config['mode'], adapter_method=adapter_method,
                          config=config, global_step=global_step)
    adapter_export[adapter_state_key] = adapter.state_dict()
    save_torch(torch, args.output_dir / adapter_name,
               adapter_export)
    sync()
    result['adapter_method'] = adapter_method
    result['elapsed_to_report_seconds'] = time.perf_counter() - PROCESS_START
    result['timing_scope'] = ('Elapsed covers this invocation through checkpoint/adapter export; '
                              'excludes final JSON writes and process shutdown. On resume, phase '
                              'totals include completed epochs from previous invocations.')
    write_json(args.output_dir / 'summary.json', result)
    if args.json_out:
        write_json(args.json_out, result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return result


# Block 17: Run the selected workload when this file is executed directly.
if __name__ == '__main__':
    main()
