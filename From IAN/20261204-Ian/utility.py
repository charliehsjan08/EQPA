"""Run I/O, RNG, and CUDA placement utilities for experiments.py (Python 3.9+)."""

from datetime import timedelta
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
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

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


class DistributedRun:
    """One independently placed model replica per CUDA process."""

    def __init__(self, torch, count, device):
        self.torch = torch
        self.dist = torch.distributed
        self.device = device
        if not self.dist.is_available() or not self.dist.is_nccl_available():
            raise RuntimeError('--gpu above 1 requires PyTorch with NCCL support.')
        # A worker can wait for a long generation batch or a shared checkpoint write.
        self.dist.init_process_group(backend='nccl', timeout=timedelta(hours=1))
        self.rank = self.dist.get_rank()
        self.count = count
        self.primary = self.rank == 0

    def broadcast(self, value):
        values = [value if self.primary else None]
        self.dist.broadcast_object_list(values, src=0, device=self.device)
        return values[0]

    def gather(self, value):
        values = [None] * self.count
        self.dist.all_gather_object(values, value)
        return values

    def sum(self, values):
        totals = self.torch.tensor(values, dtype=self.torch.float64, device=self.device)
        self.dist.all_reduce(totals)
        return totals.tolist()

    def barrier(self):
        self.dist.barrier(device_ids=[self.device.index])

    def shard(self, batch):
        size = batch['input_ids'].shape[0]
        width, extra = divmod(size, self.count)
        start = self.rank * width + min(self.rank, extra)
        stop = start + width + (self.rank < extra)
        return {name: value[start:stop] for name, value in batch.items()}

    def synchronize_gradients(self, groups):
        """Sum already weighted gradients and retain None for globally unused parameters."""
        torch = self.torch
        found = False
        for parameters in groups:
            sizes = [parameter.numel() for parameter in parameters]
            present = [parameter.grad is not None for parameter in parameters]
            dtype = parameters[0].dtype
            missing_sizes = [size for size, used in zip(sizes, present) if not used]
            zeros = iter(torch.zeros(sum(missing_sizes), dtype=dtype,
                                     device=self.device).split(missing_sizes)) if missing_sizes else None
            local = [parameter.grad.reshape(-1) if used else next(zeros)
                     for parameter, used in zip(parameters, present)]
            flags = torch.tensor(present, dtype=dtype, device=self.device)
            flat = torch.cat([*local, flags])
            self.dist.all_reduce(flat)
            if not torch.isfinite(flat).all().item():
                return False
            gradients = flat[:-len(parameters)].split(sizes)
            present = flat[-len(parameters):].tolist()
            for parameter, gradient, used in zip(parameters, gradients, present):
                if used:
                    parameter.grad = gradient.view_as(parameter)
                    found = True
        return found


# Defer Ctrl+C until a completed operation can be checkpointed consistently.
class InterruptCheckpoint:
    def __init__(self, torch, args, distributed=None):
        self.torch = torch
        self.args = args
        self.pending = False
        self.distributed = distributed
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
        if getattr(args, 'legacy_gpu_index', None) is not None:
            self.arguments['legacy_gpu_index'] = args.legacy_gpu_index

    def __enter__(self):
        signals = (signal.SIGINT, signal.SIGTERM) if self.distributed else (signal.SIGINT,)
        self.previous_handlers = {signum: signal.getsignal(signum) for signum in signals}
        for signum in signals:
            signal.signal(signum, self.request)
        return self

    def __exit__(self, *exception):
        for signum, handler in self.previous_handlers.items():
            signal.signal(signum, handler)

    def request(self, signum, frame):
        if not self.pending:
            self.requested_phase = self.phase
        self.pending = True

    def check(self):
        pending = self.distributed.sum([int(self.pending)])[0] if self.distributed else self.pending
        if pending:
            raise KeyboardInterrupt

    def save(self):
        phase = self.phase if self.distributed else getattr(self, 'requested_phase', self.phase)
        value = dict(self.state(), resume_arguments=self.arguments, interrupted_phase=phase)
        path = self.args.output_dir / 'checkpoints' / f'checkpoint_interrupted_{phase}.pt'
        if self.distributed is None or self.distributed.primary:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_torch(self.torch, path, value)
            copy_checkpoint(path, path.parent / 'checkpoint_latest.pt')
            print(f'Interrupted during {phase}. Saved checkpoint: {path}\n'
                  f'Resume with: python experiments.py --resume "{path}"', flush=True)
        if self.distributed:
            self.distributed.barrier()
        return path


# Plan placement with the real CUDA allocator. Keep the per-batch copy path
# separate from one-time allocation and calibration.
_MIB = 2**20
_HOST_HEADROOM = 384 * _MIB
_GEMMA_CUDA_STARTUP_HEADROOM = 1024 * _MIB


def _memory_label(size):
    return f'{size / _MIB:,.0f} MiB'


def _available_ram():
    limits = []
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                limits.append(int(line.split()[1]) * 1024)
                break
    except OSError:
        try:
            limits.append(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
        except (AttributeError, OSError, ValueError):
            pass
    # A container can run out of RAM before the host does.
    try:
        cgroup = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                      if line.startswith('0::'))
        root = Path('/sys/fs/cgroup')
        group = root / cgroup.lstrip('/')
        while group != root and not (group / 'memory.current').is_file():
            group = group.parent
        for directory in (group, *group.parents):
            if directory != root and root not in directory.parents:
                break
            maximum = (directory / 'memory.max').read_text().strip()
            if maximum != 'max':
                current = int((directory / 'memory.current').read_text())
                try:
                    stats = dict(line.split() for line in (directory / 'memory.stat').read_text().splitlines())
                except OSError:
                    stats = {}
                # Clean inactive file pages, including checkpoint pages, can
                # be reclaimed under the cgroup limit.
                reclaimable = max(0, int(stats.get('inactive_file', 0))
                                  - int(stats.get('file_dirty', 0))
                                  - int(stats.get('file_writeback', 0)))
                limits.append(int(maximum) - current + reclaimable)
    except (OSError, StopIteration, ValueError):
        pass
    return max(0, min(limits)) if limits else None


def _check_ram(size, available, reason):
    if available is not None and size > available:
        raise MemoryError(f'{reason} needs {size / _MIB:,.2f} MiB of system RAM, '
                          f'with {available / _MIB:,.2f} MiB available '
                          f'(short by {size - available:,} bytes).')


def _require_ram(size, reason):
    _check_ram(size, _available_ram(), reason)


def _checkpoint_files(directory, name):
    single = directory / name
    if single.is_file():
        return [single]
    index = directory / (name + '.index.json')
    if index.is_file():
        weights = json.loads(index.read_text(encoding='utf-8'))['weight_map']
        return [directory / shard for shard in sorted(set(weights.values()))]
    return []


def _mmap_backbone(directory, family, bytes_per_weight):
    """Identify weights the Transformers loader can use without a dense RAM copy."""
    import torch
    from packaging.version import Version
    from transformers import __version__ as transformers_version

    version = Version(transformers_version)
    if version < Version('4.44.2') or Version(torch.__version__) < Version('2.1.0'):
        return None
    first_weight = 'transformer.wte.weight' if family == 'gpt2' else 'model.embed_tokens.weight'
    target = {2: torch.bfloat16, 4: torch.float32}[bytes_per_weight]
    safetensors = _checkpoint_files(directory, 'model.safetensors')
    if safetensors:
        from safetensors import safe_open

        safe_dtype = 'BF16' if target == torch.bfloat16 else 'F32'
        for index, path in enumerate(safetensors):
            with safe_open(path, framework='pt', device='cpu') as archive:
                keys = archive.keys()
                # Transformers 4.x checks the initial model parameter in the
                # first shard before assigning file-backed weights.
                if index == 0 and version.major == 4 and first_weight not in keys:
                    return None
                for key in keys:
                    dtype = archive.get_slice(key).get_dtype()
                    if dtype.startswith(('F', 'BF')) and dtype != safe_dtype:
                        return None
        return 'safetensors'

    archives = _checkpoint_files(directory, 'pytorch_model.bin')
    if not archives:
        return None
    for index, path in enumerate(archives):
        if not is_zipfile(path):
            return None
        weights = torch.load(path, map_location='meta', weights_only=True, mmap=True)
        if index == 0 and version.major == 4 and first_weight not in weights:
            return None
        if any(isinstance(tensor, torch.Tensor) and tensor.is_floating_point() and tensor.dtype != target
               for tensor in weights.values()):
            return None
    return 'PyTorch ZIP'


def _backbone_bytes(directory, family, bytes_per_weight):
    config_path = directory / 'config.json'
    if not config_path.is_file():
        return 0
    config = json.loads(config_path.read_text(encoding='utf-8'))
    vocab = config['vocab_size']
    if family == 'gpt2':
        width = config['n_embd']
        layers = config['n_layer']
        inner = config.get('n_inner') or 4 * width
        positions = config['n_positions']
        block = 4 * width**2 + 2 * width * inner + 9 * width + inner
        fixed = vocab * width + positions * width + 2 * width
    else:
        width = config['hidden_size']
        layers = config['num_hidden_layers']
        head = config.get('head_dim', width // config['num_attention_heads'])
        query = config['num_attention_heads'] * head
        kv = config['num_key_value_heads'] * head
        block = width * (2 * (query + kv) + 3 * config['intermediate_size'] + 4)
        if config.get('attention_bias', False):
            block += query + 2 * kv + width
        fixed = vocab * width + width
    if not config.get('tie_word_embeddings', True):
        fixed += vocab * width
    return (block * layers + fixed) * bytes_per_weight


def check_backbone_loading_ram(config_path, family, bytes_per_weight, *, reserve_bytes=0):
    """Check eager checkpoint loads while allowing matching disk-backed weights."""
    directory = Path(config_path)
    size = _backbone_bytes(directory, family, bytes_per_weight)
    available = _available_ram()
    if available is None or available >= size + reserve_bytes:
        return

    archive_format = _mmap_backbone(directory, family, bytes_per_weight)
    if archive_format is None:
        _check_ram(size + reserve_bytes, available, 'Eager loading of the frozen checkpoint')
    else:
        print(f'Checkpoint loading | using memory-mapped {archive_format} weights | '
              f'{size / _MIB:,.2f} MiB model, {available / _MIB:,.2f} MiB available RAM | '
              'pinned staging RAM is checked separately', flush=True)


def _checkpoint_tensors(sources, safe, embedding, tied, staged):
    import torch

    if safe:
        from safetensors import safe_open

        # The embedding goes into the first output shard even if the source
        # checkpoint puts it elsewhere. Older Transformers uses it to choose
        # between assigning mapped storage and copying the whole checkpoint.
        for path in sources:
            with safe_open(path, framework='pt', device='cpu') as archive:
                if embedding in archive.keys():
                    yield embedding, archive.get_tensor(embedding)
                    break
        else:
            raise ValueError(f'Checkpoint is missing {embedding}.')
        for path in sources:
            with safe_open(path, framework='pt', device='cpu') as archive:
                for name in archive.keys():
                    if name != embedding:
                        yield name, archive.get_tensor(name)
        return

    raw_number = 0

    def legacy_storage(storage, location):
        # Legacy torch.save files write bytes into the storage returned by
        # map_location. Use a writable disk mapping for that destination.
        nonlocal raw_number
        size = storage.nbytes()
        if not size:
            return storage
        raw_number += 1
        path = staged / f'source-storage-{raw_number:05d}'
        return torch.UntypedStorage.from_file(str(path), True, size)

    shards = []
    for path in sources:
        zipped = is_zipfile(path)
        placement = 'cpu' if zipped else legacy_storage
        shards.append(torch.load(path, map_location=placement, weights_only=True, mmap=zipped))
    first = next((shard[embedding] for shard in shards if embedding in shard), None)
    if first is None:
        raise ValueError(f'Checkpoint is missing {embedding}.')
    yield embedding, first
    for shard in shards:
        for name, tensor in shard.items():
            same_embedding = (tied and name == 'lm_head.weight' and tensor.data_ptr() == first.data_ptr()
                              and tensor.shape == first.shape and tensor.stride() == first.stride())
            if name != embedding and not same_embedding:
                yield name, tensor


def _stage_backbone(directory, staged, sources, safe, family, bytes_per_weight):
    import torch
    from safetensors.torch import save_file

    embedding = 'transformer.wte.weight' if family == 'gpt2' else 'model.embed_tokens.weight'
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    target = {2: torch.bfloat16, 4: torch.float32}[bytes_per_weight]
    pending, weight_map = {}, {}
    shard_size = total_size = shard_number = 0
    shard_limit = 128 * _MIB

    def flush():
        nonlocal shard_size, shard_number
        if pending:
            shard_number += 1
            name = f'model-{shard_number:05d}.safetensors'
            _require_ram(shard_size, f'Writing temporary weight shard {shard_number}')
            save_file(pending, staged / name, metadata={'format': 'pt'})
            weight_map.update(dict.fromkeys(pending, name))
            pending.clear()
            shard_size = 0

    for name, tensor in _checkpoint_tensors(
            sources, safe, embedding, config.get('tie_word_embeddings', True), staged):
        dtype = target if tensor.is_floating_point() else tensor.dtype
        element_size = torch.empty((), dtype=dtype, device='meta').element_size()
        size = tensor.numel() * element_size
        if shard_size + size > shard_limit:
            flush()
        if tensor.dtype == dtype and tensor.is_contiguous():
            pending[name] = tensor
        else:
            _require_ram(size, f'Staging checkpoint tensor {name}')
            converted = torch.empty(tensor.shape, dtype=dtype, device='cpu')
            converted.copy_(tensor)
            pending[name] = converted
            del converted
        shard_size += size
        total_size += size
        if name == embedding or shard_size >= shard_limit:
            flush()
    flush()
    write_json(staged / 'model.safetensors.index.json',
               {'metadata': {'total_size': total_size}, 'weight_map': weight_map})
    for name in ('config.json', 'generation_config.json'):
        path = directory / name
        if path.is_file():
            shutil.copyfile(path, staged / name)


def load_cuda_backbone(model_class, model_path, family, bytes_per_weight, **kwargs):
    """Load the model for CUDA placement, staging dtype conversions on disk when RAM is tight."""
    directory = Path(model_path)
    size = _backbone_bytes(directory, family, bytes_per_weight)
    startup_reserve = 0
    if family == 'gemma2' and size:
        import torch

        free_vram, _ = torch.cuda.mem_get_info()
        # Even filling every free GPU byte with weights leaves this much to
        # offload. Keep additional host RAM for adapter setup and staging.
        startup_reserve = max(0, size - free_vram) + _GEMMA_CUDA_STARTUP_HEADROOM
        _require_ram(startup_reserve, 'Gemma 2 CUDA startup and minimum frozen-weight offload')

    def load(path):
        model = model_class.from_pretrained(path, **kwargs)
        if startup_reserve:
            _require_ram(startup_reserve, 'Gemma 2 adapter setup and minimum frozen-weight offload')
        return model

    try:
        check_backbone_loading_ram(directory, family, bytes_per_weight, reserve_bytes=startup_reserve)
    except MemoryError:
        import torch
        from packaging.version import Version
        from transformers import __version__ as transformers_version

        safe = _checkpoint_files(directory, 'model.safetensors')
        sources = safe or _checkpoint_files(directory, 'pytorch_model.bin')
        if (Version(transformers_version) < Version('4.44.2') or Version(torch.__version__) < Version('2.1.0')
                or not sources):
            raise
    else:
        return load(model_path)

    if not safe:
        size += sum(path.stat().st_size for path in sources if not is_zipfile(path))
    roots = (directory.resolve().parent, Path.cwd())
    root = next((path for path in roots if os.access(path, os.W_OK)
                 and shutil.disk_usage(path).free >= size + 16 * _MIB), None)
    if root is None:
        raise OSError(f'Low-RAM checkpoint staging needs about {_memory_label(size)} of free disk space '
                      f'in a writable directory next to the model or in the current working directory.')
    print(f'Checkpoint loading | staging one tensor at a time into temporary safetensors | '
          f'{_memory_label(size)} disk space | {root}', flush=True)
    with TemporaryDirectory(prefix='.qpa-checkpoint-', dir=root) as temporary:
        staged = Path(temporary)
        _stage_backbone(directory, staged, sources, bool(safe), family, bytes_per_weight)
        if _mmap_backbone(staged, family, bytes_per_weight) is None:
            raise RuntimeError('The temporary checkpoint could not be memory-mapped at the requested dtype.')
        model = load(staged)
        model.config.name_or_path = str(model_path)
        model.name_or_path = str(model_path)
    return model


def generation_cache_growth(model, batch_size, extra_tokens):
    """Conservative estimate with full attention for all layers."""
    config = model.config
    width = getattr(config, 'hidden_size', None) or config.n_embd
    heads = getattr(config, 'num_attention_heads', None) or config.n_head
    layers = getattr(config, 'num_hidden_layers', None) or config.n_layer
    kv_heads = getattr(config, 'num_key_value_heads', None) or heads
    head_dim = getattr(config, 'head_dim', None) or width // heads
    return 2 * batch_size * extra_tokens * layers * kv_heads * head_dim * next(model.parameters()).element_size()


def _tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _spread_order(count):
    """Prefer spaced-out resident blocks and keep smaller placements nested."""
    order = []
    for parity in (1, 0):
        indices = range(parity, count, 2)
        gaps = [(-1, len(indices))] if indices else []
        while gaps:
            left, right = gaps.pop(0)
            middle = (left + right) // 2
            order.append(indices[middle])
            gaps.extend((a, b) for a, b in ((left, middle), (middle, right)) if b - a > 1)
            gaps.sort(key=lambda pair: pair[0] - pair[1])
    return order


def _projection_math(torch, x, weight, bias, conv1d):
    if conv1d:
        return torch.addmm(bias, x.reshape(-1, x.shape[-1]), weight).view(
            *x.shape[:-1], weight.shape[-1])
    return torch.nn.functional.linear(x, weight, bias)


def _projection_autograd(torch):
    class FrozenProjection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, placement, entry):
            weight, bias = placement.projection_weights(entry)
            output = _projection_math(torch, x, weight, bias, entry.conv1d)
            ctx.placement = placement
            ctx.entry = entry
            ctx.input_dtype = x.dtype
            ctx.compute_dtype = output.dtype
            return output

        @staticmethod
        def backward(ctx, grad):
            weight, _ = ctx.placement.projection_weights(ctx.entry, backward=True)
            # Native autocast linear accumulates its input gradient at the
            # forward GEMM dtype before converting back to the input dtype.
            with torch.autocast(device_type=grad.device.type, enabled=False):
                matrix = weight.T if ctx.entry.conv1d else weight
                flat = grad.reshape(-1, grad.shape[-1]).to(ctx.compute_dtype)
                grad_input = flat.mm(matrix.to(ctx.compute_dtype))
                grad_input = grad_input.reshape(*grad.shape[:-1], matrix.shape[-1])
            return grad_input.to(ctx.input_dtype), None, None

    return FrozenProjection.apply


class _OffloadProjection:
    def __init__(self, module, block, conv1d, offset):
        self.module = module
        self.block = block
        self.segment = 0
        self.conv1d = conv1d
        self.original_forward = module.forward
        self.parts = []
        for name in ('weight', 'bias'):
            tensor = getattr(module, name)
            if tensor is not None:
                end = offset + tensor.numel()
                self.parts.append((name, offset, end, tensor.shape))
                offset = end
        self.end = offset

    def view(self, flat, part, offset=0):
        _, start, end, shape = part
        return flat[start - offset:end - offset].view(shape)


def _pinned_allocation_bytes(size):
    # PyTorch's CUDA host allocator can round requests up to a power of two.
    return 1 << (size - 1).bit_length() if size else 0


def _pinned_segments(entries, itemsize):
    """Group whole projections into a small number of tightly packed pinned allocations."""
    offsets = [0, *(entry.end for entry in entries)]
    best = [(0, [])]
    for end in range(1, len(offsets)):
        candidates = []
        for start in range(end):
            size = _pinned_allocation_bytes((offsets[end] - offsets[start]) * itemsize)
            overhead = 4 * _MIB if start else 0
            cost, groups = best[start]
            candidates.append((cost + size + overhead, groups + [(start, end)]))
        best.append(min(candidates, key=lambda candidate: (candidate[0], len(candidate[1]))))
    segments = []
    for index, (start, end) in enumerate(best[-1][1]):
        segments.append((offsets[start], offsets[end]))
        for entry in entries[start:end]:
            entry.segment = index
    return segments


class CudaBlockPlacement:
    """Keep frozen CUDA blocks resident and stream the rest from CPU memory."""

    def __init__(self, torch, model, base, family, device, conv1d_type):
        self.torch = torch
        self.model = model
        self.device = device
        self.blocks = list(base.transformer.h if family == 'gpt2' else base.model.layers)
        self.order = _spread_order(len(self.blocks))
        self.entries = []
        self.sizes = []
        self.pinned = {}
        self.host_pool = {}
        # Gemma's CPU checkpoint tensors can be file backed. Retain their
        # original storage instead of duplicating streamed blocks in pinned RAM.
        self.pageable_sources = {} if family == 'gemma2' else None
        self.pageable = set()
        self.resident = set()
        self.slots = []
        self.hooks = []
        self.plans = {}
        self.active = None
        self.applied = False
        self.copy_stream = None
        self.projection_apply = _projection_autograd(torch)
        modules = list(model.modules())
        references = {}
        for module in modules:
            for parameter in module._parameters.values():
                if parameter is not None:
                    key = id(parameter)
                    references[key] = references.get(key, 0) + 1

        movable = set()
        dtypes = set()
        for index, block in enumerate(self.blocks):
            projections = []
            offset = 0
            for module in block.modules():
                if type(module) not in (torch.nn.Linear, conv1d_type):
                    continue
                parameters = list(module.parameters(recurse=False))
                if any(p.requires_grad or references[id(p)] != 1 for p in parameters):
                    continue
                entry = _OffloadProjection(module, index, type(module) is conv1d_type, offset)
                projections.append(entry)
                offset = entry.end
                movable.update(map(id, parameters))
                dtypes.update(p.dtype for p in parameters)
            self.entries.append(projections)
            self.sizes.append(offset)
        if len(dtypes) != 1 or any(size == 0 for size in self.sizes):
            raise RuntimeError('CUDA block offload requires a common weight dtype and frozen '
                               'linear projections in each transformer block.')

        self.dtype = dtypes.pop()
        self.element_size = torch.empty((), dtype=self.dtype).element_size()
        self.block_bytes = [size * self.element_size for size in self.sizes]
        self.slot_bytes = max(self.block_bytes)
        self.host_segments = [_pinned_segments(entries, self.element_size) for entries in self.entries]
        self.fixed_bytes = sum(_tensor_bytes(p) for p in model.parameters() if id(p) not in movable)
        props = torch.cuda.get_device_properties(device)
        self.margin = max(96 * _MIB, props.total_memory // 50)
        self.max_slots = (1 if self.pageable_sources is not None
                          or getattr(props, 'async_engine_count', 1) == 0 else 2)
        free, total = torch.cuda.mem_get_info(device)
        self.needs_streaming = self.fixed_bytes + sum(self.block_bytes) + self.margin > free
        available_ram = _available_ram()
        ram_status = _memory_label(available_ram) if available_ram is not None else 'unknown'
        print(f'CUDA placement | {props.name} | compute {props.major}.{props.minor} | '
              f'{props.multi_processor_count} SMs | VRAM {_memory_label(free)} free of '
              f'{_memory_label(total)} | available system RAM {ram_status} | '
              f'base projections {str(self.dtype).split(".")[-1]} | '
              f'{len(self.blocks)} blocks | '
              f'{_memory_label(self.fixed_bytes + sum(self.block_bytes))} parameters', flush=True)
        if self.fixed_bytes + self.slot_bytes + self.margin > free:
            raise RuntimeError('Insufficient GPU memory for fixed tensors and one frozen-weight buffer.')

        # Cache conversions so the token embedding and tied output head keep
        # sharing storage even when PyTorch replaces the Parameter objects.
        moved = {}

        def move_fixed(tensor):
            if id(tensor) in movable:
                return tensor
            if id(tensor) not in moved:
                moved[id(tensor)] = tensor.to(device)
            return moved[id(tensor)]

        try:
            model._apply(move_fixed)
        except torch.cuda.OutOfMemoryError as error:
            raise RuntimeError('Insufficient GPU memory for embeddings, adapters, and fixed buffers.') from error

    def _budget(self):
        cuda = self.torch.cuda
        cuda.synchronize(self.device)
        cuda.empty_cache()
        free, _ = cuda.mem_get_info(self.device)
        allocated = (sum(self.block_bytes[i] for i in self.resident)
                     + len(self.slots) * self.slot_bytes)
        return free + allocated - self.margin

    def park_optimizer(self, optimizer):
        """Release GPU optimizer state while a streamed model is evaluated."""
        if not (self.pinned or self.pageable):
            return
        entries = [(state, name, value) for state in optimizer.state.values()
                   for name, value in state.items()
                   if isinstance(value, self.torch.Tensor) and value.device.type == 'cuda']
        size = sum(_tensor_bytes(value) for _, _, value in entries)
        if not size:
            return
        try:
            _require_ram(size, 'Parking optimizer state for evaluation')
            parked = [self.torch.empty_like(value, device='cpu') for _, _, value in entries]
        except (RuntimeError, MemoryError):
            print('CUDA placement | keeping optimizer state in VRAM due to limited system RAM',
                  flush=True)
            return
        for (state, name, value), host in zip(entries, parked):
            host.copy_(value)
            state[name] = host
        print(f'CUDA placement | evaluation parked {_memory_label(size)} of optimizer state in RAM',
              flush=True)

    def optimizer_reserve(self, optimizer, parameters):
        reserve = 0
        for parameter in parameters:
            state = optimizer.state.get(parameter)
            if state:
                reserve += sum(_tensor_bytes(value) for value in state.values()
                               if isinstance(value, self.torch.Tensor) and value.device.type == 'cpu')
            else:
                reserve += 2 * _tensor_bytes(parameter)
        return reserve

    def restore_optimizer(self, optimizer):
        size = 0
        for state in optimizer.state.values():
            for name, value in state.items():
                if isinstance(value, self.torch.Tensor) and value.device.type == 'cpu':
                    state[name] = value.to(self.device)
                    size += _tensor_bytes(value)
        if size:
            print(f'CUDA placement | training restored {_memory_label(size)} of optimizer state to VRAM',
                  flush=True)

    def _install_hooks(self):
        if self.hooks:
            return
        for index, block in enumerate(self.blocks):
            self.hooks.append(block.register_forward_pre_hook(self._forward_hook(index)))
            self.hooks.append(block.register_full_backward_pre_hook(self._backward_hook(index)))

    def _forward_hook(self, index):
        def visit(module, inputs):
            self._visit(index, 1)
        return visit

    def _backward_hook(self, index):
        def visit(module, grad_output):
            self._visit(index, -1)
        return visit

    def _assign(self, entry, name, tensor):
        entry.module._parameters[name] = self.torch.nn.Parameter(tensor, requires_grad=False)

    def _remember_cpu_sources(self, index):
        if index not in self.pageable_sources:
            sources = []
            for entry in self.entries[index]:
                for part in entry.parts:
                    tensor = getattr(entry.module, part[0]).detach()
                    if tensor.device.type != 'cpu':
                        raise RuntimeError('Gemma 2 pageable offload requires CPU checkpoint weights.')
                    sources.append((entry, part, tensor))
            self.pageable_sources[index] = sources
        return self.pageable_sources[index]

    def _offload(self, index):
        if index in self.pinned or index in self.pageable:
            return

        def streamed_forward(entry):
            def forward(x=None, *, input=None):
                x = input if x is None else x
                if self.torch.is_grad_enabled() and x.requires_grad:
                    return self.projection_apply(x, self, entry)
                weight, bias = self.projection_weights(entry)
                return _projection_math(self.torch, x, weight, bias, entry.conv1d)
            return forward

        if self.pageable_sources is not None:
            for entry, part, tensor in self._remember_cpu_sources(index):
                self._assign(entry, part[0], tensor)
            self.pageable.add(index)
        else:
            self._pin_block(index)
        for entry in self.entries[index]:
            entry.module.forward = streamed_forward(entry)

    def _pin_block(self, index):
        torch = self.torch
        segments = self.host_segments[index]
        sizes = [end - start for start, end in segments]
        reuse = {size: len(self.host_pool.get(size, ())) for size in sizes}
        needed = 0
        for size in sizes:
            if reuse[size]:
                reuse[size] -= 1
            else:
                needed += _pinned_allocation_bytes(size * self.element_size)
        if needed:
            _require_ram(needed + _HOST_HEADROOM,
                         f'Preallocating pinned RAM for block {index + 1} including '
                         f'{_memory_label(_HOST_HEADROOM)} of system headroom')
        pieces = []
        try:
            for size in sizes:
                available = self.host_pool.get(size)
                piece = (available.pop() if available else
                         torch.empty(size, device='cpu', dtype=self.dtype, pin_memory=True))
                pieces.append(piece)
        except (RuntimeError, MemoryError) as error:
            for piece in pieces:
                self.host_pool.setdefault(piece.numel(), []).append(piece)
            raise MemoryError(f'Cannot preallocate {_memory_label(needed)} of '
                              f'pinned RAM for block {index + 1}. Free system RAM or check the '
                              'CUDA pinned-memory limit.') from error

        for entry in self.entries[index]:
            offset = segments[entry.segment][0]
            piece = pieces[entry.segment]
            for part in entry.parts:
                name = part[0]
                view = entry.view(piece, part, offset)
                view.copy_(getattr(entry.module, name).detach())
                self._assign(entry, name, view)
        self.pinned[index] = pieces

    def _keep_resident(self, index):
        if index in self.resident:
            return
        flat = self.torch.empty(self.sizes[index], device=self.device, dtype=self.dtype)
        pieces = self.pinned.get(index)
        if self.pageable_sources is not None:
            self._copy_block(index, flat, non_blocking=False)
        elif pieces is None:
            for entry in self.entries[index]:
                for part in entry.parts:
                    entry.view(flat, part).copy_(getattr(entry.module, part[0]).detach())
        else:
            self._copy_block(index, flat, non_blocking=False)
        for entry in self.entries[index]:
            for part in entry.parts:
                self._assign(entry, part[0], entry.view(flat, part))
            entry.module.forward = entry.original_forward
        self.pinned.pop(index, None)
        self.pageable.discard(index)
        if pieces is not None:
            for piece in pieces:
                self.host_pool.setdefault(piece.numel(), []).append(piece)
        self.resident.add(index)

    def _copy_block(self, index, destination, *, non_blocking):
        if self.pageable_sources is not None:
            for entry, part, source in self._remember_cpu_sources(index):
                # Complete each copy before reusing any pageable host storage.
                entry.view(destination, part).copy_(source, non_blocking=False)
            return
        for (start, end), source in zip(self.host_segments[index], self.pinned[index]):
            destination[start:end].copy_(source, non_blocking=non_blocking)

    def _configure(self, count, slot_count):
        torch = self.torch
        if self.applied and len(self.resident) == count and len(self.slots) == slot_count:
            return
        self.applied = False
        torch.cuda.synchronize(self.device)
        target = set(self.order[:count])
        # Release staging before changing residency so old and new buffers
        # never compete for VRAM.
        self.slots.clear()
        for index in sorted(self.resident - target):
            self._offload(index)
            self.resident.remove(index)
        # Promote the chosen resident blocks before setting up streamed blocks.
        for index in sorted(target):
            self._keep_resident(index)
        streams = [index for index in range(len(self.blocks)) if index not in target]
        for index in streams:
            self._offload(index)
        if streams:
            self._install_hooks()
            if self.copy_stream is None:
                self.copy_stream = torch.cuda.Stream(device=self.device)
            for _ in range(slot_count):
                self.slots.append(dict(index=None, ready=torch.cuda.Event(), waited=False,
                                       tensor=torch.empty(self.slot_bytes // self.element_size,
                                                          device=self.device, dtype=self.dtype)))
        else:
            for hook in self.hooks:
                hook.remove()
            self.hooks.clear()
        self.forward_next = {index: next((i for i in streams if i > index), None)
                             for index in range(len(self.blocks))}
        self.backward_next = {index: next((i for i in reversed(streams) if i < index), None)
                              for index in range(len(self.blocks))}
        self.applied = True

    def _enqueue(self, index, current, direction):
        if index is None:
            return None
        for slot in self.slots:
            if slot['index'] == index:
                return slot
        choices = [slot for slot in self.slots if slot['index'] != current or current is None]
        if not choices:
            return None

        def eviction_priority(slot):
            old = slot['index']
            if old is None:
                return (2, 0)
            distance = direction * (old - index)
            return (int(distance < 0), abs(distance))

        slot = max(choices, key=eviction_priority)
        cuda = self.torch.cuda
        compute = cuda.current_stream(self.device)
        with cuda.stream(self.copy_stream):
            if slot['index'] is not None:
                self.copy_stream.wait_stream(compute)
            self._copy_block(index, slot['tensor'], non_blocking=True)
            slot['ready'].record(self.copy_stream)
        slot['index'] = index
        slot['waited'] = False
        return slot

    def _wait(self, slot):
        if not slot['waited']:
            self.torch.cuda.current_stream(self.device).wait_event(slot['ready'])
            slot['waited'] = True

    def _visit(self, index, direction):
        if not self.slots:
            return
        if index in self.pinned or index in self.pageable:
            slot = self._enqueue(index, None, direction)
            self._wait(slot)
        next_block = (self.forward_next if direction == 1 else self.backward_next)[index]
        self._enqueue(next_block, index, direction)

    def projection_weights(self, entry, backward=False):
        # Normally the block hook has already queued the transfer. Fall back
        # to fetching here for a projection invoked outside a normal block pass.
        slot = next((slot for slot in self.slots if slot['index'] == entry.block), None)
        if slot is None:
            slot = self._enqueue(entry.block, None, -1 if backward else 1)
        self._wait(slot)
        tensors = [entry.view(slot['tensor'], part) for part in entry.parts]
        return tensors[0], tensors[1] if len(tensors) == 2 else None

    def _candidate(self, budget, maximum=None, slot_limit=None):
        count = len(self.blocks)
        maximum = count if maximum is None else maximum
        if maximum == count and sum(self.block_bytes) <= budget:
            return count, 0
        # Two buffers overlap a copy with a streamed block. Use one when VRAM
        # only permits one, or when resident blocks can separate streamed ones.
        used = 0
        resident = 0
        while resident < min(count - 1, maximum):
            following = self.block_bytes[self.order[resident]]
            if used + following + self.slot_bytes > budget:
                break
            used += following
            resident += 1
        if budget < self.slot_bytes:
            raise RuntimeError('CUDA placement cannot fit a frozen-weight buffer and the '
                               'requested workload. Reduce the sequence length or batch size.')
        streams = set(range(count)) - set(self.order[:resident])
        # A single slot already allows overlap when every streamed block is
        # separated by a resident block in the execution order.
        adjacent = any(index + 1 in streams for index in streams)
        slot_limit = self.max_slots if slot_limit is None else slot_limit
        if slot_limit == 2 and adjacent and budget >= 2 * self.slot_bytes:
            while resident and used + 2 * self.slot_bytes > budget:
                resident -= 1
                used -= self.block_bytes[self.order[resident]]
            return resident, 2
        return resident, 1

    def _run_probe(self, probe):
        import numpy as np

        torch = self.torch
        rng = capture_rng(torch, np, True)
        # The existing adapters expose the last forward's factors for
        # checkpointing. Calibration must leave that snapshot intact.
        names = ('generated_weights', 'generated_weights_A', 'generated_weights_B', '_materialized_lora')
        snapshots = [(module, {name: module.__dict__[name] for name in names
                               if name in module.__dict__}) for module in self.model.modules()]
        try:
            probe()
            torch.cuda.synchronize(self.device)
        finally:
            for module, snapshot in snapshots:
                for name in names:
                    if name in snapshot:
                        module.__dict__[name] = snapshot[name]
                    else:
                        module.__dict__.pop(name, None)
            restore_rng(torch, np, rng, True)

    def activate(self, phase, shape, probe, reserve_bytes=0):
        """Find a fitting per-phase placement before running real work."""
        torch = self.torch
        cached = self.plans.get(phase)
        covered = cached is not None and all(a <= b for a, b in zip(shape, cached[0]))
        if covered and phase == self.active:
            return
        budget = self._budget() - reserve_bytes
        placement_limit = math.inf
        maximum = None
        slot_limit = self.max_slots
        runtime_bytes = 0
        if covered:
            runtime_bytes = cached[1]
        else:
            # Probe with the maximum affordable residency, then reduce it only
            # if the real forward/backward peak needs more room.
            print(f'CUDA placement | calibrating {phase} | workload {shape}', flush=True)

        while True:
            count, slots = self._candidate(min(budget - runtime_bytes, placement_limit),
                                           maximum, slot_limit)
            try:
                self._configure(count, slots)
                if not covered:
                    torch.cuda.synchronize(self.device)
                    torch.cuda.reset_peak_memory_stats(self.device)
                    before = torch.cuda.memory_allocated(self.device)
                    self._run_probe(probe)
                    runtime_bytes = max(runtime_bytes, torch.cuda.max_memory_allocated(self.device) - before)
            except RuntimeError as error:
                message = str(error)
                # cuBLAS uses its own allocation error when it cannot create
                # a handle or allocate resources during the forward/backward.
                if (not isinstance(error, torch.cuda.OutOfMemoryError)
                        and 'CUBLAS_STATUS_ALLOC_FAILED' not in message):
                    raise
                # Release the exception traceback and its transient tensors
                # before trying a smaller placement.
                failed = True
                oom_reason = message.partition('\n')[0]
            except MemoryError:
                if slots != 2:
                    raise
                slot_limit = 1
                maximum = None
                print(f'CUDA placement | {phase} trying one staging slot to reduce pinned RAM',
                      flush=True)
                continue
            else:
                failed = False
            if failed:
                if not count and slots <= 1:
                    raise RuntimeError(f'CUDA cannot fit {phase} workload {shape} even with '
                                       'all possible weights offloaded. Reduce the microbatch, '
                                       f'evaluation batch, or sequence length. {oom_reason}')
                torch.cuda.empty_cache()
                attempted_bytes = (sum(self.block_bytes[index] for index in self.order[:count])
                                   + slots * self.slot_bytes)
                # Exchanging a resident block for a staging slot can keep
                # the same footprint. Cap the weights separately from activations.
                placement_limit = attempted_bytes - 1
                if count:
                    maximum = count - 1
                print(f'CUDA placement | {phase} exceeded VRAM with {count} resident blocks and '
                      f'{slots} staging slots | {oom_reason} | trying fewer resident weights',
                      flush=True)
                continue
            if not covered:
                budget = min(budget, self._budget() - reserve_bytes)
                fitted = self._candidate(min(budget - runtime_bytes, placement_limit),
                                         maximum, slot_limit)
                if fitted != (count, slots):
                    maximum = min(count, fitted[0])
                    continue
                self.plans[phase] = (shape, runtime_bytes)
            break

        self.active = phase
        offloaded = len(self.pinned) + len(self.pageable)
        resident_size = sum(self.block_bytes[index] for index in self.resident)
        staging_size = len(self.slots) * self.slot_bytes
        pinned_size = sum(_pinned_allocation_bytes(_tensor_bytes(piece))
                          for pieces in self.pinned.values() for piece in pieces)
        cached_host_size = sum(_pinned_allocation_bytes(size * self.element_size) * len(pieces)
                               for size, pieces in self.host_pool.items())
        if self.pageable_sources is not None:
            host_memory = f'pageable CPU weights {_memory_label(sum(self.block_bytes[i] for i in self.pageable))}'
        else:
            host_memory = (f'pinned RAM up to {_memory_label(pinned_size + cached_host_size)} '
                           f'({_memory_label(cached_host_size)} reserved for reuse)')
        print(f'CUDA placement | {phase} | {len(self.resident)}/{len(self.blocks)} blocks resident '
              f'| {offloaded} streamed | {len(self.slots)} staging slots | '
              f'block weights in VRAM {_memory_label(resident_size + staging_size)} '
              f'| {host_memory} | measured workload peak '
              f'{_memory_label(runtime_bytes)} above placement | VRAM headroom '
              f'{_memory_label(self.margin)}', flush=True)
