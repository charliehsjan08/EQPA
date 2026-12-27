"""LAPTOP TESTING ONLY. Never used on the cluster.

src/train.py requires CUDA (it calls .cuda(), torch.cuda.synchronize(), ...). To test the
whole pipeline on a laptop without an NVIDIA GPU, without editing train.py, this shim makes
the CUDA calls no-ops on CPU tensors and then runs train.py unchanged.

Usage (via run.py):  python run.py --quick --cpu-shim
"""
import runpy
import sys

import torch
import torch._dynamo  # build dynamo's torch-function table BEFORE patching, or it trips over the shims

_noop = lambda *args, **kwargs: None
torch.cuda.is_available = lambda: True
torch.cuda.set_device = _noop
torch.cuda.manual_seed_all = _noop
torch.cuda.synchronize = _noop
torch.cuda.reset_peak_memory_stats = _noop
torch.cuda.max_memory_allocated = lambda *args, **kwargs: 0
torch.cuda.get_device_name = lambda *args, **kwargs: 'CPU (tools/cpu_shim.py)'
torch.cuda.get_rng_state_all = lambda: []
torch.cuda.set_rng_state_all = _noop
torch.Tensor.cuda = lambda self, *args, **kwargs: self
torch.nn.Module.cuda = lambda self, *args, **kwargs: self

script = sys.argv[1]
sys.argv = sys.argv[1:]  # train.py sees its own name as argv[0]
runpy.run_path(script, run_name='__main__')
