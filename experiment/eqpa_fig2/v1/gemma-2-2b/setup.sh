#!/bin/bash
# Run ONCE on the Nano4 LOGIN node, from this folder (needs internet):
#
#     read -s -p "HF token: " HF_TOKEN; export HF_TOKEN; echo
#     bash setup.sh
#
# 1) ./.venv = the LoRA env "lora39" + transformers 4.44.2 (Gemma support) + TorchQuantum 0.1.7 + Qiskit
#    (no conda commands, so no Anaconda Terms-of-Service prompt; lora39 itself is not changed);
# 2) data/gemma-2-2b: linked to the copy downloaded for ~/work/fig2_gemma_check (no token needed then);
#    otherwise downloaded (~10 GB; licence at huggingface.co/google/gemma-2-2b, token read from $HF_TOKEN only).
# 3) tests the imports and loads the Gemma config + tokenizer offline. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"
BASE="$HOME/miniconda3/envs/lora39/bin/python"
if [ ! -x "$BASE" ]; then echo "lora39 not found at $BASE"; exit 1; fi
[ -x .venv/bin/python ] || "$BASE" -m venv --system-site-packages .venv
source .venv/bin/activate

python -m pip install -q -c constraints.txt transformers==4.44.2 "tokenizers>=0.19,<0.20" safetensors \
    qiskit==0.45.0 qiskit_ibm_runtime==0.16.0 qiskit-aer==0.13.0 torchpack opt_einsum matplotlib tqdm pathos pylatexenc
if [ ! -d torchquantum ]; then
    tar -xzf torchquantum-0.1.7.tar.gz && mv torchquantum-0.1.7 torchquantum
fi
python -m pip install -q --no-deps --editable ./torchquantum

mkdir -p data
OLD="$HOME/work/fig2_gemma_check/data/gemma-2-2b"
if [ ! -e data/gemma-2-2b ] && ls "$OLD"/*.safetensors >/dev/null 2>&1; then
    ln -s "$OLD" data/gemma-2-2b && echo "linked data/gemma-2-2b -> $OLD"
fi
if ! ls data/gemma-2-2b/*.safetensors >/dev/null 2>&1; then
    if [ -z "${HF_TOKEN:-}" ]; then
        echo "Set HF_TOKEN first (see the top of this file), then re-run."; exit 1
    fi
    python - <<'PY'
import os
from huggingface_hub import snapshot_download
path = snapshot_download('google/gemma-2-2b', local_dir='data/gemma-2-2b', token=os.environ['HF_TOKEN'],
                         allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'])
print('downloaded to', path)
PY
fi
python - <<'PY'
import json, pathlib
import torch, transformers, datasets, numpy, qiskit, torchquantum as tq
from transformers import AutoConfig, AutoTokenizer
print('torch', torch.__version__, '| transformers', transformers.__version__, '| datasets', datasets.__version__,
      '| numpy', numpy.__version__, '| qiskit', qiskit.__version__, '| torchquantum', tq.__version__)
cfg = AutoConfig.from_pretrained('data/gemma-2-2b', local_files_only=True)
tok = AutoTokenizer.from_pretrained('data/gemma-2-2b', local_files_only=True)
print('gemma config:', cfg.model_type, 'vocab', cfg.vocab_size, 'hidden', cfg.hidden_size, 'layers', cfg.num_hidden_layers)
assert (cfg.vocab_size, cfg.hidden_size) == (256000, 2304), 'expected google/gemma-2-2b (256000 x 2304)'
print('tokenizer OK:', tok('hello world')['input_ids'])
print('torchquantum OK:', tq.QuantumDevice(n_wires=2).get_states_1d().shape)
sizes = sum(p.stat().st_size for p in pathlib.Path('data/gemma-2-2b').glob('*.safetensors'))
print('weights: {:.2f} GB'.format(sizes / 1e9))
PY
echo "Setup done. Next: sbatch job_quick.sbatch"
