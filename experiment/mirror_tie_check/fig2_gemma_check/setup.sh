#!/bin/bash
# Run ONCE on the Nano4 LOGIN node, from this folder (needs internet):
#
#     read -s -p "HF token: " T; echo; HF_TOKEN="$T" bash setup.sh 2>&1 | tee logs/setup.log | tail -n 25; unset T
#
# 1) ./.venv = the LoRA env "lora39" + transformers 4.44.2 + TorchQuantum 0.1.7 (no conda commands);
# 2) data/gemma-2b: linked to the copy already downloaded for ../eqpa_fig2/gemma (downloaded only if missing);
# 3) data/gemma-2-2b: downloaded (about 10 GB). Gemma 2 is gated separately: accept its licence on
#    huggingface.co/google/gemma-2-2b first. The token is read from $HF_TOKEN only, never written to disk.
# 4) checks both models' shapes and the imports offline. Safe to re-run.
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
OLD="$HOME/work/eqpa_fig2/gemma/data/gemma-2b"
if [ ! -e data/gemma-2b ] && ls "$OLD"/*.safetensors >/dev/null 2>&1; then
    ln -s "$OLD" data/gemma-2b && echo "linked data/gemma-2b -> $OLD"
fi
for repo in gemma-2b gemma-2-2b; do
    if ! ls data/$repo/*.safetensors >/dev/null 2>&1; then
        if [ -z "${HF_TOKEN:-}" ]; then echo "Set HF_TOKEN first (see the top of this file), then re-run."; exit 1; fi
        REPO=$repo python - <<'PY'
import os
from huggingface_hub import snapshot_download
repo = os.environ['REPO']
path = snapshot_download('google/' + repo, local_dir='data/' + repo, token=os.environ['HF_TOKEN'],
                         allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'])
print('downloaded to', path)
PY
    fi
done
python - <<'PY'
import pathlib
import torch, transformers, torchquantum as tq
from transformers import AutoConfig, AutoTokenizer
print('torch', torch.__version__, '| transformers', transformers.__version__, '| torchquantum', tq.__version__)
want = {'gemma-2b': ('gemma', 256000, 2048), 'gemma-2-2b': ('gemma2', 256000, 2304)}
for name, shape in want.items():
    cfg = AutoConfig.from_pretrained('data/' + name, local_files_only=True)
    tok = AutoTokenizer.from_pretrained('data/' + name, local_files_only=True)
    got = (cfg.model_type, cfg.vocab_size, cfg.hidden_size)
    gb = sum(p.stat().st_size for p in pathlib.Path('data/' + name).glob('*.safetensors')) / 1e9
    print('{:11s} {} | layers {} | weights {:.2f} GB | tokens {}'.format(name, got, cfg.num_hidden_layers, gb,
                                                                          tok('hello world')['input_ids']))
    assert got == shape, 'unexpected config for ' + name
PY
echo "Setup done. Next: see README.md (quick test, then the pack job)."
