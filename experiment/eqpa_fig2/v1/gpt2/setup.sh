#!/bin/bash
# Run ONCE on the Nano4 LOGIN node, from this folder: bash setup.sh
# Makes ./.venv = the LoRA env "lora39" plus TorchQuantum 0.1.7 and Qiskit
# (versions from the authors' README), puts the GPT-2 weights in data/, and tests the imports.
# Safe to re-run. It does not change lora39 (everything new goes into ./.venv).
set -euo pipefail
cd "$(dirname "$0")"
# Python venv on top of the LoRA conda env "lora39" (inherits its exact packages via
# --system-site-packages). No conda commands, so no Anaconda Terms-of-Service prompt.
BASE="$HOME/miniconda3/envs/lora39/bin/python"
if [ ! -x "$BASE" ]; then echo "lora39 not found at $BASE (run the LoRA job's setup.sh first)"; exit 1; fi
[ -x .venv/bin/python ] || "$BASE" -m venv --system-site-packages .venv
source .venv/bin/activate

# TorchQuantum 0.1.7, as in the authors' README. --no-deps so it cannot pull a different torch.
python -m pip install -q torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -q -c constraints.txt qiskit==0.45.0 qiskit_ibm_runtime==0.16.0 qiskit-aer==0.13.0 \
    torchpack opt_einsum matplotlib tqdm pathos pylatexenc
# The release tarball (113 KB, from github.com/mit-han-lab/torchquantum v0.1.7) ships in this folder.
if [ ! -d torchquantum ]; then
    [ -f torchquantum-0.1.7.tar.gz ] || wget -q https://github.com/mit-han-lab/torchquantum/releases/download/v0.1.7/torchquantum-0.1.7.tar.gz
    tar -xzf torchquantum-0.1.7.tar.gz && mv torchquantum-0.1.7 torchquantum
fi
python -m pip install -q --no-deps --editable ./torchquantum

# GPT-2 weights: reuse the LoRA job's copy if it is there, otherwise download (548 MB).
OLD="$HOME/work/charlie_gpt2_lora/data/gpt2/pytorch_model.bin"
if [ ! -f data/gpt2/pytorch_model.bin ] && [ -f "$OLD" ]; then cp "$OLD" data/gpt2/; fi
bash get_data.sh

python - <<'PY'
import torch, transformers, datasets, numpy, qiskit, torchquantum as tq
print('torch', torch.__version__, '| cuda build', torch.version.cuda, '| transformers', transformers.__version__,
      '| datasets', datasets.__version__, '| numpy', numpy.__version__, '| qiskit', qiskit.__version__,
      '| torchquantum', tq.__version__)
dev = tq.QuantumDevice(n_wires=2)
print('torchquantum OK:', dev.get_states_1d().shape)
PY
echo "Setup done. Next: sbatch job_quick.sbatch"
