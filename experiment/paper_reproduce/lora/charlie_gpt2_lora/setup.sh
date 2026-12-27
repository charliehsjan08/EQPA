#!/bin/bash
# Run ONCE on the Nano4 LOGIN node, from this folder: bash setup.sh
# Creates the conda env "lora39", installs the pinned packages, downloads the GPT-2 weights,
# and smoke-tests the imports. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"
ENV=lora39

if [ ! -d "$HOME/miniconda3" ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
    bash /tmp/mc.sh -b -p "$HOME/miniconda3"
fi
source "$HOME/miniconda3/etc/profile.d/conda.sh"
# conda-forge only, so conda does not stop at the Anaconda Terms-of-Service prompt
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.9.13
conda activate "$ENV"

# torch 2.5.1 + CUDA 12.1 = the reference run's build; it includes H200 (sm_90) kernels
# and runs on the CUDA 13 / driver 580 nodes.
python -m pip install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -q -r requirements.txt

bash get_data.sh

python - <<'PY'
import torch, transformers, datasets, numpy
print('torch', torch.__version__, '| cuda build', torch.version.cuda, '| transformers', transformers.__version__,
      '| datasets', datasets.__version__, '| numpy', numpy.__version__)
from transformers import GPT2Tokenizer
tok = GPT2Tokenizer.from_pretrained('data/gpt2', local_files_only=True)
print('tokenizer OK:', tok('hello world')['input_ids'])
PY
echo "Setup done. Next: sbatch -p dev -t 00:30:00 job.sbatch --quick"
