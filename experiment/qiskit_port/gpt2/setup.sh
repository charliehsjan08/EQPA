#!/bin/bash
# Run ONCE on the Nano4 LOGIN node, from this folder: bash setup.sh
# The Qiskit port reuses the finished EQPA v1 job folder ~/work/eqpa_fig2/gpt2:
#   .venv  -> its Python env (lora39 + Qiskit 0.45.0 + Qiskit Aer 0.13.0 + TorchQuantum 0.1.7)
#   data   -> its WikiText-2 copy and GPT-2 weights
# Nothing is downloaded and nothing in ~/work/eqpa_fig2 is changed.
# TorchQuantum is used only by tools/check_qiskit.py, to compare against the original circuits.
set -euo pipefail
cd "$(dirname "$0")"
OLD="$HOME/work/eqpa_fig2/gpt2"
for item in .venv data; do
    if [ ! -e "$item" ]; then
        [ -e "$OLD/$item" ] || { echo "Missing $OLD/$item (the EQPA v1 folder). Stop."; exit 1; }
        ln -s "$OLD/$item" "$item" && echo "linked $item -> $OLD/$item"
    fi
done
mkdir -p logs
export VIRTUAL_ENV="$OLD/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
export PYTHONPATH="$OLD/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import sys, torch, transformers, qiskit, qiskit_aer, torchquantum
print('python', sys.executable)
print('torch', torch.__version__, '| transformers', transformers.__version__, '| qiskit', qiskit.__version__,
      '| qiskit-aer', qiskit_aer.__version__, '| torchquantum (reference only)', torchquantum.__version__)
sys.path.insert(0, 'qpa_src')
from qiskit_circuits import AerProbabilityRunner
import numpy as np
p = AerProbabilityRunner('E1', 4, 2).probabilities(np.zeros((1, 14)))[0]
print('Qiskit Aer OK: E1 circuit at theta=0 gives uniform p =', np.allclose(p, 1 / 16))
PY
echo "Setup done. Next: Q=\$(sbatch --parsable job_quick.sbatch); sbatch --dependency=afterok:\$Q job_pack.sbatch 0 1 2 3"
