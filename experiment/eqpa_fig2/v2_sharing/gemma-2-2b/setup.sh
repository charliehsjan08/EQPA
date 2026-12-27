#!/bin/bash
# Run ONCE on the Nano4 LOGIN node, from this folder: bash setup.sh
# EQPA v2 reuses the finished EQPA v1 job folder ~/work/eqpa_fig2/gemma-2-2b:
#   .venv  -> its Python env (lora39 + TorchQuantum 0.1.7, already tested)
#   data   -> its WikiText-2 copy and model weights
# Nothing is downloaded and nothing in ~/work/eqpa_fig2 is changed.
set -euo pipefail
cd "$(dirname "$0")"
OLD="$HOME/work/eqpa_fig2/gemma-2-2b"
for item in .venv data; do
    if [ ! -e "$item" ]; then
        [ -e "$OLD/$item" ] || { echo "Missing $OLD/$item (the EQPA v1 folder). Stop."; exit 1; }
        ln -s "$OLD/$item" "$item" && echo "linked $item -> $OLD/$item"
    fi
done
mkdir -p logs
# EQPA v2: call the v1 env's python directly ('source activate' via the symlink picked /usr/bin/python)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gemma-2-2b/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
# torchquantum 0.1.7 source tree from the v1 setup (its egg-link points to an old path, so add it explicitly)
export PYTHONPATH="$HOME/work/eqpa_fig2/gemma-2-2b/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
[ -f "${PYTHONPATH%%:*}/torchquantum/__init__.py" ] || { echo "torchquantum source not found at ${PYTHONPATH%%:*}. Stop."; exit 1; }
python - <<'PY'
import sys, torch, transformers, torchquantum
print('python', sys.executable)
print('torchquantum from', torchquantum.__file__)
print('torch', torch.__version__, '| transformers', transformers.__version__, '| torchquantum', torchquantum.__version__)
PY
echo "Setup done. Next: Q=\$(sbatch --parsable job_quick.sbatch); sbatch --dependency=afterok:\$Q job_pack.sbatch 0 1 2 3 4 5; sbatch --dependency=afterok:\$Q job_pack.sbatch 6 7 8 9 10 11"
