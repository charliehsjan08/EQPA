#!/bin/bash
# Run ONCE on the Nano4 LOGIN node, from this folder: bash setup.sh
# Reuses the EQPA v1 GPT-2 job folder ~/work/eqpa_fig2/gpt2 (Python env, GPT-2 weights, WikiText-2).
# Nothing is downloaded and nothing in ~/work/eqpa_fig2 is changed.
set -euo pipefail
cd "$(dirname "$0")"
OLD="$HOME/work/eqpa_fig2/gpt2"
[ -e data ] || { [ -e "$OLD/data" ] || { echo "Missing $OLD/data. Stop."; exit 1; }; ln -s "$OLD/data" data && echo "linked data -> $OLD/data"; }
mkdir -p logs outputs
export VIRTUAL_ENV="$OLD/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
export PYTHONPATH="$OLD/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import sys, torch, transformers, torchquantum, datasets
print('python', sys.executable)
print('torch', torch.__version__, '| transformers', transformers.__version__, '| torchquantum', torchquantum.__file__)
PY
ls data/gpt2/pytorch_model.bin data/wikitext-2-raw-v1/dataset_dict.json
echo "Setup done. Next: Q=\$(sbatch --parsable job_quick.sbatch); sbatch --dependency=afterok:\$Q job_bp_loss.sbatch"
