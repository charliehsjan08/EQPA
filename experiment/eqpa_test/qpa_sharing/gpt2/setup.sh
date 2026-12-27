#!/bin/bash
# Run ONCE on the Nano4 LOGIN node, from this folder: bash setup.sh
# Reuses the finished v1 job folder ~/work/eqpa_fig2/gpt2 (env + WikiText-2 + GPT-2 weights).
# Nothing is downloaded and nothing in ~/work/eqpa_fig2 is changed.
set -euo pipefail
cd "$(dirname "$0")"
OLD="$HOME/work/eqpa_fig2/gpt2"
for item in .venv data; do
    if [ ! -e "$item" ]; then
        [ -e "$OLD/$item" ] || { echo "Missing $OLD/$item (the v1 folder). Stop."; exit 1; }
        ln -s "$OLD/$item" "$item" && echo "linked $item -> $OLD/$item"
    fi
done
mkdir -p logs
# reuse the v1 env (never `source activate`: its paths are stale)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gpt2/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
export PYTHONPATH="$HOME/work/eqpa_fig2/gpt2/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import sys, torch, transformers, torchquantum
print('python', sys.executable, '| torch', torch.__version__, '| transformers', transformers.__version__, '| torchquantum', torchquantum.__version__)
PY
echo "Setup done. Next: sbatch job_pack.sbatch 0 1 2 3 4"
