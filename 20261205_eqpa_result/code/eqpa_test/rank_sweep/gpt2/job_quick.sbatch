#!/bin/bash
#SBATCH --job-name=eqpa2_quick
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm_quick_%j.log
# EQPA v2 self-test (tools/check_v2.py) + 4 smoke runs (n_mlp 256 s=0.5; n_mlp 2048 s=0, 0.5, 1)
# + resume check. Prints QUICK TEST REPORT with the projected hours per full run. Expected: under 15 min.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# EQPA v2: call the v1 env's python directly ('source activate' via the symlink picked /usr/bin/python)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gpt2/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
# torchquantum 0.1.7 source tree from the v1 setup (its egg-link points to an old path, so add it explicitly)
export PYTHONPATH="$HOME/work/eqpa_fig2/gpt2/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi
python -u run.py --quick
