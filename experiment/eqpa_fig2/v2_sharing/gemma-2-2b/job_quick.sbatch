#!/bin/bash
#SBATCH --job-name=eqpa2_g2q
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm_quick_%j.log
# EQPA v2 self-test (tools/check_v2.py) + 2 smoke runs at r=16 (s=0 at n_mlp 1024 = 12 qubits, s=0.75 at 65536 = 6 qubits)
# + resume check. Prints QUICK TEST REPORT.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# EQPA v2: call the v1 env's python directly ('source activate' via the symlink picked /usr/bin/python)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gemma-2-2b/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
# torchquantum 0.1.7 source tree from the v1 setup (its egg-link points to an old path, so add it explicitly)
export PYTHONPATH="$HOME/work/eqpa_fig2/gemma-2-2b/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi
python -u run.py --quick
