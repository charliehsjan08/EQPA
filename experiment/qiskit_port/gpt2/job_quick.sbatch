#!/bin/bash
#SBATCH --job-name=qk_quick
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm_quick_%j.log
# Qiskit port quick test: tools/check_qiskit.py (Qiskit vs TorchQuantum circuits), tools/check_v2.py,
# 4 smoke runs (EQPA v2 and QPA at n_mlp 2048 and 256) + resume check. Prints QUICK TEST REPORT.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# call the v1 env's python directly ('source activate' via the symlink picked /usr/bin/python)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gpt2/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
# torchquantum 0.1.7 source tree (reference only, for tools/check_qiskit.py; its egg-link points to an old path)
export PYTHONPATH="$HOME/work/eqpa_fig2/gpt2/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi
python -u run.py --quick
