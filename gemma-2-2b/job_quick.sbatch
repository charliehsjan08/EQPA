#!/bin/bash
#SBATCH --job-name=g2_quick
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm_quick_%j.log
# Circuit self-test (incl. QPA parameter counts vs paper Table 9) + 3 smoke runs
# (LoRA r4, QPA and EQPA at n_mlp 1024 = 10 qubits) + EQPA resume check. Prints QUICK TEST REPORT.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi
python -u run.py --quick
