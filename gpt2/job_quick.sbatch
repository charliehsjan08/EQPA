#!/bin/bash
#SBATCH --job-name=eqpa_quick
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=slurm_quick_%j.log
# Circuit self-test + 5 smoke runs (LoRA r4; QPA and EQPA at n_mlp 256 and 2048) + EQPA resume check.
# Prints QUICK TEST REPORT with the projected hours per full run. Expected: under 15 min.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi
python -u run.py --quick
