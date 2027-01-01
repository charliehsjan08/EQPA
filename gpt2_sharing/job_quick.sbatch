#!/bin/bash
#SBATCH --job-name=eqpa2_quick
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_PARTITION>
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
source ../env.sh gpt2 || exit 1
nvidia-smi
python -u run.py --quick
