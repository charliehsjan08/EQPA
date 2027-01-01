#!/bin/bash
#SBATCH --job-name=eqpa2_g2q
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_PARTITION>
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
source ../env.sh gemma-2-2b || exit 1
nvidia-smi
python -u run.py --quick
