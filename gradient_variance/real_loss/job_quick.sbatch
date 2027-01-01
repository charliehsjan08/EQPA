#!/bin/bash
#SBATCH --job-name=bpL_quick
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm_quick_%j.log
# Checks (3 draws per point, n = 5, 10, 14) for QPA and EQPA:
#   capture of p == the training QLayer.forward, cached GPT-2 trunk loss == full-model loss,
#   chain rule dL/dtheta == sum_i (dL/dp_i)(dp_i/dtheta); prints the measured s/draw and a time projection.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
for m in qpa eqpa; do
  python -u bp_loss.py --check --method $m --chunks 8192 256 16
done
echo "QUICK TEST PASSED"
