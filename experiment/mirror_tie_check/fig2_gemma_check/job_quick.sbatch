#!/bin/bash
#SBATCH --job-name=gchk_quick
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm_quick_%j.log
# Circuit check (|+> and |0> EQPA) + 2 smoke runs (LoRA r4 on gemma-2-2b, EQPA |0> n65536). Prints QUICK TEST REPORT.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u run.py --quick
