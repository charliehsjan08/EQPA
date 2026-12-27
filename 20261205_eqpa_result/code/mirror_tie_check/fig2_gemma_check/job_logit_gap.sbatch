#!/bin/bash
#SBATCH --job-name=gchk_gap
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm_gap_%j.log
# Diagnostic (a): base-model logit gap between tied token pairs, gemma-2b vs gemma-2-2b. No training.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -u tools/logit_gap.py
