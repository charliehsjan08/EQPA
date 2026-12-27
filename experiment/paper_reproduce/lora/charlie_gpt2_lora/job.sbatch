#!/bin/bash
#SBATCH --job-name=gpt2_lora
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=slurm_%j.log
# 1 GPU is plenty: peak GPU memory was 1.2 GB (batch size 1). The full run took 1.55 h on an
# RTX 3060 laptop GPU; 4 h covers that with margin even if the H200 is no faster.
#   quick test: sbatch -p dev -t 00:30:00 job.sbatch --quick
#   full run:   sbatch job.sbatch
#   resume:     sbatch job.sbatch --resume

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lora39

nvidia-smi
python -u run.py "$@"
