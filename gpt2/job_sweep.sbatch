#!/bin/bash
#SBATCH --job-name=eqpa_fig2
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --array=0-17%6
#SBATCH --output=slurm_sweep_%A_%a.log
# One full 3-epoch run per array task; the 18 tasks are the rows of sweep.tsv:
#   0-5 LoRA r=1..32, 6-11 QPA n_mlp=256..8192, 12-17 EQPA n_mlp=256..8192.
# %6 = at most 6 jobs at once. Set --time from the quick test's projected_full_run_hours (+50%).
# Re-submitting a task resumes it from its last finished epoch; finished tasks exit at once.
#   all:          sbatch job_sweep.sbatch
#   some tasks:   sbatch --array=6,12 job_sweep.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u run.py --task "$SLURM_ARRAY_TASK_ID"
