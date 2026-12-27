#!/bin/bash
#SBATCH --job-name=eqpa_pack
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=24:00:00
#SBATCH --output=slurm_pack_%j.log
# Runs several sweep rows AT THE SAME TIME on ONE GPU (each run needs ~1.2 GB of the H200's
# 141 GB and is limited by kernel-launch latency, not GPU memory), so the whole sweep needs only
# 3 Slurm jobs and 3 GPUs. Use it because Nano4 limits jobs per user (QOSMaxSubmitJobPerUserLimit).
# Results are identical to running each row alone; only the wall time changes.
#
#   sbatch job_pack.sbatch 0 3 6 9 12 15
#   sbatch job_pack.sbatch 1 4 7 10 13 16
#   sbatch job_pack.sbatch 2 5 8 11 14 17
#
# Each row logs to logs/task_<row>.log. Resubmitting the same rows resumes unfinished runs from
# their last finished epoch and skips finished ones.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p logs
if [ $# -eq 0 ]; then echo "give sweep rows, e.g. sbatch job_pack.sbatch 0 3 6 9 12 15"; exit 2; fi

threads=$(( ${SLURM_CPUS_PER_TASK:-12} / $# )); [ "$threads" -lt 1 ] && threads=1
declare -A pids
for task in "$@"; do
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads \
        python -u run.py --task "$task" > "logs/task_${task}.log" 2>&1 &
    pids[$task]=$!
    echo "started row $task: $(sed -n "$((task + 2))p" sweep.tsv) (pid ${pids[$task]})"
done

failed=0
for task in "$@"; do
    if wait "${pids[$task]}"; then
        echo "row $task done: $(grep '^FINAL' "logs/task_${task}.log" | tail -1)"
    else
        echo "row $task FAILED or stopped; see logs/task_${task}.log"; failed=1
    fi
done
exit $failed
