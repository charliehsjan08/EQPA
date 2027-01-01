#!/bin/bash
#SBATCH --job-name=eqpa2_pack
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_pack_%j.log
# EQPA v2, GPT-2 panel: all 6 sweep rows AT THE SAME TIME on ONE GPU (each run needs ~1.2 GB of the
# H200's 141 GB and is limited by kernel-launch latency, not GPU memory). One Slurm job for the panel.
# Results are identical to running each row alone; only the wall time changes.
#
#   sbatch job_pack.sbatch 0 1 2 3 4 5
#
# Each row logs to logs/task_<row>.log. Resubmitting the same rows resumes unfinished runs from
# their last finished epoch and skips finished ones.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../env.sh gpt2 || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ $# -eq 0 ]; then echo "give sweep rows, e.g. sbatch job_pack.sbatch 0 1 2 3 4 5"; exit 2; fi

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
