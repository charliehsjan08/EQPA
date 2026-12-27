#!/bin/bash
#SBATCH --job-name=gemma_pack
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --time=36:00:00
#SBATCH --output=logs/slurm_pack_%j.log
# Runs 6 sweep rows at once on 2 GPUs (rows alternate between the GPUs, so 3 per GPU; each Gemma run
# needs ~15 GB of the H200's 141 GB). The whole sweep = 3 such jobs, within Nano4's 4-running-jobs limit.
# Results are identical to running each row alone; only the wall time changes.
#
#   sbatch job_pack.sbatch 0 1 6 7 12 13
#   sbatch job_pack.sbatch 2 3 8 9 14 15
#   sbatch job_pack.sbatch 4 5 10 11 16 17
#
# Each row logs to logs/task_<row>.log. Resubmitting the same rows resumes unfinished runs from their
# last finished epoch and skips finished ones.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi --query-gpu=index,name,memory.total --format=csv
if [ $# -eq 0 ]; then echo "give sweep rows, e.g. sbatch job_pack.sbatch 0 1 6 7 12 13"; exit 2; fi

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
threads=$(( ${SLURM_CPUS_PER_TASK:-12} / $# )); [ "$threads" -lt 1 ] && threads=1
declare -A pids
i=0
for task in "$@"; do
    gpu=${GPUS[$(( i % ${#GPUS[@]} ))]}
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads \
        python -u run.py --task "$task" --gpu "$gpu" > "logs/task_${task}.log" 2>&1 &
    pids[$task]=$!
    echo "started row $task on GPU $gpu: $(sed -n "$((task + 2))p" sweep.tsv)"
    i=$((i + 1))
    sleep 20   # stagger model loading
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
