#!/bin/bash
#SBATCH --job-name=gchk_pack
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --time=36:00:00
#SBATCH --output=logs/slurm_pack_%j.log
# All 5 rows of sweep.tsv at once on 2 GPUs (GPU 0: rows 0, 2, 4; GPU 1: rows 1, 3). Each row logs to
# logs/task_<row>.log. Resubmitting resumes unfinished runs from their last epoch and skips finished ones.
#     sbatch job_pack.sbatch            (all rows)   or   sbatch job_pack.sbatch 2 3   (some rows)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi --query-gpu=index,name,memory.total --format=csv
TASKS=("$@"); [ ${#TASKS[@]} -eq 0 ] && TASKS=(0 1 2 3 4)
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
threads=$(( ${SLURM_CPUS_PER_TASK:-10} / ${#TASKS[@]} )); [ "$threads" -lt 1 ] && threads=1
declare -A pids
i=0
for task in "${TASKS[@]}"; do
    gpu=${GPUS[$(( i % ${#GPUS[@]} ))]}
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads \
        python -u run.py --task "$task" --gpu "$gpu" > "logs/task_${task}.log" 2>&1 &
    pids[$task]=$!
    echo "started row $task on GPU $gpu: $(sed -n "$((task + 2))p" sweep.tsv | cut -f2)"
    i=$((i + 1))
    sleep 20   # stagger model loading
done
failed=0
for task in "${TASKS[@]}"; do
    if wait "${pids[$task]}"; then
        echo "row $task done: $(grep '^FINAL' "logs/task_${task}.log" | tail -1)"
    else
        echo "row $task FAILED or stopped; see logs/task_${task}.log"; failed=1
    fi
done
exit $failed
