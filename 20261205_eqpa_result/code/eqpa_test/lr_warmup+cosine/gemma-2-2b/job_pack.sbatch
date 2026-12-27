#!/bin/bash
#SBATCH --job-name=cos_g22b
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=36
#SBATCH --time=36:00:00
#SBATCH --output=logs/slurm_pack_%j.log
# eqpa_test (gemma-2-2b): ONE job = ONE figure = 18 sweep rows of one warm-up ratio, all at once on 6 GPUs
# (rows alternate between the GPUs: 3 runs per GPU (each Gemma run needs ~20-25 GB); QPA listed in reverse so each GPU gets a slow + fast mix).
#   3% warm-up :  sbatch job_pack.sbatch 0 1 2 3 4 5 11 10 9 8 7 6 12 13 14 15 16 17
#   10% warm-up:  sbatch job_pack.sbatch 18 19 20 21 22 23 29 28 27 26 25 24 30 31 32 33 34 35
# Each row logs to logs/task_<row>.log. Resubmitting the same rows resumes unfinished runs from their
# last finished epoch and skips finished ones.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
# Reuse the v1 env: call its python directly (never "source activate"; its paths are stale)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gemma-2-2b/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
# torchquantum 0.1.7 source tree from the v1 setup (its egg-link points to an old path)
export PYTHONPATH="$HOME/work/eqpa_fig2/gemma-2-2b/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
mkdir -p logs
if [ $# -eq 0 ]; then echo "give sweep rows, e.g. sbatch job_pack.sbatch 0 1 2 3 4 5 11 10 9 8 7 6 12 13 14 15 16 17"; exit 2; fi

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
