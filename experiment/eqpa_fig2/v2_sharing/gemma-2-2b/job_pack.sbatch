#!/bin/bash
#SBATCH --job-name=eqpa2_g2
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --time=36:00:00
#SBATCH --output=logs/slurm_pack_%j.log
# EQPA v2, gemma-2-2b panel, r = 16 (2026-12-08): one job per sharing value, 6 rows on 2 GPUs
# (rows alternate between the GPUs, so 3 per GPU; each Gemma run needs ~15-25 GB of the H200's 141 GB).
#
#   sbatch job_pack.sbatch 0 1 2 3 4 5      # s = 0.75 (row 2 = n8192 can be reused from the rank sweep)
#   sbatch job_pack.sbatch 6 7 8 9 10 11    # s = 0
#
# Each row logs to logs/task_<row>.log. Resubmitting the same rows resumes unfinished runs from their
# last finished epoch and skips finished ones.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
# EQPA v2: call the v1 env's python directly ('source activate' via the symlink picked /usr/bin/python)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gemma-2-2b/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
# torchquantum 0.1.7 source tree from the v1 setup (its egg-link points to an old path, so add it explicitly)
export PYTHONPATH="$HOME/work/eqpa_fig2/gemma-2-2b/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
if [ $# -eq 0 ]; then echo "give sweep rows, e.g. sbatch job_pack.sbatch 0 1 2 3 4 5"; exit 2; fi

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
