#!/bin/bash
#SBATCH --job-name=qpa_share
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:5
#SBATCH --cpus-per-task=20
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm_pack_%j.log
# QPA + MLP sharing, GPT-2. First a 2-3 min check of every sweep row (stops the job if anything fails),
# then the given rows run at the same time, spread round-robin over the allocated GPUs
# (5 rows on --gres=gpu:5 -> one run per GPU; on --gres=gpu:1 they all share one GPU, which is slower).
#
#   sbatch job_pack.sbatch 0 1 2 3 4
#
# Each row logs to logs/task_<row>.log; resubmitting resumes from the last finished epoch.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
# reuse the v1 env (never `source activate`: its paths are stale)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gpt2/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
export PYTHONPATH="$HOME/work/eqpa_fig2/gpt2/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
if [ $# -eq 0 ]; then echo "give sweep rows, e.g. sbatch job_pack.sbatch 0 1 2 3 4"; exit 2; fi

python -u run.py --check > logs/check_${SLURM_JOB_ID}.log 2>&1 || { echo "CHECK FAILED, see logs/check_${SLURM_JOB_ID}.log"; exit 1; }
sed -n '/CHECK REPORT/,$p' logs/check_${SLURM_JOB_ID}.log

IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
ngpu=${#GPUS[@]}
threads=$(( ${SLURM_CPUS_PER_TASK:-20} / $# )); [ "$threads" -lt 1 ] && threads=1
declare -A pids
i=0
for task in "$@"; do
    gpu=${GPUS[$(( i % ngpu ))]}
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads \
        python -u run.py --task "$task" > "logs/task_${task}.log" 2>&1 &
    pids[$task]=$!
    echo "started row $task on GPU $gpu: $(sed -n "$((task + 2))p" sweep.tsv)"
    i=$((i + 1))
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
