#!/bin/bash
#SBATCH --job-name=eqpa2_pack
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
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
# EQPA v2: call the v1 env's python directly ('source activate' via the symlink picked /usr/bin/python)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gpt2/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
# torchquantum 0.1.7 source tree from the v1 setup (its egg-link points to an old path, so add it explicitly)
export PYTHONPATH="$HOME/work/eqpa_fig2/gpt2/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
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
