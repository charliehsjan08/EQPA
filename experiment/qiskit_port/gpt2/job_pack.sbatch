#!/bin/bash
#SBATCH --job-name=qk_pack
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_pack_%j.log
# Qiskit port, GPT-2: the given sweep rows AT THE SAME TIME on ONE GPU (the circuits run on the CPU in Qiskit Aer,
# the GPT-2 part on the GPU). One Slurm job.
#
#   sbatch job_pack.sbatch 0 1 2 3
#
# Each row logs to logs/task_<row>.log. Resubmitting the same rows resumes unfinished runs from
# their last finished epoch and skips finished ones.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
# call the v1 env's python directly ('source activate' via the symlink picked /usr/bin/python)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gpt2/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
# torchquantum 0.1.7 source tree (reference only, for tools/check_qiskit.py; its egg-link points to an old path)
export PYTHONPATH="$HOME/work/eqpa_fig2/gpt2/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ $# -eq 0 ]; then echo "give sweep rows, e.g. sbatch job_pack.sbatch 0 1 2 3"; exit 2; fi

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
