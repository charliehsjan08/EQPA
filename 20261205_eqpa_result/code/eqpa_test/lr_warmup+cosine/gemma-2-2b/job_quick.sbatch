#!/bin/bash
#SBATCH --job-name=cos_g22b_q
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm_quick_%j.log
# eqpa_test (gemma-2-2b, warm-up + cosine LR): circuit self-test + smoke runs + EQPA resume check,
# all with --lr-schedule cosine --warmup-ratio 0.03. Prints QUICK TEST REPORT.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Reuse the v1 env: call its python directly (never "source activate"; its paths are stale)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gemma-2-2b/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
# torchquantum 0.1.7 source tree from the v1 setup (its egg-link points to an old path)
export PYTHONPATH="$HOME/work/eqpa_fig2/gemma-2-2b/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi
python -u run.py --quick
