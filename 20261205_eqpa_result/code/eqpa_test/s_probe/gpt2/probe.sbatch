#!/bin/bash
#SBATCH --job-name=eqpa_sprobe
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=12
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm_probe_%j.log
# s_probe: GPT-2, n_mlp 2048, r4, L8, 3,000 smoke updates per run; every 100 updates log per-group
# |grad|, |Adam update|, |param| and the eps-dominated fraction to outputs/<run>/probe.jsonl.
# 6 runs = (s, qscale): (0,0) (0.25,0) (0.75,0) (1,0) (0.25,1) (0.75,1); 2 runs per GPU, ~20-25 min total.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gpt2/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
export PYTHONPATH="$HOME/work/eqpa_fig2/gpt2/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONIOENCODING=utf-8 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HOME=$PWD/outputs/.hf_home
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EQPA_PROBE=100
nvidia-smi -L
one() {  # gpu sharing qscale
    local name="probe_s$2_q$3"; mkdir -p outputs/$name
    EQPA_SHARING=$2 EQPA_QSCALE=$3 python -u src/train.py --epochs 3 --dropout 0.05 --learning-rate 1e-5 \
        --train-batch-size 1 --eval-batch-size 2 --seq-length 512 --seed 2025 --log-every 500 \
        --model data/gpt2 --dataset data/wikitext-2-raw-v1 --qpa --qpa-file qpa_src/eqpa_v2_lora.py \
        --rank 4 --chunk-size 2048 --qnn-depth 8 --smoke --warmup-steps 10 --measure-steps 3000 --eval-steps 10 \
        --gpu $1 --output-dir outputs/$name > logs/$name.log 2>&1
    echo "$name exit $?"
}
( one 0 0.0 0; one 0 0.25 1 ) &
( one 1 0.25 0; one 1 0.75 1 ) &
( one 2 0.75 0; one 2 1.0 0 ) &
wait
python tools/summarize_probe.py outputs
