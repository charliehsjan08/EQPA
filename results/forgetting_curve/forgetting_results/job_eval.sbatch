#!/bin/bash
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH --output=logs/eval_%x_%j.log
cd ~/work/ian_1204; source env.sh
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
T="hellaswag winogrande arc-challenge gsm8k"
if [ $1 = base ]; then
  python -u experiments.py --model gemma2 --model-path $M --eval $T --datasets-dir $D \
    --gpu 8 --generation-tokens 512 --output-dir runs/eval_base
else
  python -u experiments.py --eval $T --run-dir runs/ift_metamath_$1 --model-path $M --datasets-dir $D \
    --gpu 8 --generation-tokens 512 --output-dir runs/eval_$1
fi
