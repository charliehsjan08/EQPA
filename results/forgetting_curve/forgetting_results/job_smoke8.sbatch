#!/bin/bash
#SBATCH --job-name=ian_s8
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=logs/smoke8_%j.log
cd ~/work/ian_1204; source env.sh
nvidia-smi -L
for A in lora qpa eqpa; do
  X=""; [ $A != lora ] && X="--batched-circuits --circuit-batch-blocks 4"
  python -u experiments.py --model gemma2 --model-path $M --adapter $A --train metamathqa --train-mode ift \
    --dataset $D/metamathqa --datasets-dir $D --train-batch-size 768 --microbatch-size 8 \
    --grad-clip 1.0 --seq-length 1024 --batched-optimizer $X --gpu 8 \
    --smoke --warmup-steps 3 --measure-steps 5 --output-dir runs/smoke8_$A
done
