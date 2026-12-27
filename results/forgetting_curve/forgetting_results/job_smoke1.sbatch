#!/bin/bash
#SBATCH --job-name=ian_s1
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/smoke1_%j.log
cd ~/work/ian_1204; source env.sh
for A in lora qpa eqpa; do
  X=""; [ $A != lora ] && X="--batched-circuits --circuit-batch-blocks 4"
  python -u experiments.py --model gemma2 --model-path $M --adapter $A --train metamathqa --train-mode ift \
    --dataset $D/metamathqa-first-5000-rows --datasets-dir $D --train-batch-size 32 --microbatch-size 8 \
    --grad-clip 1.0 --seq-length 1024 --batched-optimizer $X --eval hellaswag winogrande arc-challenge gsm8k \
    --generation-tokens 256 --smoke --measure-steps 20 --output-dir runs/smoke1_$A
done
python -u experiments.py --model gemma2 --model-path $M --eval hellaswag winogrande arc-challenge gsm8k \
  --generation-tokens 256 --datasets-dir $D --smoke --output-dir runs/smoke1_base
