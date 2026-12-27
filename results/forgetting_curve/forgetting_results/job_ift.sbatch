#!/bin/bash
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH --signal=B:INT@900
#SBATCH --output=logs/ift_%x_%j.log
cd ~/work/ian_1204; source env.sh
export NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
A=$1; OUT=runs/ift_metamath_$A; R=$OUT/checkpoints/checkpoint_interrupted_training.pt
X=""; [ $A != lora ] && X="--batched-circuits --circuit-batch-blocks 4"
if [ -f $R ]; then
  python -u experiments.py --gpu 8 --resume $R &
else
  python -u experiments.py --model gemma2 --model-path $M --adapter $A --train metamathqa --train-mode ift \
    --epochs 16 --dataset $D/metamathqa --datasets-dir $D --train-batch-size 768 --microbatch-size 8 \
    --grad-clip 1.0 --seq-length 1024 --batched-optimizer $X --gpu 8 --seed 0 --output-dir $OUT &
fi
PID=$!; trap 'pkill -INT -P $PID' INT
wait $PID; wait $PID
