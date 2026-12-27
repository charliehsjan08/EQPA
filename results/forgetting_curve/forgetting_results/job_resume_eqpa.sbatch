#!/bin/bash
#SBATCH --job-name=eqpa_r
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH --output=logs/ift_eqpa_resume_%j.log
cd ~/work/ian_1204; source env.sh
export NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
python -u experiments.py --gpu 8 --resume runs/ift_metamath_eqpa/checkpoints/checkpoint_epoch_009.pt
