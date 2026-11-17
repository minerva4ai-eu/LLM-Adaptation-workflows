#!/bin/bash
#SBATCH --nodes=4
#SBATCH --account=dci
#SBATCH --constraint=MI250
#SBATCH --job-name=raft_ft
#SBATCH --output=./logs/train_9b_lora.out
#SBATCH --error=./logs/train_9b_lora.out
#SBATCH --time=24:00:00
#SBATCH --exclusive


source ./examples/adastra/.env

srun --ntasks-per-node=8 \
    --cpus-per-task=8 \
    --threads-per-core=1 \
    --gpus-per-node=8\
    -- python train.py model=qwen3.5_9b  \
        training.devices=8 \
        training.accelerator=gpu

