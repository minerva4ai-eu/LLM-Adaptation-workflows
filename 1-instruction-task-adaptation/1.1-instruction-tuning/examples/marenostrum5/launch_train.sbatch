#!/bin/bash
#SBATCH --job-name=chatdoctor_full_ft
#SBATCH -D .
#SBATCH --output=./logs/train_chatdoctor_full_ft.out
#SBATCH --error=./logs/train_chatdoctor_full_ft.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --account=bsc99
#SBATCH --qos=acc_bench

# Submit from the 1.1-instruction-tuning/ root:
#   sbatch examples/marenostrum5/launch_train.sbatch

source .env                     # DATA_PATH / MODEL_PATH / FULL_FT_MODEL_PATH
source .venv/bin/activate

# Full workshop run: 3 epochs on a 3000/300-row subsample of ChatDoctor.
# Tune via Hydra overrides, e.g.
#   data.train_subset=200 training.num_train_epochs=1
# Minimal smoke run (~5 min, 1 GPU):
#   data.train_subset=64 data.val_subset=16 training.num_train_epochs=1 \
#   training.gradient_accumulation_steps=1 training.logging_steps=5 \
#   training.eval_strategy=no training.save_strategy=no inference.max_new_tokens=32
srun -- python src/demo-python-script-AddKnowledgeToLLMs-Medical-Data-FullFT.py
