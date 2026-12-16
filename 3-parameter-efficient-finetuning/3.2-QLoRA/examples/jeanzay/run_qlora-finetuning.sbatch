#!/bin/bash
#SBATCH --job-name=qlora-gemma4-12b
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH -A project@h100                # Replace 'project' with your actual IDRIS project code
#SBATCH -C h100                        # Target H100 GPU nodes
#SBATCH --qos=qos_gpu_h100-dev         # Dev QoS (up to 2h) for fast queue turnaround on short tests
#SBATCH --nodes=1                      # Single node
#SBATCH --ntasks-per-node=1            # Single task
#SBATCH --gres=gpu:1                   # Request 1 H100 GPU (80 GB VRAM)
#SBATCH --cpus-per-task=24             # Standard Jean-Zay ratio: 24 CPUs per H100 GPU (96 cores / 4 GPUs)
#SBATCH --hint=nomultithread           # Disable hyperthreading (Jean-Zay best practice)
#SBATCH --time=02:00:00                # 45 min walltime (adjust up to 02:00:00 on dev QoS if needed)

# Stop execution immediately if any command or notebook cell fails
set -eo pipefail

# Navigate to the project directory (change it to yours)
cd /lustre/fsn1/projects/rech/project/user/3.2-QLoRA

# Reset modules and load the H100 architecture + uv module
module purge
module load arch/h100
module load uv/0.13.10

# Activate the virtual environment
source .venv/bin/activate

# Execute the notebook sequentially and save all cell outputs into a new .ipynb file
python -m jupyter nbconvert \
    --to notebook \
    --execute \
    --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3 \
    --output qlora-finetuning_executed.ipynb \
    qlora-finetuning.ipynb

