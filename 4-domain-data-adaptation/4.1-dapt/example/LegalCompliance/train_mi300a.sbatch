#!/bin/bash
#SBATCH --nodes=4
#SBATCH --account=dci
#SBATCH --constraint=MI300
#SBATCH --job-name=dapt
#SBATCH --output=train.out
#SBATCH --error=train.out
#SBATCH --time=24:00:00
#SBATCH --exclusive

module purge
module load libfabric/2.3.1 aws-ofi-rccl/1.18.0_rocm_7

source .venv/bin/activate

export USE_HUB_KERNELS=0
export DAPT_MEM_DEBUG=0

export TORCH_NCCL_HIGH_PRIORITY=1
export GPU_MAX_HW_QUEUES=2

export OMP_NUM_THREADS=24
export OMP_PROC_BIND=true

E="experiment=legal_compliance"

srun --ntasks-per-node=4 \
    --gpus-per-node=4 \
    --cpu-bind=none --mem-bind=none \
    -- ./example/LegalCompliance/bind.sh python scripts/train.py $E model=qwen_3_14b trainer=fsdp_hybrid
