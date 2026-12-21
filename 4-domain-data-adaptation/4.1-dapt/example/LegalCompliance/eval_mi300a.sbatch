#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=dci
#SBATCH --constraint=MI300
#SBATCH --job-name=dapt-eval
#SBATCH --output=eval.out
#SBATCH --time=01:00:00
#SBATCH --gpus-per-node=4

source .venv/bin/activate
E="experiment=legal_compliance"

python scripts/evaluate.py $E eval.model_path=/lus/work/BCINES/dci/dejoua/HF_CACHE/Qwen/Qwen3-14B-Base/
python scripts/evaluate.py $E eval.model_path=outputs/dapt/final