#!/bin/bash
#SBATCH --job-name=JupyterNotebook
#SBATCH -D .
#SBATCH --output=logs/jupyter_server_%j.out
#SBATCH --error=logs/jupyter_server_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
##SBATCH --exclusive
#SBATCH --account=XXXXXXXXXXX
#SBATCH --qos=XXXXXXXXXXX

# Load all required modules for you application here:
module load miniforge

source activate workshop-adding-knowledge-to-llms-jupyter
export PATH=/gpfs/apps/MN5/ACC/MINIFORGE/24.3.0-0/envs/workshop-adding-knowledge-to-llms-jupyter/bin:$PATH
which python

export CUDA_VISIBLE_DEVICES="0"

# Add the 'fine-tune-dev-jup-env' environment as custom in the jupyter notebook.
python -m ipykernel install --user --name=fine-tune-dev-jup-env --display-name "Python (venv-FTandRAG-demo)"

# Run JupyterNotebook (default port: 8888)
jupyter notebook --no-browser --ip=127.0.0.1 --port 8888
