#!/bin/bash
#SBATCH --job-name=JupyterNotebookServeVLLM
#SBATCH -D .
#SBATCH --output=jupyter_server_%j.out
#SBATCH --error=jupyter_server_%j.err
#SBATCH --nodes=4
#SBATCH --gres=gpu:4
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=80
#SBATCH --time=12:00:00
#SBATCH --exclusive
#SBATCH --account=XXXXXXXXXXXXX
#SBATCH --qos=XXXXXXXXXXXXX



# Load all required modules for you application here:
module load miniforge singularity

# Activate your python environment.
source activate serve-jupyter

# Check python path is correct and is pointing to your python environment.
which python

# Export variables.
export RAY_USAGE_STATS_ENABLED=1

# Define environment in jupyter-notebook.
python -m ipykernel install --user --name=serve-jupyter --display-name "Python (venv_demo)"

# For JupyterLab/JupyterNotebook (default port: 8888)
jupyter notebook --no-browser --ip=127.0.0.1 --port 8888

