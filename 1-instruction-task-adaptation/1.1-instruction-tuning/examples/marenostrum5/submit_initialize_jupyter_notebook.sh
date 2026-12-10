#!/bin/bash
#SBATCH --job-name=JupyterNotebook
#SBATCH --output=examples/marenostrum5/logs/jupyter_server_%j.out
#SBATCH --error=examples/marenostrum5/logs/jupyter_server_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
##SBATCH --exclusive
#SBATCH --account=bsc99
#SBATCH --qos=acc_bench

# Submit from the 1.1-instruction-tuning/ root:
#   sbatch examples/marenostrum5/submit_initialize_jupyter_notebook.sh

VENV_RELATIVE=".venv"
if [ -z "$VENV_RELATIVE" ]; then
    echo "Error: Virtual environment not found. Please create the virtual environment before running this script."
    echo "Make sure to run the the script from the '1.1-instruction-tuning/' root directory and that the virtual environment is created in the correct location."
    echo " - source .venv/bin/activate"
    exit 1
fi

source $VENV_RELATIVE/bin/activate
echo "Activating virtual environment: $VENV_RELATIVE"
which python
python --version

export CUDA_VISIBLE_DEVICES="0"

# Add the 'fine-tune-dev-jup-env' environment as custom in the jupyter notebook.
python -m ipykernel install --user --name=fine-tune-dev-jup-env --display-name "Python (venv-FTandRAG-demo)"

# Run JupyterNotebook (default port: 8888)
jupyter notebook --no-browser --ip=127.0.0.1 --port 8888
