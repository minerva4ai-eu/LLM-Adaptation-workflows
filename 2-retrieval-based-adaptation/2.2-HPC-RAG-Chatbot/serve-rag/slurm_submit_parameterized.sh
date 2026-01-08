#!/bin/bash

# This file is part of HPC-RAG software package
# Copyright (C) by the BSC-Support Team, see www.bsc.es
#
# HPC-RAG is free software: you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 3
# of the License, or (at your option) any later version.
#
# HPC-RAG is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with HPC-RAG. If not, see <http://www.gnu.org/licenses/>.


CWD="./serve-rag"
cd "$CWD" || {
    echo ""
    echo "!!ATTENTION!!"
    echo "The file needs to be run from the repository root directory, as in the example that follows:"
    echo ">> bash serve-rag/slurm_submit_parameterized.sh -m Llama-3.3-70B-Instruct -n 1 -g 4 -p 0"
    echo ""
    exit 1
}
. "utils.sh"

export ENV_FILE=".env"
set_env_vars

# Initialize variables
TEST="false"
TEST_END="false"
PIPELINE_PARALLELIZATION=0
DEPENDENCY_JOB=-100
# Parse command-line arguments
while getopts ":n:g:ted:p:m:h" opt; do
    case $opt in
        n) NUM_NODES=$OPTARG ;;        # Number of nodes
        g) NUM_GPUS=$OPTARG ;;         # Number of GPUs per node
        t) TEST="true" ;;              # Mark as test
        e) TEST_END="true" ;;          # Mark as last test iteration
        d) DEPENDENCY_JOB=$OPTARG ;;   # Dependency job ID
        p) PIPELINE_PARALLELIZATION=$OPTARG ;;   # Parallelize pipeline
        m) _MODEL_NAME=$OPTARG ;;  
        h)
            echo -e "Usage: $0 [OPTIONS]\n
Options:
  -n  <num_nodes>       Number of nodes.
  -g  <gpus_per_node>   Number of GPUs per node.
  -t                    Mark the execution as a test for dependent jobs.
  -d  <dependecy_id>    ID of the dependency job. Not required if this job is the first in the sequence.
  -e                    Flag to denote the last iteration of TEST mode.
  -p <pipeline_type>    Pipeline parallelization.
                        -- 0 for no pipeline parallelization
                        -- 1 for number of nodes pipelines copies
                        -- 2 for half the number of nodes pipeline copies (Number of nodes multiple of 2)
  -m <model_name>       Model name. Must exist in dir 'MODEL_DIR'
  -h                    Show this help message and exit."
            exit 0
            ;;
        \?) 
            echo "Invalid option: -$OPTARG" >&2
            exit 1
            ;;
    esac
done
if (( NUM_NODES % 2 != 0 )) && [[ "$PIPELINE_PARALLELIZATION" -eq 2 ]] ; then
    echo "PIPELINE_PARALLELIZATION set to 2! NUM_NODES must be an integer multiple of 2 !"
    exit 1
fi

# Print parsed arguments for debugging
echo -e "\nArguments received:\n \
NUM_NODES: $NUM_NODES\n \
NUM_GPUS: $NUM_GPUS\n \
TEST: $TEST\n \
DEPENDENCY_JOB: $DEPENDENCY_JOB\n \
TEST_END: $TEST_END"

# Validate required arguments
if [ -z "$NUM_NODES" ] || [ -z "$NUM_GPUS" ]; then
    echo "Error: Both NUM_NODES (-n) and NUM_GPUS (-g) must be provided."
    exit 1
fi

# Test mode logic
if [ "$TEST" = "true" ] && [ "$DEPENDENCY_JOB" -eq -100 ]; then
    echo "$0: Beginning TEST mode (no dependency specified)."
elif [ "$TEST" = "true" ] && [ ! "$DEPENDENCY_JOB" -eq -100 ]; then
    echo "$0: Running in TEST mode with dependency on Job ID: $DEPENDENCY_JOB."
fi

JOB_SCRIPT="serve_wrap.sh"

# Check if MODEL_NAME and _MODEL_NAME are different
if [ "$MODEL_NAME" != "$_MODEL_NAME" ]; then
    echo "Error: environment variable MODEL_NAME [$ENV_FILE] ($MODEL_NAME) does not match _MODEL_NAME ($_MODEL_NAME)"
    echo "Please ensure both have the same value."
    exit 1
fi


MODEL_PATH="$MODELS_DIR/$MODEL_NAME"
if [ ! -d "$MODEL_PATH" ]; then
    echo "Provided model name not found in registry! Exiting..."
    exit 1
fi

echo "Model $MODEL_NAME foung in registry $MODEL_DIR"

sed -i "s/#SBATCH --nodes={{NUM_NODES}}/#SBATCH --nodes=$NUM_NODES/g"  "$JOB_SCRIPT"
sed -i "s/#SBATCH --gres=gpu:{{NUM_GPUS}}/#SBATCH --gres=gpu:$NUM_GPUS/g"  "$JOB_SCRIPT"

sed -i "s/{{MODEL_NAME}}/$MODEL_NAME/g" "$JOB_SCRIPT"
sed -i "s/nodes-{{NUM_NODES}}-gpus-{{NUM_GPUS}}/nodes-$NUM_NODES-gpus-$NUM_GPUS/g" "$JOB_SCRIPT"

export NUM_NODES
export NUM_GPUS
export NUM_CPUS=80
export MODEL_NAME
export PIPELINE_PARALLELIZATION
export MODEL_PATH

echo "Running sbatch $JOB_SCRIPT"
JOB_ID=$(sbatch --export=ALL $JOB_SCRIPT | awk '{print $NF}')
echo "Submitted job with ID=$JOB_ID..."

sleep 2

echo "Resetting templates in $JOB_SCRIPT and unsetting env vars..." 
sed -i "s/#SBATCH --nodes=$NUM_NODES/#SBATCH --nodes={{NUM_NODES}}/g"  "$JOB_SCRIPT"
sed -i "s/#SBATCH --gres=gpu:$NUM_GPUS/#SBATCH --gres=gpu:{{NUM_GPUS}}/g"  "$JOB_SCRIPT"
sed -i "s/$MODEL_NAME/{{MODEL_NAME}}/g" "$JOB_SCRIPT"
sed -i "s/nodes-$NUM_NODES-gpus-$NUM_GPUS/nodes-{{NUM_NODES}}-gpus-{{NUM_GPUS}}/g" "$JOB_SCRIPT"

unset NUM_NODES
unset NUM_GPUS
unset NUM_CPUS
unset MODEL_NAME
unset PIPELINE_PARALLELIZATION
unset MODEL_PATH
unset_env_vars
unset ENV_FILE
exit 0