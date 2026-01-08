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


. ./utils.sh

trap 'error_handler $LINENO' ERR
#set -e
module load singularity

#####################################################################
# Uncomment lines 30-31 & 76 to load and run with conda environment #
# Must be adapted in case of different virtual environment tool     #
#####################################################################
# module load miniforge
# source activate "$VENV_PATH_ACTIVATE"


# Check for minimum number of required arguments
if [ $# -lt 3 ]; then
    echo "Run: $0 -h to read correct usage of command"
    exit 1
fi

# Parse command-line arguments
while getopts ":p:t:h" opt; do
    case $opt in
        p) head_ip=$OPTARG ;;
        t) node_type=$OPTARG ;;
        h) echo "Help message" >&2; exit 1 ;;
        \?) echo "Invalid option: -$opt" >&2; exit 1 ;;
    esac
done

# Check if we have at least one argument
if [ -z "$head_ip" ] && [ -z "$node_type" ]; then
    echo "Error: All arguments must be provided"
    exit 1
fi

# Assign the first three arguments and shift them away
HEAD_NODE_ADDRESS="$head_ip"
NODE_TYPE="$node_type"

# Validate node type
if [ "${NODE_TYPE}" != "head" ] && [ "${NODE_TYPE}" != "worker" ]; then
    echo "Error: Node type must be 'head' or 'worker'"
    exit 1
fi

# Additional arguments are passed directly to the Docker command
ADDITIONAL_ARGS=("$@")

export RAY_USAGE_STATS_ENABLED=1
# Command setup for head or worker node
RAY_START_CMD="singularity exec --network host \
    --network host \
    --nv \
    $HOST_RAG_IMAGE ray start --dashboard-port 8265"

# RAY_START_CMD="ray start --dashboard-port 8265"

if [ "${NODE_TYPE}" == "head" ]; then

    RAY_START_CMD+=" --head --port=6379 --num-cpus $NUM_CPUS --num-gpus $NUM_GPUS --node-ip-address=$HEAD_NODE_ADDRESS"
    echo "$RAY_START_CMD"
    eval "$RAY_START_CMD" &

    await_ray_deployment

    echo -e "Serving model:\n \
    * path: $MODEL_PATH\n \
    * node names: $SLURMD_NODENAME\n \
    * host IP: $HEAD_NODE_ADDRESS\n \
    * NUM_NODES: $NUM_NODES\n \
    * NUM_GPUS: $NUM_GPUS"

    . serve_vllm.sh
    
    echo "RAG-init" > "$TMP_STATUS_FILE"
    bash serve_rag.sh
    echo "RAG-ready" > "$TMP_STATUS_FILE"
else
    RAY_START_CMD+=" --block --address=$HEAD_NODE_ADDRESS:6379 --node-ip-address=$VLLM_HOST_IP --num-cpus $NUM_CPUS --num-gpus $NUM_GPUS"
    echo "Starting worker..."
    eval "$RAY_START_CMD" 
    echo "Worker closing..."

fi

while true; do
    sleep 220
done
