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

#SBATCH --job-name=HPC-RAG
#SBATCH --nodes={{NUM_NODES}}
#SBATCH --gres=gpu:{{NUM_GPUS}}
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=80
#SBATCH --output=jobs-logs/{{MODEL_NAME}}/nodes-{{NUM_NODES}}-gpus-{{NUM_GPUS}}--%j/log.out
#SBATCH --error=jobs-logs/{{MODEL_NAME}}/nodes-{{NUM_NODES}}-gpus-{{NUM_GPUS}}--%j/log.err
#SBATCH --account=<USER_ACCOUNT>
#SBATCH --qos=<USER_QOS>
#SBATCH --exclusive

module purge
module load ucx



# imports
. ./utils.sh

TMP_STATUS_FILE="jobs-logs/$MODEL_NAME/nodes-$SLURM_NNODES-gpus-$NUM_GPUS--$SLURM_JOB_ID/log.status"

check_gpus

if [ -f "$TMP_STATUS_FILE" ]; then
    rm "$TMP_STATUS_FILE"
fi 
touch "$TMP_STATUS_FILE"
export TMP_STATUS_FILE
echo "ray-init" > "$TMP_STATUS_FILE"

# Get nodes
echo "Getting list of nodes..."
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
# Split the nodes into an array
IFS=$'\n' read -r -d '' -a nodes_array <<< "$nodes"
echo "Getting head node ip"
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

# Get the IP addresses for each node
echo "Getting IP addresses for all nodes..."

for node in "${nodes_array[@]}"; do
    node_ip=$(srun --nodes=1 --ntasks=1 -w "$node" hostname --ip-address)
    echo "Node: $node - IP: $node_ip"
done


# Trap errors and call the error handler
trap 'error_handler $LINENO' ERR

port=6379
ip_head=$head_node_ip:$port
echo "IP Head: $ip_head"

# Executed script run_ray.sh, which initializes
# a ray cluster of nodes and devices

# Run on head node
echo "Starting HEAD at $head_node"
srun --unbuffered -n 1 --nodes=1 --gres=gpu:"$NUM_GPUS" -c "$NUM_CPUS" --cpu-bind=none  -w "$head_node" \
    --export=ALL,VLLM_HOST_IP="$head_node_ip" \
        bash run_ray.sh -p "$head_node_ip" -t head &

echo "Starting workers Nodes"

# Run on worker nodes
if [ "$SLURM_NNODES" -gt 1 ]; then

    echo "Starting worker nodes"
    worker_num=$((SLURM_NNODES - 1))
    for ((i = 1; i <= worker_num; i++)); do
        node_i=${nodes_array[$i]}
        echo "Starting WORKER $i at $node_i"
        local_node_ip=$(srun -n 1 -N 1 -c 1 -w "$node_i" hostname --ip-address) 
        srun --unbuffered -n 1 --nodes=1 --gres=gpu:"$NUM_GPUS" -c "$NUM_CPUS" --cpu-bind=none -w "$node_i" \
            --export=ALL,VLLM_HOST_IP="$local_node_ip" \
            bash run_ray.sh -p "$head_node_ip" -t worker &
        sleep 3
    done
else
    echo "Only one node requested, skipping worker node setup."
fi

await_ray_deployment -v

echo "Started all raycluster nodes"

echo "ray-started" > "$TMP_STATUS_FILE"


RUN_STATUS=$(cat "$TMP_STATUS_FILE")
while [ ! "$RUN_STATUS" = "done" ] && [ ! "$RUN_STATUS" = "error" ]; do
    RUN_STATUS=$(cat "$TMP_STATUS_FILE")
done


exit 0