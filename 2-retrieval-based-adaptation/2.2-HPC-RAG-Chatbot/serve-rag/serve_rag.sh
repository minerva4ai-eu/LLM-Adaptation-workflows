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

trap 'error_handler $LINENO' ERR

module load singularity

########################################################################
# Uncomment lines 27-28 & 75-77 to load and run with conda environment #
# Must be adapted in case of different virtual environment tool        #
########################################################################
# module load miniforge
# source activate "$VENV_PATH_ACTIVATE"
export ENV_FILE=".env"

. ./utils.sh
set_env_vars


# Start the Weaviate database
echo "Starting Weaviate DB instance..."
singularity run \
    --network host \
    --nv \
    --bind "$HOST_WEAVIATE_DATA":/var/lib/weaviate \
    --env QUERY_DEFAULTS_LIMIT=25 \
    --env AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
    --env PERSISTENCE_DATA_PATH=/var/lib/weaviate \
    --env CLUSTER_HOSTNAME=node1 \
    "$HOST_VDB_IMAGE" \
        --host 0.0.0.0 \
        --port "$WEAVIATE_PORT" \
        --scheme http & 
sleep 5

echo "Check Weaviate DB is running..."
# Check if the Weaviate DB is running
singularity exec \
    --env-file "$ENV_FILE" \
    --network host \
    --pwd /app \
    "$HOST_RAG_IMAGE" python -m vdb.weaviate_client
# python -m vdb.weaviate_client
echo "Weaviate vector db health and running!"

CMD="singularity exec \
    --env-file $ENV_FILE \
    --network host --nv  \
    --pwd /app \
    "

# Commands to run if using singularity image rag-api.sif (suggested)
CMD_API_RAG="$CMD $HOST_RAG_IMAGE python -u -m engine.apis.api_rag"
CMD_API_MODEL="$CMD $HOST_RAG_IMAGE python -u -m engine.apis.api_model"

#####################################################
# Commands to run if using local python environment #
# For production purposes on HPC, not encouraged    #
#####################################################
#cd ..
#CMD_API_RAG="python -u -m engine.apis.api_rag"
#CMD_API_MODEL="python -u -m engine.apis.api_model"

echo -e "$CMD_API_RAG"
eval "$CMD_API_RAG" &

sleep 5 

# Export RAG ports
echo "ssh -N -R $EXPORT_RAG_API_PORT:localhost:$RAG_API_PORT alogin2"
nohup ssh -N -R "$EXPORT_RAG_API_PORT":localhost:"$RAG_API_PORT" alogin2 &

echo -e "$CMD_API_MODEL"
eval "$CMD_API_MODEL" &

sleep 5
# Export vllm model's ports
echo "ssh -N -R $EXPORT_VLLM_PORT:localhost:$MODEL_API_PORT alogin2"
nohup ssh -N -R "$EXPORT_VLLM_PORT":localhost:"$MODEL_API_PORT" alogin2 &



