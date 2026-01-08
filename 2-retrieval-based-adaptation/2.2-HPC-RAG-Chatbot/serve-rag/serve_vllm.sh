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

# imports
. ./utils.sh

#trap 'error_handler $LINENO' ERR

echo "vllm-serving" > "$TMP_STATUS_FILE"

SERVE_CMD="vllm serve $MODEL_PATH \
    --port=$VLLM_PORT \
    --device cuda \
    --enforce-eager \
    --trust-remote-code \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --distributed-executor-backend=ray \
    --max-model-len 20000 "


if [ "$PIPELINE_PARALLELIZATION" == 1 ]; then
    echo "Using pipeline & tensor parallelization"
    SERVE_CMD="$SERVE_CMD \
        --tensor-parallel-size $NUM_GPUS \
        --pipeline-parallel-size $NUM_NODES" 

elif [ "$PIPELINE_PARALLELIZATION" == 2 ]; then
    echo "Using pipeline & tensor parallelization"
    TENSOR_SIZE=$((NUM_GPUS * 2)) 
    PIPELINE_SIZE=$((NUM_NODES / 2))
    SERVE_CMD="$SERVE_CMD \
        --tensor-parallel-size $TENSOR_SIZE \
        --pipeline-parallel-size $PIPELINE_SIZE"

else
    echo "Using ONLY tensor parallelization"
    tensor_parallel_size=$((NUM_GPUS*NUM_NODES))
    SERVE_CMD="$SERVE_CMD \
        --tensor-parallel-size $tensor_parallel_size" 
fi

echo "$SERVE_CMD"
eval "$SERVE_CMD" &

await_vllm_deployment "$VLLM_PORT"

echo "vllm-up-running" > "$TMP_STATUS_FILE"
