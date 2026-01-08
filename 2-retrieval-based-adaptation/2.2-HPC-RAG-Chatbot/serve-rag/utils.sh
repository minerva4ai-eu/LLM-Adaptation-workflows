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

set_env_vars() {
    local silent=false
    
    # Check for -s flag
    if [[ "$1" == "-s" ]]; then
        silent=true
    fi

    # Check if the file exists
    if [ ! -f "$ENV_FILE" ]; then
        echo "Error: $ENV_FILE not found!"
        exit 1
    fi

    # Read the .env file and export each variable
    while IFS='=' read -r key value || [[ -n "$key" ]]; do
        # Ignore commented lines and empty lines
        if [[ ! "$key" =~ ^# && -n "$key" ]]; then
            # Trim leading and trailing whitespace from key
            key=$(echo "$key" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
            
            # Remove inline comments from value (everything after #)
            value=$(echo "$value" | sed 's/#.*$//')
            
            # Trim leading and trailing whitespace from value
            value=$(echo "$value" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
            
            # Expand variables in the value using eval
            expanded_value=$(eval echo "$value")
            
            export "$key=$expanded_value"
            $silent || echo "Exported: $key=$expanded_value"
        fi
    done < "$ENV_FILE"

    $silent || echo "✅ All environment variables from $ENV_FILE have been exported."
}

unset_env_vars() {
    local silent=false
    
    # Check for -s flag
    if [[ "$1" == "-s" ]]; then
        silent=true
    fi

    # Check if the file exists
    if [ ! -f "$ENV_FILE" ]; then
        echo "Error: $ENV_FILE not found!"
        exit 1
    fi

    # Read the .env file and unset each variable
    while IFS='=' read -r key _ || [[ -n "$key" ]]; do
        # Ignore commented lines
        if [[ ! "$key" =~ ^# && -n "$key" ]]; then
            unset "$key"
            $silent || echo "Unset: $key"
        fi
    done < "$ENV_FILE"

    $silent || echo "✅ All environment variables from $ENV_FILE have been unset."
}


# Function to handle errors
error_handler() {
    # Get the exit code of the last executed command
    local exit_code=$? 
    local line_number=$1
    echo "Error occurred in script at line: $line_number, exit code: $exit_code"
    echo "The command causing the error was: '$BASH_COMMAND'"
    echo "error" > "$TMP_STATUS_FILE"
    unset_env_vars
    exit $exit_code
}


check_gpus(){
    echo "Checking on all gpu on all nodes..."
    nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
    for NODE in $nodes; do
        echo "Checking node $NODE..."
        if srun --nodes=1 --ntasks=1 -w "$NODE" nvidia-smi -q -d ECC | grep -q 'Double Bit ECC Errors.*[1-9]'; then
            echo "error" > "$TMP_STATUS_FILE"
            echo "Node $NODE is not operational. Exiting..."
            exit 1
        fi
    done
    echo "All nodes and gpu available and operational!"
}

request(){
    local input_string="$1"  # Get the input argument
    if [ -z "$input_string" ]; then
        echo "Error: No input string provided."
        exit 1
    fi

    local start=$(date +%s%3N)
    response_code=$(curl -o /dev/null -s -w "%{http_code}" \
        -X POST localhost:8000/v1/chat/completions \
        -H "Content-Type: application/json" \
        --data "$input_string")
        
    echo "Test request: $response_code"
    local end=$(date +%s%3N)    
    local elapsed_time=$((end - start))

    # Return the response code and execution time
    echo "Response code: $response_code"
    echo "Execution time: $elapsed_time msec"
    
    # Optionally, export the variables for use outside the function
    export CURL_RESPONSE_CODE="$response_code"
    export CURL_EXECUTION_TIME="$elapsed_time"
}

run_curl_with_data() {
    local concurrency=true  # Default: verbose output enabled
    local flag

    # Parse optional arguments
    while getopts ":c" flag; do
        case $flag in
            c) concurrency=false ;;  # Disable verbose output
            *) echo "Usage: run_curl_with_data <input_string> <repetitions> [-c]" ; return 1 ;;
        esac
    done
    shift $((OPTIND - 1))  # Adjust for optional flags
    local input_string="$1"  # Get the input argument
    local repetitions="$2"  # Number of repetitions of calls
    if [ -z "$input_string" ]; then
        echo "Error: No input string provided."
        exit 1
    fi
    
    if [ -z "$repetitions" ]; then
        request "$input_string"
    else
        #TOTAL_REQUESTS=0
        #TOTAL_TIME=0
        for ((i=0;i<"$repetitions";i++)); do
            if [ "$concurrency" ]; then
                request "$input_string" &
            else
                request "$input_string"
            fi
            #((TOTAL_REQUESTS+=1))
            #((TOTAL_TIME+=CURL_EXECUTION_TIME))
        done
    fi

    #export TOTAL_REQUESTS
    #export TOTAL_TIME
    
}

await_vllm_deployment() {
    local ip="localhost"
    local port=8000
    if [ -n "$1" ]; then
        port="$1"
    fi
    if [ -n "$2" ]; then
        ip="$2"
    fi
    
    MAX_RETRIES=60
    RETRY_DELAY=10
    SERVICE_READY=false
    sleep 60
    i=1
    while [[ $SERVICE_READY != true ]] && [[ $MAX_RETRIES -gt $i ]]; do
        echo "Checking if vllm service is ready (attempt $i/$MAX_RETRIES)..."
        # Send a simple request to check service status
        response_code=$(curl -o /dev/null -s -w "%{http_code}" \
            -X GET "$ip":"$port"/health )

        echo "Response code: $response_code"
        if [ "$response_code" -eq 200 ]; then
            echo "VLLM engine is ready and model is served!"
            SERVICE_READY=true
            continue
        fi

        echo "VLLM engine not ready yet. Retrying in $RETRY_DELAY seconds..."
        ((i+=1))
        sleep $RETRY_DELAY
    done

    if [ "$SERVICE_READY" != true ]; then
        echo "Error: VLLM serve did not start within the timeout period."
        exit 1
    fi
}

await_ray_deployment() {
    local head_node_ip="localhost"
    local head_node_port=8265
    local verbose=true  # Default: verbose output enabled
    local flag

    # Parse optional arguments
    while getopts ":v" flag; do
        case $flag in
            v) verbose=false ;;  # Disable verbose output
            *) echo "Usage: await_ray_deployment [-v]" ; return 1 ;;
        esac
    done
    shift $((OPTIND - 1))  # Adjust for optional flags

    if [ -n "$1" ]; then
        head_node_ip="$1"
    fi
    if [ -n "$2" ]; then
        head_node_port="$2"
    fi

    # Wait for the service to be ready
    MAX_RETRIES=30  # Number of attempts before giving up
    RETRY_DELAY=10   # Seconds between attempts
    SERVICE_READY=false

    i=1
    url_cluster_status="$head_node_ip:$head_node_port/api/cluster_status"

    while [[ $SERVICE_READY != true ]] && [[ $MAX_RETRIES -gt $i ]]; do
        $verbose && echo "Checking if ray cluster is ready (attempt $i/$MAX_RETRIES)..."

        # Send a simple request to check service status
        response_code=$(curl -o /dev/null -s -w "%{http_code}" \
            -X GET "$url_cluster_status")

        if [ "$response_code" -eq 200 ]; then
            # Fetch the cluster status and check the health of all worker nodes
            response=$(curl -s "$url_cluster_status")
            active_node_count=$(echo "$response" | grep -oP '"activeNodes":\s*\{[^{}]*\}' | grep -o 'node' | wc -l)

            $verbose && echo "Found $active_node_count alive nodes on ray cluster..."

            if [ "$active_node_count" -eq "$NUM_NODES" ]; then
                SERVICE_READY=true
                $verbose && echo "All worker nodes are healthy and ready! Ray cluster is up and running"
                $verbose && ray status
            else
                $verbose && echo "Not all worker nodes are ALIVE. Retrying in $RETRY_DELAY seconds..."
            fi
        else
            $verbose && echo "$url_cluster_status response code: $response_code"
            $verbose && echo "Exit code: $?"
        fi
        ((i+=1))
        sleep $RETRY_DELAY
    done

    if [ "$SERVICE_READY" != true ]; then
        $verbose && echo "Error: Ray cluster did not start within the timeout period."
        exit 1
    fi
}
