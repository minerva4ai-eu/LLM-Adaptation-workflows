#!/bin/bash
########## IMPORTANT ############################################
# Script is meant to be ran on local pc, not on HPC.            #
# It will create a double SSH tunnel to access Jupyter Notebook #
# running on HPC compute node.                                  #
#################################################################


# ============================
# USER CONFIGURATION
# ============================
SERVER_PORT=8888
HPC_USERNAME="XXXXXX"
PRIVATE_DIR="/home/bsc/$HPC_USERNAME/sockets"
HPC_LOGIN_NODE="alogin1.bsc.es"
COMPUTE_NODE="XXXXXX"

# Log files for each tunnel
LOG_COMPUTE="logs/compute_to_login.log"
LOG_LOCAL="logs/login_to_local.log"


# ============================
# Function to stop tunnels
cleanup() {
    echo
    echo "Cleaning up tunnels..."
    # Check if PIDs exist and are running
    [[ -n "$PID_STEP1" ]] && kill -0 $PID_STEP1 2>/dev/null && echo "Stopping Step1: $PID_STEP1" && kill $PID_STEP1
    [[ -n "$PID_STEP2" ]] && kill -0 $PID_STEP2 2>/dev/null && echo "Stopping Step2: $PID_STEP2" && kill $PID_STEP2
    echo "Cleanup done."
}

# Trap EXIT, INT (Ctrl+C), and TERM signals to ensure cleanup runs
trap cleanup EXIT INT TERM

# ============================

# ============================
# STEP 1: Compute -> Login Node
# ============================
echo "Step 1: Forwarding compute node port to login node socket..."
#ssh ${HPC_USERNAME}@${HPC_LOGIN_NODE} "cd ${PRIVATE_DIR} && rm -f socket.sock" 

nohup ssh ${HPC_USERNAME}@${HPC_LOGIN_NODE} "cd ${PRIVATE_DIR} && rm -f socket.sock && ssh -N -L ${PRIVATE_DIR}/socket.sock:localhost:${SERVER_PORT} ${COMPUTE_NODE}" > "$LOG_COMPUTE" 2>&1 &

PID_STEP1=$!
echo "Step 1 running in background with PID $PID_STEP1 (log: $LOG_COMPUTE)"

# Wait a moment for tunnel to start
sleep 2

# ============================
# STEP 2: Login Node -> Local Machine
# ============================
echo "Step 2: Forwarding login node socket to local port $SERVER_PORT..."
nohup ssh -N \
    -o ExitOnForwardFailure=yes \
    -L ${SERVER_PORT}:${PRIVATE_DIR}/socket.sock \
    ${HPC_USERNAME}@${HPC_LOGIN_NODE} \
    > "$LOG_LOCAL" 2>&1 &

PID_STEP2=$!
echo "Step 2 running in background with PID $PID_STEP2 (log: $LOG_LOCAL)"


# ============================
# LOOP DOUBLE-CHECK BEFORE STOPPING
# ============================
while true; do
    echo
    echo "Press ENTER to stop tunnels..."
    read -r  # First ENTER press

    echo "Double check: Press ENTER again to confirm stopping tunnels, or type 'no' to keep them running."
    read -r input  # Second press or 'no'
    input=${input,,}  # lowercase

    if [[ -z "$input" ]]; then
        echo "Stopping tunnels..."
        exit 0  # triggers cleanup
    elif [[ "$input" == "no" || "$input" == "n" ]]; then
    	    echo "Tunnels will continue running. Returning to prompt..."
        continue  # go back to the first ENTER prompt
    else
        echo "Invalid input. Returning to prompt..."
        continue
    fi
done

