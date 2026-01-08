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

# Usage: ./migrate.sh -n <migration_name> -c <migration_python_command> [additional_args]
# Example: ./migrate.sh -n add_new_collection -c ./migrations/add_new_collection.py --arg1 val1 --arg2 val2

while getopts "n:c:" opt; do
  case $opt in
    n) MIGRATION_NAME="$OPTARG" ;;
    c) PYTHON_SCRIPT="$OPTARG" ;;
    *)
      echo "Usage: ./migrate.sh -n <migration_name> -c <migration_python_command> -- [additional_args]"
      exit 1
      ;;
  esac
done
shift $((OPTIND -1))

LOG_DIR="./vdb/migrations/migration_logs"
REGISTRY_FILE="./vdb/migrations/migration_registry.log"
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
MIGRATION_IDENTIFIER="${TIMESTAMP}_${MIGRATION_NAME}"
LOG_FILE="$LOG_DIR/$MIGRATION_IDENTIFIER.log"

mkdir -p "$LOG_DIR"
    
if [ -z "$MIGRATION_NAME" ] || [ -z "$PYTHON_SCRIPT" ]; then
    echo "Usage: ./migrate.sh -n <migration_name> -c <migration_python_command> [additional_args]

-n <migration_name>            A unique name or identifier for this migration run.
-c <migration_python_command>  The Python command to execute for the migration.
[additional_args]              Optional arguments to pass to the Python migration command.

Description:
- This script manages database migrations by executing the specified Python migration script.
- All standard output and errors from the migration are logged to a timestamped log file in ./migration_logs.
- After execution, the script updates ./migration_registry.log with the migration name, timestamp, result (SUCCESS/FAILURE), and log file path.
- Use this script to track and audit all migration runs in your project.

Example:
    bash migrate.sh -n add_new_collection -c ./migrations/add_new_collection.py --arg1 val1 --arg2 val2
"
    exit 1
fi

echo "Starting migration: $MIGRATION_NAME at $TIMESTAMP"
echo "Logging to $LOG_FILE"

# Run migration and log output

export PYTHON_UNBUFFERED=1  # Ensure real-time logging
# Convert script path to module path
PYTHON_MODULE=$(echo "$PYTHON_SCRIPT" | sed 's/\.py$//' | tr '/' '.')
echo "Migration Name: $MIGRATION_NAME"

echo "Creating temporary database backup with id '$MIGRATION_IDENTIFIER'.."
DB_PORT=3322
curl -X POST \
    -H "Content-Type: application/json" \
    -d '{ "id": "'"$MIGRATION_IDENTIFIER"'" }' \
    http://localhost:"$DB_PORT"/v1/backups/filesystem

migration_command="python -m $PYTHON_MODULE -- $@ > $LOG_FILE 2>&1"
echo "Python Command: $migration_command"
python -m $PYTHON_MODULE $@ > $LOG_FILE 2>&1
STATUS=$?

if [ $STATUS -eq 0 ]; then
    RESULT="SUCCESS"
else
    RESULT="FAILURE"
fi

# Update registry
echo "$TIMESTAMP | $MIGRATION_NAME | $migration_command | $RESULT | $LOG_FILE" >> "$REGISTRY_FILE"

echo "Migration $MIGRATION_NAME finished with status: $RESULT"
echo "Registry log updated: $REGISTRY_FILE"