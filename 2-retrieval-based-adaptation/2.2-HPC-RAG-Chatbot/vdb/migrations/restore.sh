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
    n) BACKUP_NAME="$OPTARG" ;;
    *)
      echo "Usage: ./restore.sh -n <backup_version_name> "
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
    
if [ -z "$BACKUP_NAME" ] ; then
    echo "
Usage: ./restore.sh -n <backup_version_name>

-n <backup_version_name>            The unique name or identifier for the backup to restore.
Description:
- This script manages database restoration by restoring the specified backup version.
- Use this script to restore the database to a previous state using the specified backup version."
    exit 1
fi

echo "Starting backup restoration: $BACKUP_NAME at $TIMESTAMP"
echo "Logging to $LOG_FILE"

# Run migration and log output

export PYTHON_UNBUFFERED=1  # Ensure real-time logging
# Convert script path to module path
PYTHON_MODULE=$(echo "$PYTHON_SCRIPT" | sed 's/\.py$//' | tr '/' '.')
echo "Restoration Name: $BACKUP_NAME"

RESPONSE=$(curl -X POST \
    -H "Content-Type: application/json" \
    -d '{ "id": "'"$BACKUP_NAME"'" }' \
    http://localhost:3322/v1/backups/filesystem/"$BACKUP_NAME"/restore)
STATUS=$?

echo "$RESPONSE"
if [ $STATUS -eq 0 ]; then
    RESULT="SUCCESS"
else
    RESULT="FAILURE"
fi

# Update registry
echo "$TIMESTAMP | $BACKUP_NAME | BACKUP-RESTORATION | $RESULT | $LOG_FILE" >> "$REGISTRY_FILE"

echo "Backup restoration $BACKUP_NAME finished with status: $RESULT"
echo "Registry log updated: $REGISTRY_FILE"