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

# Combined script to load .env and activate virtual environment

# Load environment variables

# Activate virtual environment
# Comment out line 9 if running on a local pc and not an HPC
module load miniforge
source activate ./.venv

export ENV_FILE="./serve-rag/.env"
source ./serve-rag/utils.sh
set_env_vars

echo "✅ Virtual environment activated with '$ENV_FILE' variables loaded"
echo "Python path: $(which python)"
echo "Active environment variables from '$ENV_FILE' are now available"