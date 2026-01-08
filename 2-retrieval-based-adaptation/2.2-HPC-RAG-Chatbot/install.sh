#!/usr/bin/env bash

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

set -euo pipefail

# Create and activate a virtualenv, then install dependencies and the project in editable mode.
# Usage: bash install_.sh

###################################################################
# Uncomment out lines 28 & 36 if running on local pc for conda env #
# Otherwise, adapt installation steps to you env management tool  #
###################################################################
# module load miniforge

# Create environment from requirements.yml in .venv folder (this includes pip dependencies)
conda env create -f requirements.yml --prefix ./.venv


echo " Virtual environment ready. Activate with: 'source activate ./.venv'"

# module unload miniforge