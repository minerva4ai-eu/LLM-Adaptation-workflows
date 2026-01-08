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


import os


class VllmConfig:
    def __init__(
        self,
    ):
        self.url = os.environ["VLLM_API_URL"]
        self.models_dir = os.environ["MODELS_DIR"]
        self.model_name = os.environ["MODEL_NAME"]
        self.model_path = f"{self.models_dir}/{self.model_name}"

    def __str__(self):
        repr = ""
        for k, v in self.__dict__.items():
            repr += f"{k}: {v}\n"
        return repr


vllmconfig = VllmConfig()


def get_config():
    return vllmconfig
