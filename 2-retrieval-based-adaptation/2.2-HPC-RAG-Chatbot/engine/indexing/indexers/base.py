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

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llama_index.core.ingestion import IngestionPipeline

    from documentation.types import DOC_TYPE_HANDLERS


class BaseIndexer(ABC):
    entry_name: str
    index_name: str
    handler: "DOC_TYPE_HANDLERS"
    pipeline: "IngestionPipeline"

    def __init__(
        self,
        entry_name: str,
        index_name: str,
        doc_handler: "DOC_TYPE_HANDLERS",
        pipeline: "IngestionPipeline",
        docs_dir: str,
        **kwargs,
    ):
        self.entry_name = entry_name
        self.index_name = index_name
        self.doc_handler = doc_handler
        self.pipeline = pipeline
        self.docs_dir = docs_dir

    def __str__(self):
        return f"{self.__class__.__name__}"

    def __repr__(self):
        return self.__str__()

    @abstractmethod
    def to_docs(self, *args, **kwargs):
        raise NotImplementedError("to_docs method must be implemented by subclasses.")

    @abstractmethod
    def index(self, *args, **kwargs):
        raise NotImplementedError("Index method must be implemented by subclasses.")
