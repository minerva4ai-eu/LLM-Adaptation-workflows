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

class IndexNotExistsError(Exception):
    """Raised when an error occurs during index recreation."""

    def __init__(
        self,
        index_name: str,
    ):
        super().__init__(f"Index '{index_name}' does not exist!")


class DocumentStructureChangedError(Exception):
    """Raised when the document structure has changed and must be recreated and reimported."""

    def __init__(
        self,
        index_name: str,
        url: str,
    ):
        super().__init__(
            f"Document structure for URL '{url}' on index '{index_name}' has changed and must be recreated and reimported!"
        )
