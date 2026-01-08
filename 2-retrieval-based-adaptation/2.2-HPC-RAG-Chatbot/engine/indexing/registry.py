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

import logging

from engine.indexing.indexers.types import (
    BSCUserDocsIndexer,
)

logger = logging.getLogger(__name__)


DOCUMENTATION_COLLECTIONS = {
    "bsc-user_documentation": BSCUserDocsIndexer(),
}

AVAILABLE_ENTRIES = [h.entry_name for h in DOCUMENTATION_COLLECTIONS.values()]
AVAILABLE_INDEXES = list(
    set([h.index_name for h in DOCUMENTATION_COLLECTIONS.values()])
)
