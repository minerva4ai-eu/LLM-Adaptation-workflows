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

from typing import TYPE_CHECKING

from weaviate.classes.query import Filter

from vdb.weaviate_client import get_client

if TYPE_CHECKING:
    pass


def delete_url(collection: str, url: str):
    wclient = get_client()

    try:
        coll = wclient.collections.get(collection)
        coll.data.delete_many(where=Filter.by_property("url").equal(url))
    except Exception as e:
        raise Exception from e
    finally:
        wclient.close()

    return
