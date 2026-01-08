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

import weaviate

from config.db import get_config as vdbconfig


# Connect to Weaviate
def get_client(
    host: str = vdbconfig().host,
    port: int = vdbconfig().port,
    grpc_port: int = vdbconfig().grpc_port,
) -> weaviate.WeaviateClient:
    return weaviate.connect_to_local(
        host=host,
        port=port,
        grpc_port=grpc_port,
        skip_init_checks=True,
    )


def get_async_client(
    host: str = vdbconfig().host,
    port: int = vdbconfig().port,
    grpc_port: int = vdbconfig().grpc_port,
) -> weaviate.WeaviateAsyncClient:
    return weaviate.use_async_with_local(
        host=host,
        port=port,
        grpc_port=grpc_port,
    )


def check_readiness():
    from time import sleep

    client = get_client()

    is_ready = client.is_ready()
    try:
        print(f"check_readiness() | is_ready: {is_ready}")
        while not is_ready:
            is_ready = client.is_ready()
            print("check_readiness() | sleeping for 10...")
            sleep(10)
    except Exception as e:
        raise Exception from e
    finally:
        client.close()


def check_healthy():
    client = get_client()

    try:
        is_ready = client.is_ready()
    except Exception as e:
        raise Exception from e
    finally:
        client.close()
    return is_ready


if __name__ == "__main__":
    # check that weaviate db is healthy and running
    check_readiness()
