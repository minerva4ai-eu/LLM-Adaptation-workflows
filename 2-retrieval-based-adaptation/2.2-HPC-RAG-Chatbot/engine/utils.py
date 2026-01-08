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

import functools
import time

import torch
from ray.util.state import list_nodes

def timeit(func):
    """Decorator that times the execution of a function and prints the elapsed time."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()  # Start timing
        result = func(*args, **kwargs)  # Execute the function
        end_time = time.time()  # End timing
        elapsed_time = end_time - start_time  # Compute elapsed time
        print(f"⏱️ Function '{func.__name__}' executed in {elapsed_time:.6f} seconds")
        return result

    return wrapper


def atimeit(func):
    """Async decorator that times the execution of an async function and prints the elapsed time."""

    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        start_time = time.time()  # Start timing
        result = await func(
            *args, **kwargs
        )  # Await the function instead of using asyncio.run()
        end_time = time.time()  # End timing
        elapsed_time = end_time - start_time  # Compute elapsed time
        print(f"⏱️ Function '{func.__name__}' executed in {elapsed_time:.6f} seconds")
        return result

    return wrapper

def get_best_gpu(min_required_mem: float) -> int:
    nodes = list_nodes()
    for node in nodes:
        print("Node: %s", node.node_id)
        print("Total GPUs: %s", node.resources_total)
    """Selects the GPU with the most available memory."""
    if not torch.cuda.is_available():
        print("No CUDA device available.")
        raise RuntimeError("No CUDA device available.")

    best_gpu = None
    max_free_mem = 0

    for d in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(d)
        free_mem = torch.cuda.mem_get_info(d)[0]  # Free memory in bytes

        print(f"GPU {d}: {props.name}, Free Memory: {free_mem / 1e9:.2f} GB")

        if free_mem > max_free_mem:
            max_free_mem = free_mem
            best_gpu = d

    if best_gpu is None:
        print("No suitable GPU found.")
        raise RuntimeError("No suitable GPU found.")

    if max_free_mem < (min_required_mem * 1024 ^ 3):
        print(
            "Not enough VRAM on GPU:%s. max_free_mem = %s < min_required_mem = %s",
            best_gpu,
            max_free_mem,
            min_required_mem,
        )
        raise RuntimeError(
            f"Not enough VRAM on GPU:{best_gpu}. max_free_mem = {max_free_mem} < min_required_mem = {min_required_mem}",
        )

    print(f"Using GPU {best_gpu} with {max_free_mem / 1e9:.2f} GB free.")
    return best_gpu