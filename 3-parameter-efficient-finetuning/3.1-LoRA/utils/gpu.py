"""GPU memory reporting and tracking helpers (NVIDIA via CUDA/nvidia-smi, AMD via HIP/rocm-smi)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

GB = 1024**3

MemorySource = Literal["torch", "nvidia-smi", "rocm-smi"]


@dataclass
class GPUMemoryInfo:
    """Memory usage of a single GPU, in GiB."""
    
    total_gb: float
    used_gb: float
    free_gb: float
    source: MemorySource
    
    def __str__(self) -> str:
        return (
            f"GPU memory[{self.source}]: "
            f"{self.used_gb:.2f} / {self.total_gb:.2f} GiB used "
            f"({self.free_gb:.2f} GiB free)"
        )
    
    
@dataclass(frozen=True)
class TorchMemorySnapshot:
    """Torch allocator counters at a point in time, in GiB."""
    
    allocated_gb: float
    reserved_gb: float
    
    @classmethod
    def now(cls) -> TorchMemorySnapshot:
        """Capture current counters; raises if no CUDA/HIP devices is visible."""
        import torch
        
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA/HIP device available for memory tracking.")
        return cls(
            allocated_gb=round(torch.cuda.memory_allocated() / GB, 2),
            reserved_gb=round(torch.cuda.memory_reserved() / GB, 2),
        )


@dataclass
class TrainingMemoryReport:
    """GPU memory before training vs. peak reached during it, in GiB."""
    
    before: TorchMemorySnapshot
    peak: TorchMemorySnapshot = field(init=False)
    
    def __post_init__(self) -> None:
        self.peak = self.before
        
    def __str__(self) -> str:
        return (
            f"Before training: {self.before.allocated_gb:.2f} GiB allocated, "
            f"{self.before.reserved_gb:.2f} GiB reserved.\n"
            f"Peak during training: {self.peak.allocated_gb:.2f} GiB allocated, "
            f"{self.peak.reserved_gb:.2f} GiB reserved."
        )


def _from_bytes(total: int, free: int, source: MemorySource) -> GPUMemoryInfo:
    # mem_get_info can briefly report out-of-range values under memory contention
    free = min(max(free, 0), total)
    return GPUMemoryInfo(
        total_gb=round(total / GB, 2),
        used_gb=round((total - free) / GB, 2),
        free_gb=round(free / GB, 2),
        source=source,
    )


def _from_mib(tota_mib: int, used_mib: int, free_mib: int, source: MemorySource) -> GPUMemoryInfo:
    total = tota_mib * 1024**2
    return GPUMemoryInfo(
        total_gb=round(total / GB, 2),
        used_gb=round(used_mib * 1024**2 / GB, 2),
        free_gb=round((total - used_mib * 1024**2) / GB, 2),
        source=source,
    )
    

def _run_command(args: list[str]) -> str:
    result = subprocess.run(args, capture_output=True, text=True, timeout=10, check=True)
    return result.stdout


def _nvidia_smi_memory() -> GPUMemoryInfo | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        output = _run_command(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ]
        )
        total, used, free = (int(v) for v in output.strip().split(","))
        return _from_mib(total, used, free, "nvidia-smi")
    except (subprocess.SubprocessError, ValueError):
        return None
    

def _rocm_smi_memory() -> GPUMemoryInfo | None:
    if shutil.which("rocm-smi") is None:
        return None
    try:
        # rocm-smi reports VRAM in bytes, one line per GPU after a CSV header
        output = _run_command(
            [
                "rocm-smi",
                "--showmeinfo",
                "vram",
                "--csv",
            ]
        )
        lines = (ln for ln in output.splitlines() if ln.strip() and not ln.lower().startswith("device"))
        total, _, free = (int(v) for v in next(lines).split(",")[-3:])
        return _from_bytes(total, free, "rocm-smi")
    except (subprocess.SubprocessError, ValueError):
        return None


def get_gpu_memory() -> GPUMemoryInfo | None:
    """Return memory usage of the first visible GPU, or None if no GPU is found.
    
    Tries, in order: PyTorch (CUDA on NVIDIA, HIP on AMD), ``nvidia-smi``, then ``rocm-smi``.
    Values are in GiB.
    """
    try:
        import torch
        
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return _from_bytes(total, free, "torch")
    except ImportError:
        pass
    
    return _nvidia_smi_memory() or _rocm_smi_memory()


@contextmanager
def track_peak_memory() -> Generator[TrainingMemoryReport, None, None]:
    """Track GPU memory before vs. peak reached inside the ``with`` block.
    
    Usage:
        with track_peak_memory() as mem:
            trainer.train()
        print(mem)
    
    Peak counters are reset on entry, so the reported peak reflects only the block's workload.
    Works on both CUDA (NVIDIA) and HIP (AMD) devices.
    """
    import torch
    
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA/HIP device available for memory tracking.")
    
    torch.cuda.reset_peak_memory_stats()
    report = TrainingMemoryReport(before=TorchMemorySnapshot.now())
    try:
        yield report
    finally:
        report.peak = TorchMemorySnapshot(
            allocated_gb=round(torch.cuda.max_memory_allocated() / GB, 2),
            reserved_gb=round(torch.cuda.max_memory_reserved() / GB, 2),
        )


def release_memory(*objects: Any) -> None:
    """Free GPU memory held by models/tensors without restarting the kernel.
    
    Drops reference, then returns cached blocks to the driver so the next model can be loaded.
    Works on CUDA (NVIDIA) and HIP (AMD) alike.
    """
    import gc

    import torch
    
    for obj in objects:
        if isinstance(obj, torch.nn.Module):
            # LoRA adapters hold references back into the base model
            for child in list(obj.modules()):
                del child
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
