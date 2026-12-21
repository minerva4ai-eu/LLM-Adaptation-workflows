def get_dtype(name: str):
    import torch
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def get_device():
    import torch
    if torch.cuda.is_available():            # also true on AMD GPUs (ROCm exposes the CUDA API)
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def hard_exit(code: int = 0):
    """Flush and leave WITHOUT interpreter finalization. Streaming Hugging Face datasets leave pyarrow/fsspec
    threads alive; at normal shutdown they can abort the process ("PyGILState_Release ... finalizing") and turn a
    successful run into a non-zero exit code (= a FAILED sbatch job)."""
    import logging
    import os
    import sys
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code))


def run_then_exit(fn, *args):
    """Run fn(*args); exit 0 on success, 1 (with traceback) on error. Never returns."""
    import sys
    import traceback
    code = 0
    try:
        fn(*args)
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        code = 1
    hard_exit(code)
