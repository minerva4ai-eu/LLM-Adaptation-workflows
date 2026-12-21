"""Drop caches after validation, after checkpoints and every `every` steps. Put next to lit.py."""
import gc
import mmap
import os
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


class DropCache(Callback):
    def __init__(self, cfg, every: int = 50):
        self.every, self.save_every = every, int(cfg.train.save_every)
        self.milestone = int(cfg.train.milestone_every)
        self.dirs = [cfg.data.output_dir, cfg.train.output_dir]
        self.last, self.after_val = 0, False

    def on_validation_end(self, trainer, pl_module):
        self.after_val = True

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        step = trainer.global_step
        new_step = step != self.last
        due = new_step and any(n > 0 and step % n == 0 for n in (self.every, self.save_every, self.milestone))
        self.last = step
        if due or self.after_val:
            self.after_val = False
            self._drop(trainer)

    def _drop(self, trainer):
        gc.collect()
        torch.cuda.empty_cache()                      # PyTorch allocator cache
        ds = getattr(trainer.datamodule, "train_ds", None)
        mm = getattr(getattr(ds, "blocks", None), "_mmap", None)
        if mm is not None:
            mm.madvise(mmap.MADV_DONTNEED)            # mapped pages of train.npy
        if trainer.local_rank != 0:
            return
        for d in self.dirs:                           # Linux page cache of data + checkpoints
            for f in Path(d).rglob("*"):
                try:
                    if not f.is_file():
                        continue
                    fd = os.open(f, os.O_RDONLY)
                    try:
                        os.fsync(fd)                  # unwritten pages can't be dropped
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass                              # e.g. old checkpoint just removed