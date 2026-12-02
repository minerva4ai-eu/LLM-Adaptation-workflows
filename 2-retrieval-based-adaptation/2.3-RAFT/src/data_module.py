"""LightningDataModule wrapping RAFTDataset."""

from __future__ import annotations

import os
import random
from collections import defaultdict
from typing import Optional
import lightning as L
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer

from .dataset import RAFTDataset

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _collate_fn(batch: list[dict], pad_token_id: int) -> dict:
    """Dynamic padding collator."""
    from torch.nn.utils.rnn import pad_sequence

    input_ids = pad_sequence(
        [x["input_ids"] for x in batch],
        batch_first=True,
        padding_value=pad_token_id,
    )
    attention_mask = pad_sequence(
        [x["attention_mask"] for x in batch],
        batch_first=True,
        padding_value=0,
    )
    labels = pad_sequence(
        [x["labels"] for x in batch],
        batch_first=True,
        padding_value=-100,
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class RAFTDataModule(L.LightningDataModule):
    def __init__(
        self,
        model_id: str,
        train_path: str,
        eval_path: str,           
        batch_size: int = 4,
        num_workers: int = 4,
        max_length: int = 2048,
        enable_thinking: bool = False,
        val_split: float = 0.1,  
        seed: int = 42,
        validate_limit: Optional[int] = 2000,  
    ):
        super().__init__()
        self.model_id = model_id
        self.train_path = train_path
        self.eval_path = eval_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_length = max_length
        self.enable_thinking = enable_thinking
        self.val_split = val_split
        self.seed = seed
        self.validate_limit = validate_limit

    def _is_global_zero(self) -> bool:
        trainer = getattr(self, "trainer", None)
        if trainer is not None:
            return trainer.is_global_zero
        rank = os.environ.get(
            "RANK", os.environ.get("SLURM_PROCID", os.environ.get("LOCAL_RANK", "0"))
        )
        return rank == "0"

    def setup(self, stage: Optional[str] = None):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(
            f"[RAFTDataModule] pad_token={self.tokenizer.pad_token!r} "
            f"pad_token_id={self.tokenizer.pad_token_id}  "
            f"enable_thinking={self.enable_thinking}  val_split={self.val_split}"
        )

        full_train = RAFTDataset(
            self.train_path, self.tokenizer, self.max_length,
            is_eval_fmt=False, enable_thinking=self.enable_thinking,
        )

        if self._is_global_zero():
            print(
                f"[RAFTDataModule] Validating training set "
                f"(limit={self.validate_limit})..."
            )
            full_train.validate(limit=self.validate_limit)
        else:
            print("[RAFTDataModule] Skipping validate() on non-zero rank.")

        if not (0.0 < self.val_split < 1.0):
            raise ValueError(f"val_split must be in (0, 1), got {self.val_split}")

        n_rows = len(full_train)
        groups: dict[str, list[int]] = defaultdict(list)
        for i in range(n_rows):
            gid = full_train._read_row(i).get("source_chunk_id")
            groups[str(gid) if gid is not None else f"__row_{i}"].append(i)

        keys = sorted(groups)
        random.Random(self.seed).shuffle(keys)

        n_val_target = max(1, int(n_rows * self.val_split))
        val_idx: list[int] = []
        for key in keys:
            if len(val_idx) >= n_val_target:
                break
            val_idx.extend(groups[key])

        val_set = set(val_idx)
        train_idx = [i for i in range(n_rows) if i not in val_set]
        if not train_idx:
            raise ValueError(
                f"val_split={self.val_split} leaves no training examples "
                f"(len(full_train)={n_rows})."
            )

        self.train_ds = Subset(full_train, train_idx)
        self.val_ds = Subset(full_train, sorted(val_idx))
        n_train, n_val = len(train_idx), len(val_idx)
        print(
            f"[RAFTDataModule] Split: {n_train} train / {n_val} val rows "
            f"({len(keys)} source chunks, split by chunk; "
            f"held out from {self.train_path}, seed={self.seed})"
        )
        self.generation_eval_ds = RAFTDataset(
            self.eval_path, self.tokenizer, self.max_length,
            is_eval_fmt=True, enable_thinking=self.enable_thinking,
        )
        print(
            f"[RAFTDataModule] Loaded {len(self.generation_eval_ds)} closed-book "
            f"samples from {self.eval_path} (not used for val/loss)."
        )

    def _collate(self, batch):
        return _collate_fn(batch, self.tokenizer.pad_token_id)

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self._collate,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )