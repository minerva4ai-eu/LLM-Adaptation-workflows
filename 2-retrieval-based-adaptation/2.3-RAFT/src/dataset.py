"""
RAFT Dataset — consumes adastra_raft_hf.jsonl directly.
"""


from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset


# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful assistant for HPC systems. "
    "When documentation excerpts are provided, base your answer strictly on them. "
    "If the context does not contain enough information, say so explicitly. "
    "Be precise and concise."
)

# ── Message builders ──────────────────────────────────────────────────────────

def _build_messages_from_hf(sample: dict) -> tuple[str, str]:
    """
    Parse a raft_hf.jsonl row (Gorilla-style RAFT format).

    Returns:
        user_message       -> sample["instruction"], used verbatim
        assistant_message  -> sample["cot_answer"]
    """
    missing = [k for k in ("instruction", "cot_answer") if k not in sample]
    if missing:
        raise KeyError(
            f"RAFT training sample is missing required field(s) {missing}. "
            f"Got keys: {sorted(sample.keys())}. "
            "Expected Gorilla-style RAFT fields: instruction, cot_answer "
            "(not input/output)."
        )

    user_msg = sample["instruction"].strip()
    answer = sample["cot_answer"].strip()

    if not user_msg:
        raise ValueError("Sample 'instruction' field is empty after stripping.")
    if not answer:
        raise ValueError("Sample 'cot_answer' field is empty after stripping.")

    return user_msg, answer


def _build_messages_from_eval(sample: dict) -> tuple[str, str]:
    """
    Parse an eval_ds.json/jsonl row.

    Returns:
        user_message
        expected_answer
    """
    question = sample["question"]
    answer = sample["expected_answer"]

    user_msg = f"### Question:\n{question}"

    return user_msg, answer


# ── Chat template helpers ─────────────────────────────────────────────────────

def _make_messages(
    user_msg: str,
    assistant_msg: str | None = None,
) -> list[dict[str, str]]:
    """
    Construct the chat messages.

    If assistant_msg is None, the conversation ends after the user message.
    """
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_msg,
        },
    ]

    if assistant_msg is not None:
        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg,
            }
        )

    return messages


def _apply_chat_template_text(
    tokenizer,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> str:
    """
    Apply the tokenizer chat template and return text.
    """
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _get_full_and_prefix_ids(
    tokenizer,
    user_msg: str,
    assistant_msg: str,
    enable_thinking: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    full_messages = _make_messages(user_msg, assistant_msg)
    prefix_messages = _make_messages(user_msg, None)

    full_text = _apply_chat_template_text(
        tokenizer, full_messages, add_generation_prompt=False, enable_thinking=enable_thinking,
    )
    prefix_text = _apply_chat_template_text(
        tokenizer, prefix_messages, add_generation_prompt=True, enable_thinking=enable_thinking,
    )

    full_ids = _tokenize_text(tokenizer, full_text)
    prefix_ids = _tokenize_text(tokenizer, prefix_text)

    prefix_len = prefix_ids.numel()
    if not torch.equal(full_ids[:prefix_len], prefix_ids):
        raise ValueError(
            "Chat template prefix/full mismatch — label masking would be "
            "corrupted for this example.\n"
            f"prefix_text tail:  ...{prefix_text[-150:]!r}\n"
            f"full_text at same offset: ...{full_text[:len(prefix_text)][-150:]!r}\n"
            "Usually caused by add_generation_prompt=True and a fully-rendered "
            "assistant turn hitting different template branches (e.g. a "
            "thinking-mode scaffold). Check enable_thinking is passed "
            "identically to both renders."
        )

    return full_ids, prefix_ids

def _tokenize_text(
    tokenizer,
    text: str,
) -> torch.Tensor:
    """
    Tokenize text without truncation.
    """
    encoded = tokenizer(
        text,
        padding=False,
        truncation=False,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"]

    if input_ids.ndim != 2:
        raise ValueError(
            "Expected tokenizer input_ids to have shape "
            f"[batch, sequence], got {tuple(input_ids.shape)}"
        )

    return input_ids[0]

def _encode_preserving_answer(
    tokenizer,
    user_msg: str,
    assistant_msg: str,
    max_length: int,
    enable_thinking: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if max_length <= 0:
        raise ValueError(f"max_length must be > 0, got {max_length}")

    full_ids, prefix_ids = _get_full_and_prefix_ids(
        tokenizer, user_msg, assistant_msg, enable_thinking=enable_thinking,
    )

    full_len = full_ids.numel()
    prefix_len = prefix_ids.numel()

    if prefix_len >= full_len:
        raise ValueError(
            "Assistant answer could not be located in the tokenized "
            "conversation.\n"
            f"full_len={full_len}\n"
            f"prefix_len={prefix_len}\n"
            f"max_length={max_length}"
        )

    answer_ids = full_ids[prefix_len:]

    answer_len = answer_ids.numel()

    if answer_len == 0:
        raise ValueError(
            "Assistant answer contains zero tokens."
        )

    if answer_len >= max_length:
        input_ids = answer_ids[:max_length].clone()

        labels = input_ids.clone()

        attention_mask = torch.ones_like(
            input_ids
        )

        return (
            input_ids,
            attention_mask,
            labels,
        )

    prefix_budget = min(max_length - answer_len, prefix_len)
    if prefix_budget < prefix_len:
        tail = min(prefix_budget, 128)
        kept_prefix = torch.cat([prefix_ids[:prefix_budget - tail], prefix_ids[prefix_len - tail:]])
    else:
        kept_prefix = prefix_ids

    input_ids = torch.cat(
        [
            kept_prefix,
            answer_ids,
        ],
        dim=0,
    )

    attention_mask = torch.ones_like(
        input_ids
    )

    labels = torch.full_like(
        input_ids,
        fill_value=-100,
    )

    labels[kept_prefix.numel():] = answer_ids
    supervised_tokens = (
        labels != -100
    ).sum().item()

    if supervised_tokens == 0:
        raise ValueError(
            "ZERO supervised label tokens after truncation.\n"
            f"max_length={max_length}\n"
            f"full_len={full_len}\n"
            f"prefix_len={prefix_len}\n"
            f"answer_len={answer_len}"
        )

    return (
        input_ids,
        attention_mask,
        labels,
    )

def _index_jsonl_offsets(path: Path) -> list[int]:
    offsets: list[int] = []
    offset = 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                offsets.append(offset)
            offset += len(line)
    return offsets


# ── Dataset ───────────────────────────────────────────────────────────────────

class RAFTDataset(Dataset):
    """
    Unified dataset for training and evaluation.
    """
    def __init__(
        self,
        path: str | Path,
        tokenizer,
        max_length: int = 2048,
        is_eval_fmt: bool = False,
        enable_thinking: bool = False,  
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_eval_fmt = is_eval_fmt
        self.enable_thinking = enable_thinking

        if max_length <= 0:
            raise ValueError(
                f"max_length must be > 0, got {max_length}"
            )

        self.path = Path(path)

        if not self.path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {self.path}"
            )

        if self.path.stat().st_size == 0:
            raise ValueError(
                f"Dataset file is empty: {self.path}"
            )

        with open(self.path, "rb") as f:
            first_byte = b""
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                stripped = chunk.lstrip()
                if stripped:
                    first_byte = stripped[:1]
                    break

        if not first_byte:
            raise ValueError(f"Dataset file is empty: {self.path}")

        self._is_json_array = first_byte == b"["
        self._file = None          
        self._file_pid = None      
        if self._is_json_array:
            raw = self.path.read_text(encoding="utf-8")
            self.samples = json.loads(raw)
            if not isinstance(self.samples, list):
                raise ValueError(
                    f"Expected a JSON array of samples, got "
                    f"{type(self.samples).__name__}"
                )
            self._length = len(self.samples)
            del raw
            print(
                f"Loaded {self._length} samples from {self.path.name} "
                f"(JSON array; enable_thinking={enable_thinking})"
            )
        else:
            self.samples = None
            self._offsets = _index_jsonl_offsets(self.path)
            self._length = len(self._offsets)
            print(
                f"Indexed {self._length} JSONL rows from {self.path.name} "
                f"(lazy, {len(self._offsets) * 8 / 1e6:.1f} MB offset index, "
                f"no rows resident in memory; enable_thinking={enable_thinking})"
            )

    def __len__(self) -> int:
        return self._length

    def _read_row(self, idx: int) -> dict:
        if self._is_json_array:
            return self.samples[idx]

        pid = os.getpid()
        if self._file is None or self._file_pid != pid:
            self._file = open(self.path, "rb")
            self._file_pid = pid

        self._file.seek(self._offsets[idx])
        line = self._file.readline()
        return json.loads(line)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self._read_row(idx)
        user_msg, assistant_msg = (
            _build_messages_from_eval(sample) if self.is_eval_fmt
            else _build_messages_from_hf(sample)
        )
        input_ids, attention_mask, labels = _encode_preserving_answer(
            tokenizer=self.tokenizer,
            user_msg=user_msg,
            assistant_msg=assistant_msg,
            max_length=self.max_length,
            enable_thinking=self.enable_thinking,
        )
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    def validate(self, limit: int | None = 2000) -> None:
        """
        Sanity-check a sample of the dataset.
        """
        num_samples = min(len(self), limit) if limit else len(self)
        needs_truncation = 0
        invalid = []
        template_mismatches = 0
        max_full_len = 0

        for idx in range(num_samples):
            sample = self._read_row(idx)
            user_msg, assistant_msg = (
                _build_messages_from_eval(sample) if self.is_eval_fmt
                else _build_messages_from_hf(sample)
            )
            try:
                full_ids, prefix_ids = _get_full_and_prefix_ids(
                    self.tokenizer, user_msg, assistant_msg,
                    enable_thinking=self.enable_thinking,
                )
            except (ValueError, KeyError) as e:
                template_mismatches += 1
                if template_mismatches <= 3:
                    print(f"  [template mismatch] idx={idx}: {e}")
                continue

            full_len, prefix_len = full_ids.numel(), prefix_ids.numel()
            answer_len = full_len - prefix_len
            max_full_len = max(max_full_len, full_len)
            if full_len > self.max_length:
                needs_truncation += 1
            if answer_len <= 0:
                invalid.append({"index": idx, "full_tokens": full_len,
                                 "prefix_tokens": prefix_len, "answer_tokens": answer_len})

        checked_note = f"{num_samples}/{len(self)}" if limit and num_samples < len(self) else str(num_samples)
        print(f"Validation: checked {checked_note} samples")
        print(f"  Max full sequence length seen: {max_full_len} tokens "
              f"(current max_length={self.max_length})")
        print(f"  Need truncation: {needs_truncation}")
        print(f"  Template mismatches: {template_mismatches}")
        print(f"  Invalid examples: {len(invalid)}")

        if template_mismatches:
            raise ValueError(
                f"{template_mismatches}/{num_samples} examples hit a chat-template "
                "prefix/full mismatch or missing-field error — fix before training."
            )
        if invalid:
            print("\nFirst invalid examples:")
            for item in invalid[:10]:
                print(f"  {item}")
            raise ValueError(f"Found {len(invalid)} examples with zero assistant tokens.")

        if needs_truncation:
            print(
                f"\n  NOTE: {needs_truncation} sample(s) exceed max_length={self.max_length} "
                f"and will be truncated. Since memory isn't a constraint, consider raising "
                f"max_length to at least {max_full_len} to avoid truncation entirely."
            )

        print("Validation passed.")