"""
Adastra QA / RAFT evaluation — multi-node / multi-GPU distributed version.

Evaluation conditions
---------------------

baseline_2b / baseline_9b / baseline_27b
    Base Qwen model without documentation.

rag_2b / rag_9b / rag_27b
    Base Qwen model + BM25 top-k documentation.

rag_oracle_2b / rag_oracle_9b
    Base Qwen model + gold relevant documentation.
    This isolates MODEL performance from RETRIEVAL performance.

ft_2b / ft_9b
    RAFT fine-tuned model + BM25 top-k documentation.

ft_oracle_2b / ft_oracle_9b
    RAFT fine-tuned model + gold relevant documentation (+ BM25 distractors).
    This isolates RAFT/model performance from retrieval.

FT prompt format (must match training)
--------------------------------------

The ft_* conditions build their prompt EXACTLY like raft_generate.py builds the
training `instruction`:

    <DOCUMENT>{chunk_display_content}</DOCUMENT>\\n\\n<DOCUMENT>...</DOCUMENT>\\n{question}

with no [ORACLE]/[DISTRACTOR] labels and no section ids (labels would tell the
model where the answer is, and the model never saw them in training). In
ft_bm25 the documents are in BM25 order; in ft_oracle the oracle and the
distractors are shuffled with a fixed per-question seed.

The chat template's SYSTEM PROMPT for ft_* defaults to the one used in training
(`SYSTEM_PROMPT` in src/dataset.py: imported from there when this file sits next
to train.py, otherwise a verbatim copy below). Note it is NOT the same text as the
base-model SYSTEM_PROMPT further down. The user turn is stripped, as in
dataset.py, and --ft_enable_thinking must match data.enable_thinking at training
time. Use --dump_prompts to write the first prompts of each condition to disk.

Length handling
---------------

Prompts are fitted to --max_input_tokens by dropping the lowest-ranked
(non-oracle) documents, never by cutting the question off. Chunks are not
truncated unless --max_doc_tokens > 0. FT conditions get a larger generation
budget (--ft_max_new_tokens) because the model writes a chain of thought
before its <ANSWER>: line; the share of outputs that contain the tag is
reported as `answer_tag_rate`.

Distribution strategy
----------------------

1. DATA-PARALLEL (default): each process loads its own full copy of the
   model onto its own single GPU. The eval set is sharded across ALL
   processes, each process generates on its shard, and results are gathered
   back to rank 0.

2. MODEL-PARALLEL ("large" conditions, e.g. 27B): only the LOCAL LEADER on
   each node loads a model sharded across the node's GPUs via
   device_map="auto". The eval set is sharded across NODES (leaders only).

Which conditions use strategy 2 is controlled by --large_model_conditions.

Launch
------

Recommended: torchrun, e.g. inside your sbatch script:

    srun --ntasks-per-node=1 \\
        -- torchrun \\
            --nnodes=$SLURM_NNODES \\
            --nproc_per_node=8 \\
            --rdzv_backend=c10d \\
            --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \\
            evaluate.py --eval_path ... --docs_path ... ...

Plain `srun --ntasks-per-node=8 ...` also works through the SLURM fallback in
DistContext._resolve_env().

Metrics
-------

Retrieval: Recall@1 / @4 / @8.
Lexical:   ROUGE-L, BLEU-4, reference_containment, exact_match.
Semantic:  optional LLM judge (OpenAI-compatible API, rank 0 only).

Data schemas
------------

--eval_path (the *_eval.jsonl written by raft_generate.py), one record per question:
    question, expected_answer, relevant_sections (list of chunk ids), category

--docs_path: the SAME chunks.jsonl passed to raft_generate.py as --input.
Chunks flagged is_degenerate, chunks without text and chunks whose url is a PDF
are removed from the retrieval corpus (use --keep_degenerate_docs to keep the
degenerate ones), matching the distractor pool used at generation time.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Optional

import requests
import torch
import torch.distributed as dist
from tqdm import tqdm

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from nltk.translate.bleu_score import (
    SmoothingFunction,
    sentence_bleu,
)

from rouge_score import rouge_scorer


# =============================================================================
# Offline HF configuration
# =============================================================================

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# =============================================================================
# Optional BM25
# =============================================================================

try:
    from rank_bm25 import BM25Okapi

    HAS_BM25 = True
except ImportError:
    BM25Okapi = None
    HAS_BM25 = False


SMOOTHING = SmoothingFunction().method1

_PDF_URL_RE = re.compile(r"\.pdf(?:$|[?#&/])", re.I)
_ID_RE = re.compile(r"^[0-9a-f]{16}$")           # chunk ids written by docs_to_jsonl.py
_ANSWER_TAG_RE = re.compile(r"<ANSWER>\s*:\s*(.*)", re.I | re.S)


# =============================================================================
# System prompts
# =============================================================================

# Used by the BASE-model conditions (baseline / rag / rag_oracle).
SYSTEM_PROMPT = (
    "You are a helpful assistant for the Adastra HPC system at CINES. "
    "When documentation excerpts are provided, base your answer strictly "
    "on them. If the context does not contain enough information, say so "
    "explicitly. Do not invent commands, values, configuration settings, "
    "or hardware behavior. Be precise and concise."
)
# Verbatim copy of SYSTEM_PROMPT in src/dataset.py -- the system message every
# training sample was rendered with. Only used if src/dataset.py can't be imported.
_TRAIN_SYSTEM_PROMPT_FALLBACK = (
    "You are a helpful assistant for the Adastra HPC system at CINES. "
    "When documentation excerpts are provided, base your answer strictly on them. "
    "If the context does not contain enough information, say so explicitly. "
    "Be precise and concise."
)


def load_train_system_prompt() -> str:
    """The training system prompt: imported from src/dataset.py when this file sits
    next to train.py (so it can never drift), else the verbatim copy above."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from src.dataset import SYSTEM_PROMPT as train_prompt
        return train_prompt
    except Exception as exc:
        print(f"[ft prompt] could not import src.dataset ({type(exc).__name__}); "
              f"using the built-in copy of the training system prompt.")
        return _TRAIN_SYSTEM_PROMPT_FALLBACK


def resolve_ft_system_prompt(args) -> Optional[str]:
    """--ft_system_prompt:
         'train' (default) -> the system prompt used in training (see above)
         'none'            -> no system message
         'default'         -> the base-model SYSTEM_PROMPT above
         anything else     -> that literal string
       --ft_system_prompt_file overrides all of these."""
    if args.ft_system_prompt_file:
        return Path(args.ft_system_prompt_file).read_text(encoding="utf-8").strip() or None
    value = (args.ft_system_prompt or "train").strip()
    if value.lower() == "train":
        return load_train_system_prompt()
    if value.lower() == "none" or not value:
        return None
    if value.lower() == "default":
        return SYSTEM_PROMPT
    return args.ft_system_prompt


# =============================================================================
# Distributed setup
# =============================================================================

class DistContext:
    """
    Holds this process's identity in the distributed job, plus a process group
    of node leaders used by the model-parallel ("large model") conditions.
    """

    def __init__(self, timeout_minutes: int = 120):
        (
            self.rank,
            self.world_size,
            self.local_rank,
            self.local_world_size,
            self.master_addr,
            self.master_port,
        ) = self._resolve_env()

        self.num_nodes = max(1, self.world_size // max(1, self.local_world_size))
        self.node_rank = self.rank // max(1, self.local_world_size)
        self.is_node_leader = self.local_rank == 0
        self.is_global_leader = self.rank == 0

        self.device = torch.device(
            f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu"
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(self.device)

        self._initialized = False
        if self.world_size > 1:
            os.environ.setdefault("MASTER_ADDR", self.master_addr)
            os.environ.setdefault("MASTER_PORT", str(self.master_port))
            os.environ.setdefault("RANK", str(self.rank))
            os.environ.setdefault("WORLD_SIZE", str(self.world_size))
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            print(
                f"[dist] rank={self.rank}/{self.world_size} "
                f"local_rank={self.local_rank}/{self.local_world_size} "
                f"node_rank={self.node_rank}/{self.num_nodes} "
                f"master={os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']} "
                f"backend={backend}"
            )
            # Generous timeout: ranks that finish their shard early (or sit out a
            # model-parallel condition) wait in a collective for the slowest rank,
            # and the 10-minute default would kill the job mid-generation.
            dist.init_process_group(backend=backend, timeout=timedelta(minutes=timeout_minutes))
            self._initialized = True

            leader_ranks = list(range(0, self.world_size, self.local_world_size))
            self.leader_group = dist.new_group(ranks=leader_ranks)
            self.leader_ranks = leader_ranks
        else:
            self.leader_group = None
            self.leader_ranks = [0]

        print(f"[dist] Using device: {self.device}")

    @staticmethod
    def _resolve_env():
        # ── Preferred: torchrun-style env vars ──────────────────────────
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
            master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
            master_port = int(os.environ.get("MASTER_PORT", 29500))
            return rank, world_size, local_rank, local_world_size, master_addr, master_port

        # ── Fallback: derive from SLURM env vars ────────────────────────
        if "SLURM_PROCID" in os.environ:
            rank = int(os.environ["SLURM_PROCID"])
            world_size = int(os.environ["SLURM_NTASKS"])
            local_rank = int(os.environ.get("SLURM_LOCALID", 0))
            local_world_size = int(
                os.environ.get("SLURM_NTASKS_PER_NODE", os.environ.get("SLURM_TASKS_PER_NODE", 1))
            )
            master_addr = _slurm_master_addr()
            master_port = int(os.environ.get("MASTER_PORT", 29500))
            return rank, world_size, local_rank, local_world_size, master_addr, master_port

        # ── Single-process fallback ──────────────────────────────────────
        return 0, 1, 0, 1, "127.0.0.1", 29500

    def barrier(self):
        if self._initialized:
            dist.barrier()

    def destroy(self):
        if self._initialized:
            dist.destroy_process_group()


def _slurm_master_addr() -> str:
    """Resolve the first node in SLURM_NODELIST as the rendezvous address."""
    nodelist = os.environ.get("SLURM_NODELIST") or os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        return socket.gethostname()
    try:
        out = subprocess.check_output(
            ["scontrol", "show", "hostnames", nodelist], text=True
        )
        return out.splitlines()[0].strip()
    except Exception as e:
        print(f"[dist] WARNING: could not resolve SLURM_NODELIST via scontrol ({e}); "
              f"falling back to local hostname. Set MASTER_ADDR explicitly if this is wrong.")
        return socket.gethostname()


def _gather_object_list(obj, group=None, group_ranks: Optional[list[int]] = None) -> list:
    """
    all_gather_object across `group` (None = the default group, i.e. every rank).
    group_ranks is the list of global ranks in `group`, used only to size the
    output list.
    """
    world = len(group_ranks) if group_ranks is not None else dist.get_world_size()
    gathered = [None] * world
    dist.all_gather_object(gathered, obj, group=group)
    return gathered


# =============================================================================
# Loading
# =============================================================================

def load_json_or_jsonl(
    path: str | Path,
    *,
    skip_broken: bool = True,
) -> list[dict]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    text = path.read_text(encoding="utf-8").strip()

    if not text:
        raise ValueError(f"Empty file: {path}")

    # Regular JSON array
    if text.startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON in {path}: "
                f"line {e.lineno}, column {e.colno}: {e.msg}"
            ) from e

    # JSONL
    else:
        data = []
        broken = []

        for line_number, line in enumerate(text.splitlines(), 1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected JSON object, got {type(record).__name__}"
                    )

                data.append(record)

            except (json.JSONDecodeError, ValueError) as e:
                broken.append((line_number, line, e))

                if not skip_broken:
                    raise ValueError(
                        f"Invalid JSON on line {line_number} of {path}: {e}"
                    ) from e

        if broken:
            print(
                f"WARNING: skipped {len(broken)} broken line(s) "
                f"from {path}"
            )

            for line_number, line, error in broken:
                print(f"  Line {line_number}: {error}")
                print(f"    {line[:200]}")

    if not isinstance(data, list):
        raise ValueError(f"Expected list in {path}")

    return data


def filter_corpus(docs: list[dict], keep_degenerate: bool) -> tuple[list[dict], dict]:
    """Same exclusions raft_generate.py applies to its chunk/distractor pool:
    empty text, PDF-sourced chunks, and (unless asked otherwise) degenerate chunks."""
    kept, dropped = [], {"empty": 0, "pdf": 0, "degenerate": 0}
    for d in docs:
        if not d.get("text"):
            dropped["empty"] += 1
        elif _PDF_URL_RE.search(d.get("url") or ""):
            dropped["pdf"] += 1
        elif d.get("is_degenerate") and not keep_degenerate:
            dropped["degenerate"] += 1
        else:
            kept.append(d)
    return kept, dropped


# =============================================================================
# Text normalization
# =============================================================================

def normalize(text: str) -> str:
    text = str(text).lower()
    text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalized_words(text: str) -> list[str]:
    return normalize(text).split()


# =============================================================================
# Extract final answer from generation
# =============================================================================

def has_answer_tag(text: str) -> bool:
    return bool(_ANSWER_TAG_RE.search(str(text)))


def extract_answer(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", text, flags=re.IGNORECASE).strip()

    # Fine-tuned checkpoints emit the "<ANSWER>:" tag (anywhere in the text,
    # often mid-line after the chain of thought). Same pattern as
    # raft_generate.py's extract_final_answer, so predictions and
    # expected_answer are parsed identically.
    match = _ANSWER_TAG_RE.search(text)
    if match:
        return match.group(1).strip()

    # Untuned baseline/RAG conditions are just asked for a direct "Answer:".
    match = re.search(r"(?:^|\n)\s*Answer\s*:\s*(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()

    return text


# =============================================================================
# Chunk schema helpers
# =============================================================================

def chunk_header(doc: dict) -> str:
    """Traceable title for a chunk: the breadcrumb path if present, else
    whatever title-like field is available."""
    breadcrumbs = doc.get("breadcrumbs") or []
    if breadcrumbs:
        return " > ".join(breadcrumbs)
    return doc.get("title") or doc.get("document_title") or doc.get("id") or "Untitled"


def chunk_id(doc: dict) -> str:
    return str(doc.get("id") or "")


def chunk_display_content(doc: dict) -> str:
    """Mirror of raft_generate.py's chunk_display_content(): breadcrumb/title
    line, the body text, and any code block not already fenced inside the text
    (docs_to_jsonl.py inlines code as ``` fences, so it is normally not repeated)."""
    parts = []
    breadcrumbs = doc.get("breadcrumbs") or []
    title = doc.get("title") or doc.get("document_title")
    if breadcrumbs:
        parts.append(" > ".join(breadcrumbs))
    elif title:
        parts.append(title)

    text = str(doc.get("text", "")).strip()
    parts.append(text)

    for code_block in doc.get("code") or []:
        lang = code_block.get("language", "")
        code_text = code_block.get("text", "")
        if not code_text:
            continue
        fenced = f"```{lang}\n{code_text}\n```"
        if fenced in text:
            continue
        parts.append(fenced)

    return "\n\n".join(p for p in parts if p)


# =============================================================================
# Chat templates
# =============================================================================

def _chat(tokenizer, user_msg: str, system_prompt: Optional[str] = SYSTEM_PROMPT,
          enable_thinking: bool = False) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_msg})
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )


def prompt_no_context(tokenizer, question: str) -> str:
    return _chat(tokenizer, f"### Question:\n{question}", SYSTEM_PROMPT)


# =============================================================================
# Token-aware helpers
# =============================================================================

def truncate_text_tokens(tokenizer, text: str, max_tokens: int) -> str:
    """Keep the head (2/3) and tail (1/3) of an over-long text."""
    if max_tokens <= 0:
        return ""

    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text

    head = max_tokens * 2 // 3
    tail = max_tokens - head
    new_ids = ids[:head] + ids[-tail:]

    return tokenizer.decode(new_ids, skip_special_tokens=True)


def _maybe_truncate(tokenizer, text: str, max_tokens: int) -> str:
    """max_tokens <= 0 means 'do not truncate'."""
    return text if max_tokens <= 0 else truncate_text_tokens(tokenizer, text, max_tokens)


def n_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def fit_prompt(tokenizer, build_fn, docs: list[dict], max_tokens: int,
               protected_ids: frozenset | set = frozenset()):
    """Build a prompt from `docs`; while it exceeds `max_tokens`, drop the LAST
    document that is not protected (lowest BM25 rank / a distractor), so the
    question and the generation header are never cut off. Returns
    (prompt, kept_docs, prompt_tokens)."""
    docs = list(docs)
    prompt = build_fn(docs)
    count = n_tokens(tokenizer, prompt)
    while count > max_tokens and len(docs) > 1:
        drop = next(
            (i for i in range(len(docs) - 1, -1, -1) if chunk_id(docs[i]) not in protected_ids),
            None,
        )
        if drop is None:
            break
        docs.pop(drop)
        prompt = build_fn(docs)
        count = n_tokens(tokenizer, prompt)
    return prompt, docs, count


# =============================================================================
# Prompts
# =============================================================================

def prompt_rag_plain(tokenizer, question: str, docs: list[dict], max_content_tokens: int = 0) -> str:
    """Base-model RAG prompt (unchanged format)."""
    snippets = []
    for doc in docs:
        content = _maybe_truncate(tokenizer, str(doc.get("text", "")), max_content_tokens)
        snippets.append(f"[{chunk_header(doc)}]\n{content}")

    context = "\n\n---\n\n".join(snippets)
    user_msg = (
        "Use the following documentation excerpts to answer the question. "
        "Only use information supported by the excerpts.\n\n"
        f"### Context:\n{context}\n\n### Question:\n{question}"
    )
    return _chat(tokenizer, user_msg, SYSTEM_PROMPT)


def prompt_raft(tokenizer, question: str, ordered_docs: list[dict],
                max_content_tokens: int = 0, system_prompt: Optional[str] = None,
                enable_thinking: bool = False) -> str:
    """Fine-tuned-model prompt, identical in structure to raft_generate.py's
    training `instruction`: <DOCUMENT>..</DOCUMENT> blocks joined by blank lines,
    then a newline and the question. No labels, no ids."""
    blocks = [
        "<DOCUMENT>"
        + _maybe_truncate(tokenizer, chunk_display_content(doc), max_content_tokens)
        + "</DOCUMENT>"
        for doc in ordered_docs
    ]
    # .strip() mirrors dataset.py (`sample["instruction"].strip()`).
    instruction = ("\n\n".join(blocks) + "\n" + question).strip()
    return _chat(tokenizer, instruction, system_prompt, enable_thinking)


# =============================================================================
# BM25
# =============================================================================

class BM25Retriever:
    def __init__(self, docs: list[dict]):
        if not HAS_BM25:
            raise RuntimeError("rank_bm25 is not installed.")

        self.docs = docs
        tokenized = [
            " ".join([chunk_header(doc), str(doc.get("text", ""))]).lower().split()
            for doc in self.docs
        ]
        self.bm25 = BM25Okapi(tokenized)
        print(f"BM25 index: {len(self.docs)} documents")

    def retrieve(self, query: str, top_k: int = 8) -> list[dict]:
        scores = self.bm25.get_scores(query.lower().split())
        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for rank, idx in enumerate(indices):
            doc = dict(self.docs[idx])
            doc["_bm25_rank"] = rank + 1
            doc["_bm25_score"] = float(scores[idx])
            results.append(doc)
        return results


# =============================================================================
# Section matching
# =============================================================================

def document_matches_section(doc: dict, relevant_sections: list[str]) -> bool:
    """`relevant_sections` entries are chunk ids (see raft_generate.py's
    build_eval_sample): id-shaped entries are matched by exact equality ONLY.
    The breadcrumb/title substring fallback is kept for hand-authored eval sets
    that reference a section by name, and is never applied to id-shaped entries
    (a 1-letter title like "a" is a substring of nearly every hex id)."""
    gold = [str(x) for x in relevant_sections if x]

    doc_identifier = chunk_id(doc)
    if doc_identifier and doc_identifier in gold:
        return True

    gold_names = [normalize(g) for g in gold if not _ID_RE.match(g)]
    if not gold_names:
        return False

    candidates = {normalize(chunk_header(doc)), normalize(doc.get("title", ""))}
    candidates = {x for x in candidates if x}
    for candidate in candidates:
        for target in gold_names:
            if candidate == target or candidate in target or target in candidate:
                return True
    return False


def get_oracle_docs(docs: list[dict], relevant_sections: list[str]) -> list[dict]:
    gold = {str(x) for x in relevant_sections if x}
    id_gold = {g for g in gold if _ID_RE.match(g)}
    if gold and len(id_gold) == len(gold):          # fast path: all gold entries are ids
        return [doc for doc in docs if chunk_id(doc) in id_gold]
    return [doc for doc in docs if document_matches_section(doc, relevant_sections)]


# =============================================================================
# Retrieval evaluation
# =============================================================================

def retrieval_hit(retrieved: list[dict], relevant_sections: list[str], k: int) -> bool:
    return any(document_matches_section(doc, relevant_sections) for doc in retrieved[:k])


def compute_retrieval_metrics(samples: list[dict], retriever: BM25Retriever) -> dict:
    hits = {1: 0, 4: 0, 8: 0}

    for sample in samples:
        retrieved = retriever.retrieve(sample["question"], top_k=8)
        relevant = sample.get("relevant_sections", [])
        for k in hits:
            hits[k] += int(retrieval_hit(retrieved, relevant, k))

    n = len(samples)
    return {f"recall_at_{k}": round(hits[k] / n, 4) for k in hits}


# =============================================================================
# Model
# =============================================================================

class GenerationModel:
    """
    model_path: path to load.
    device_or_auto: a torch.device (data-parallel: this process's own GPU) or
        the string "auto" (model-parallel: shard across every GPU visible to
        this process via device_map="auto").
    """

    def __init__(self, model_path: str, device_or_auto, dtype=torch.bfloat16):
        print(f"\nLoading model: {model_path}  (placement={device_or_auto})")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True,
        )
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is None:
                raise ValueError("Tokenizer has neither pad nor EOS token.")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        # Stop on the tokenizer's EOS and on <|im_end|> (the end-of-turn token the
        # chat template and the training labels use), whichever the config calls EOS.
        self.eos_ids = [self.tokenizer.eos_token_id]
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0 and im_end != self.tokenizer.unk_token_id \
                and im_end not in self.eos_ids:
            self.eos_ids.append(im_end)

        if device_or_auto == "auto":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=dtype, device_map="auto",
                trust_remote_code=True, local_files_only=True,
            )
            self.device = next(self.model.parameters()).device
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=dtype,
                trust_remote_code=True, local_files_only=True,
            ).to(device_or_auto)
            self.device = device_or_auto

        self.model.eval()

        # ── Identity fingerprint ─────────────────────────────────────────
        n_params = sum(p.numel() for p in self.model.parameters())
        cfg = self.model.config
        self.fingerprint = {
            "resolved_path": str(Path(model_path).resolve()),
            "num_parameters": n_params,
            "hidden_size": getattr(cfg, "hidden_size", None),
            "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        }
        print(
            f"  Resolved path: {self.fingerprint['resolved_path']}\n"
            f"  Parameters: {n_params:,}\n"
            f"  hidden_size={self.fingerprint['hidden_size']}  "
            f"num_hidden_layers={self.fingerprint['num_hidden_layers']}"
        )

        config = self.model.config
        candidates = []
        for attr in ("max_position_embeddings", "max_seq_len", "max_sequence_length"):
            value = getattr(config, attr, None)
            if isinstance(value, int):
                candidates.append(value)
        self.context_length = min(candidates) if candidates else 32768

        print(f"Device: {self.device}")
        print(f"Context length: {self.context_length}")

    @torch.inference_mode()
    def generate(self, prompts: list[str], max_new_tokens: int, max_input_tokens: int):
        """Returns (decoded_texts, truncated_flags). Prompts are already fitted to
        the budget by fit_prompt(); if one is still too long it is cut from the
        LEFT so the question and the assistant header survive (and the sample is
        flagged), never from the right."""
        if not prompts:
            return [], []

        max_allowed_input = self.context_length - max_new_tokens
        max_input_tokens = min(max_input_tokens, max_allowed_input)

        encoded, truncated = [], []
        for prompt in prompts:
            ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
            if len(ids) > max_input_tokens:
                ids = ids[-max_input_tokens:]
                truncated.append(True)
            else:
                truncated.append(False)
            encoded.append(ids)
        if any(truncated):
            print(f"[generate] WARNING: {sum(truncated)}/{len(prompts)} prompt(s) exceeded "
                  f"{max_input_tokens} tokens and were cut from the left.")

        batch = self.tokenizer.pad({"input_ids": encoded}, padding=True, return_tensors="pt")

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        prompt_len = input_ids.shape[1]

        output = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.eos_ids,
        )

        generated = output[:, prompt_len:]
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True), truncated


_seen_fingerprints: dict[str, dict] = {}  # resolved_path -> {"condition": ..., "num_parameters": ...}


def _check_fingerprint_collision(condition: str, model: GenerationModel):
    resolved = model.fingerprint["resolved_path"]
    if resolved in _seen_fingerprints:
        prior = _seen_fingerprints[resolved]
        if prior["num_parameters"] != model.fingerprint["num_parameters"]:
            raise RuntimeError(
                f"Model path collision: '{condition}' resolved to the same weights as "
                f"'{prior['condition']}' ({resolved}), but this pipeline treats them as "
                f"different model sizes. Check your --base_model_* / --ft_*_path arguments "
                f"for a copy-paste error."
            )
    else:
        _seen_fingerprints[resolved] = {
            "condition": condition,
            "num_parameters": model.fingerprint["num_parameters"],
        }


# =============================================================================
# Lexical metrics
# =============================================================================

def compute_metrics(predictions: list[str], references: list[str]) -> dict:
    if not predictions:
        return {}

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    rouge_values, bleu_values, containment_values, exact_values = [], [], [], []

    for prediction, reference in zip(predictions, references):
        pred = extract_answer(prediction)
        ref = str(reference).strip()

        pred_norm = normalize(pred)
        ref_norm = normalize(ref)

        rouge_values.append(scorer.score(ref, pred)["rougeL"].fmeasure)
        bleu_values.append(sentence_bleu([ref.split()], pred.split(), smoothing_function=SMOOTHING))
        containment_values.append(float(ref_norm in pred_norm))
        exact_values.append(float(pred_norm == ref_norm))

    n = len(predictions)
    return {
        "rouge_l": round(sum(rouge_values) / n, 4),
        "bleu_4": round(sum(bleu_values) / n, 4),
        "reference_containment": round(sum(containment_values) / n, 4),
        "exact_match": round(sum(exact_values) / n, 4),
        "n_samples": n,
    }


def compute_retrieval_conditioned_metrics(records: list[dict]) -> dict:
    output = {}
    for label, items in (
        ("retrieval_hit", [x for x in records if x.get("retrieval_hit_at_4") is True]),
        ("retrieval_miss", [x for x in records if x.get("retrieval_hit_at_4") is False]),
    ):
        if not items:
            output[label] = {"n_samples": 0}
            continue
        output[label] = compute_metrics([x["predicted"] for x in items], [x["expected"] for x in items])
    return output


def compute_category_metrics(records: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for item in records:
        category = item.get("category") or "unknown"
        groups.setdefault(category, []).append(item)

    return {
        category: compute_metrics([x["predicted"] for x in items], [x["expected"] for x in items])
        for category, items in groups.items()
    }


# =============================================================================
# LLM judge
# =============================================================================

JUDGE_SYSTEM_PROMPT = """
You are an expert evaluator of technical question-answering systems.

Evaluate the candidate answer against the reference answer.

Judge factual correctness, not wording similarity.

A candidate can receive a high score even if it is shorter than the
reference, provided that it correctly answers the question.

A candidate should receive a low score if it:
- invents facts,
- gives an incorrect command,
- contradicts the reference,
- misses a critical fact needed to answer the question,
- or claims that information is unavailable when it is actually present.

Return ONLY valid JSON:

{
  "score": 1,
  "correct": false,
  "complete": false,
  "hallucination": false,
  "reason": "short explanation"
}

Score:
1 = incorrect
2 = mostly incorrect
3 = partially correct
4 = mostly correct
5 = fully correct
""".strip()


class LLMJudge:
    def __init__(self, api_url: str, model: str, max_tokens: int = 2048,
                 reasoning_effort: Optional[str] = "low", retries: int = 3):
        self.api_url = api_url
        self.model = model
        # For reasoning models (gpt-oss) max_tokens INCLUDES reasoning tokens; a small
        # cap leaves an empty or cut-off answer. Hence the generous default.
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.retries = retries

    def _request(self, payload: dict) -> dict:
        response = requests.post(self.api_url, json=payload, timeout=180)
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        content = (choice["message"].get("content") or "").strip()
        if not content:
            raise ValueError(f"empty judge response (finish_reason={choice.get('finish_reason')})")
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise ValueError(f"no JSON object in judge response: {content[:200]!r}")
        return json.loads(match.group(0))

    def judge(self, question: str, reference: str, prediction: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"QUESTION:\n{question}\n\n"
                        f"REFERENCE ANSWER:\n{reference}\n\n"
                        f"CANDIDATE ANSWER:\n{extract_answer(prediction)}"
                    ),
                },
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        last_error: Exception = RuntimeError("judge not called")
        for _ in range(self.retries):
            try:
                return self._request(payload)
            except Exception as exc:  # network error, bad JSON, empty reply...
                last_error = exc
        raise last_error


def compute_judge_metrics(records: list[dict], judge: LLMJudge, workers: int = 8) -> dict:
    scores, correct, complete, hallucination = [], [], [], []

    def work(item):
        try:
            return item, judge.judge(
                question=item["question"], reference=item["expected"], prediction=item["predicted"],
            ), None
        except Exception as exc:
            return item, None, str(exc)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for item, result, error in tqdm(pool.map(work, records), total=len(records), desc="LLM judge"):
            if error is not None:
                item["judge_error"] = error
                continue
            try:
                scores.append(float(result["score"]))
                correct.append(float(result["correct"]))
                complete.append(float(result["complete"]))
                hallucination.append(float(result["hallucination"]))
                item["judge"] = result
            except (KeyError, TypeError, ValueError) as exc:
                item["judge_error"] = f"malformed judge JSON: {exc}"

    if not scores:
        return {"n_judged": 0, "n_errors": sum(1 for r in records if "judge_error" in r)}

    n = len(scores)
    return {
        "n_judged": n,
        "n_errors": sum(1 for r in records if "judge_error" in r),
        "mean_score": round(sum(scores) / n, 4),
        "correct_rate": round(sum(correct) / n, 4),
        "complete_rate": round(sum(complete) / n, 4),
        "hallucination_rate": round(sum(hallucination) / n, 4),
    }


# =============================================================================
# Prompt construction (shared by evaluate_condition_distributed)
# =============================================================================

def _build_prompt_and_meta(model, mode, sample, retriever, docs, args):
    tok = model.tokenizer
    question = sample["question"]
    expected = sample["expected_answer"]
    relevant_sections = sample.get("relevant_sections", [])
    budget = args.max_input_tokens

    retrieved, oracle_docs, distractors, context_docs = [], [], [], []

    if mode == "baseline":
        prompt = prompt_no_context(tok, question)
        prompt_tokens = n_tokens(tok, prompt)

    elif mode == "rag_bm25":
        if retriever is None:
            raise RuntimeError("BM25 retriever required.")
        retrieved = retriever.retrieve(question, top_k=8)
        prompt, context_docs, prompt_tokens = fit_prompt(
            tok,
            lambda ds: prompt_rag_plain(tok, question, ds, args.max_doc_tokens),
            retrieved[:args.context_docs], budget,
        )

    elif mode == "rag_oracle":
        oracle_docs = get_oracle_docs(docs, relevant_sections)
        if not oracle_docs:
            raise RuntimeError(f"No oracle docs for: {relevant_sections}")
        prompt, context_docs, prompt_tokens = fit_prompt(
            tok,
            lambda ds: prompt_rag_plain(tok, question, ds, args.max_doc_tokens),
            oracle_docs, budget, protected_ids={chunk_id(d) for d in oracle_docs},
        )

    elif mode == "ft_bm25":
        if retriever is None:
            raise RuntimeError("BM25 retriever required.")
        retrieved = retriever.retrieve(question, top_k=8)
        prompt, context_docs, prompt_tokens = fit_prompt(
            tok,
            lambda ds: prompt_raft(tok, question, ds, args.max_doc_tokens,
                                   args.ft_system_prompt_text, args.ft_enable_thinking),
            retrieved[:args.context_docs], budget,             # BM25 order, no labels
        )
        # metadata only -- the model never sees which document is the oracle
        oracle_docs = [d for d in context_docs if document_matches_section(d, relevant_sections)]
        distractors = [d for d in context_docs if not document_matches_section(d, relevant_sections)]

    elif mode == "ft_oracle":
        oracle_docs = get_oracle_docs(docs, relevant_sections)
        if not oracle_docs:
            raise RuntimeError(f"No oracle docs for: {relevant_sections}")
        if retriever is not None and args.oracle_distractors > 0:
            retrieved = retriever.retrieve(question, top_k=8)
            distractors = [
                d for d in retrieved if not document_matches_section(d, relevant_sections)
            ][:args.oracle_distractors]
        ordered = oracle_docs + distractors
        # Fixed per-question shuffle (identical on every rank / every run) so the
        # oracle is not always first, as in training.
        random.Random(f"{args.seed}|{question}").shuffle(ordered)
        prompt, context_docs, prompt_tokens = fit_prompt(
            tok,
            lambda ds: prompt_raft(tok, question, ds, args.max_doc_tokens,
                                   args.ft_system_prompt_text, args.ft_enable_thinking),
            ordered, budget, protected_ids={chunk_id(d) for d in oracle_docs},
        )
        kept = {chunk_id(d) for d in context_docs}
        distractors = [d for d in distractors if chunk_id(d) in kept]

    else:
        raise ValueError(f"Unknown mode: {mode}")

    meta = {
        "question": question,
        "expected": expected,
        "category": sample.get("category", ""),
        "relevant_sections": relevant_sections,
        "retrieval_hit_at_1": retrieval_hit(retrieved, relevant_sections, 1) if retrieved else None,
        "retrieval_hit_at_4": retrieval_hit(retrieved, relevant_sections, 4) if retrieved else None,
        "retrieval_hit_at_8": retrieval_hit(retrieved, relevant_sections, 8) if retrieved else None,
        "retrieved_sections": [
            {
                "id": chunk_id(d),
                "title": chunk_header(d),
                "rank": d.get("_bm25_rank"),
                "score": d.get("_bm25_score"),
                "is_relevant": document_matches_section(d, relevant_sections),
            }
            for d in retrieved
        ],
        "oracle_sections": [chunk_id(d) for d in oracle_docs],
        "distractor_sections": [chunk_id(d) for d in distractors],
        "n_prompt_tokens": prompt_tokens,
        "n_context_docs": len(context_docs),
    }
    return prompt, meta


# =============================================================================
# Distributed evaluation of one condition
# =============================================================================

def evaluate_condition_distributed(
    *,
    name: str,
    model: Optional[GenerationModel],  # None on processes not participating
    samples: list[dict],
    retriever: Optional[BM25Retriever],
    docs: list[dict],
    mode: str,
    args,
    ctx: DistContext,
    participant_ranks: list[int],
    gather_group,
) -> Optional[dict]:
    """
    Runs generation on this process's shard (if it participates), gathers every
    participant's records, and returns {"metrics", "predictions"} on global rank 0
    (None elsewhere).

    gather_group=None means the default group (every rank participates, the
    data-parallel case). The gather MUST still happen in that case: each rank
    only holds its own shard, so rank 0 would otherwise report metrics for
    1/world_size of the eval set.
    """
    am_participant = model is not None
    max_new_tokens = args.ft_max_new_tokens if mode.startswith("ft_") else args.max_new_tokens

    local_records: list[dict] = []
    if am_participant:
        my_position = participant_ranks.index(ctx.rank)
        n_participants = len(participant_ranks)
        local_shard = list(enumerate(samples))[my_position::n_participants]

        print(
            f"\n{'=' * 80}\nEvaluating: {name}  [rank {ctx.rank}, "
            f"shard {len(local_shard)}/{len(samples)}]\nMode: {mode}\n{'=' * 80}"
        )

        dump_here = args.dump_prompts > 0 and ctx.rank == participant_ranks[0]
        dumped: list[str] = []

        for start in tqdm(
            range(0, len(local_shard), args.batch_size),
            desc=f"{name} [r{ctx.rank}]",
            disable=not (ctx.rank == participant_ranks[0]),
        ):
            batch = local_shard[start:start + args.batch_size]

            prompts, metas = [], []
            for orig_idx, sample in batch:
                prompt, meta = _build_prompt_and_meta(model, mode, sample, retriever, docs, args)
                meta["_orig_idx"] = orig_idx
                prompts.append(prompt)
                metas.append(meta)
                if dump_here and len(dumped) < args.dump_prompts:
                    dumped.append(prompt)

            preds, truncated = model.generate(
                prompts, max_new_tokens=max_new_tokens, max_input_tokens=args.max_input_tokens,
            )
            for meta, pred, was_truncated in zip(metas, preds, truncated):
                meta["predicted"] = pred
                meta["prompt_truncated"] = was_truncated
                meta["has_answer_tag"] = has_answer_tag(pred)
                local_records.append(meta)

        if dumped:
            dump_path = Path(args.output_path).parent / f"prompts_{name}.txt"
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            with dump_path.open("w", encoding="utf-8") as f:
                for i, p in enumerate(dumped):
                    f.write(f"===== {name} prompt {i} =====\n{p}\n\n")
            print(f"[{name}] wrote {len(dumped)} example prompt(s) to {dump_path}")

    # ── Gather across participants ──────────────────────────────────────
    if ctx.world_size > 1:
        gathered_chunks = (
            _gather_object_list(local_records, group=gather_group, group_ranks=participant_ranks)
            if am_participant else None
        )
    else:
        gathered_chunks = [local_records]

    if not ctx.is_global_leader:
        return None

    all_records = [r for chunk in gathered_chunks for r in chunk]
    all_records.sort(key=lambda r: r["_orig_idx"])
    for r in all_records:
        r.pop("_orig_idx", None)

    predictions = [r["predicted"] for r in all_records]
    references = [r["expected"] for r in all_records]
    n = max(1, len(all_records))

    metrics = compute_metrics(predictions, references)
    if mode in {"rag_bm25", "ft_bm25"}:
        # Recall computed from the per-sample hits already recorded (no second retrieval pass).
        metrics["retrieval"] = {
            f"recall_at_{k}": round(sum(bool(r[f"retrieval_hit_at_{k}"]) for r in all_records) / n, 4)
            for k in (1, 4, 8)
        }
        metrics["conditioned"] = compute_retrieval_conditioned_metrics(all_records)
    if mode.startswith("ft_"):
        metrics["answer_tag_rate"] = round(sum(r["has_answer_tag"] for r in all_records) / n, 4)
    metrics["mean_prompt_tokens"] = round(sum(r["n_prompt_tokens"] for r in all_records) / n, 1)
    metrics["n_prompts_truncated"] = sum(bool(r["prompt_truncated"]) for r in all_records)

    return {"metrics": metrics, "predictions": all_records}


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--eval_path", required=True)
    parser.add_argument("--docs_path", required=True)
    parser.add_argument("--base_model_2b", required=True)
    parser.add_argument("--base_model_27b", default=None)
    parser.add_argument("--ft_2b_path", default=None)
    parser.add_argument("--base_model_9b", default=None)
    parser.add_argument("--ft_9b_path", default=None)
    parser.add_argument("--output_path", default="results/eval_results.json")

    all_conditions = [
        "baseline_2b", "rag_2b", "rag_oracle_2b", "ft_2b", "ft_oracle_2b",
        "baseline_9b", "rag_9b", "rag_oracle_9b", "ft_9b", "ft_oracle_9b",
        "baseline_27b", "rag_27b",
    ]
    parser.add_argument("--conditions", nargs="+", default=all_conditions, choices=all_conditions)

    parser.add_argument(
        "--large_model_conditions",
        nargs="+",
        default=["baseline_27b", "rag_27b"],
        help=(
            "Conditions that use MODEL-PARALLEL sharding (device_map='auto' "
            "across every GPU on a node) instead of one-replica-per-GPU "
            "data-parallel. Only the local-rank-0 process on each node "
            "participates in these conditions."
        ),
    )

    # ── FT prompt / system prompt ────────────────────────────────────────
    parser.add_argument(
        "--ft_system_prompt", default="train",
        help="System message for ft_* conditions. 'train' (default) = the one used in training "
             "(src/dataset.py SYSTEM_PROMPT); 'none' = no system message; 'default' = the "
             "base-model SYSTEM_PROMPT in this file; anything else = that literal string.",
    )
    parser.add_argument("--ft_enable_thinking", action="store_true",
                        help="Pass enable_thinking=True to the chat template for ft_* prompts. "
                             "Must equal data.enable_thinking used at training (default False).")
    parser.add_argument("--ft_system_prompt_file", default=None,
                        help="Read the ft_* system message from this file (overrides --ft_system_prompt).")

    # ── Context / lengths ────────────────────────────────────────────────
    parser.add_argument("--context_docs", type=int, default=4,
                        help="How many BM25 results are put in the prompt (retrieval recall is always @1/4/8).")
    parser.add_argument("--oracle_distractors", type=int, default=3,
                        help="BM25 distractors added next to the oracle in ft_oracle.")
    parser.add_argument("--max_new_tokens", type=int, default=512,
                        help="Generation budget for baseline / rag conditions.")
    parser.add_argument("--ft_max_new_tokens", type=int, default=1536,
                        help="Generation budget for ft_* conditions (chain of thought + <ANSWER>:). "
                             "Check answer_tag_rate: below ~0.98 means this is too small.")
    parser.add_argument("--max_input_tokens", type=int, default=8192,
                        help="Prompt budget. Lowest-ranked non-oracle documents are dropped to fit.")
    parser.add_argument(
        "--max_doc_tokens", type=int, default=0,
        help="Per-document truncation. 0 (default) = never truncate a chunk, as in training.",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep_degenerate_docs", action="store_true",
                        help="Keep is_degenerate chunks in the BM25 corpus (default: drop them).")
    parser.add_argument("--dump_prompts", type=int, default=2,
                        help="Write the first N prompts of each condition to <output dir>/prompts_<condition>.txt.")
    parser.add_argument("--dist_timeout_minutes", type=int, default=120)

    # ── Judge ────────────────────────────────────────────────────────────
    parser.add_argument("--use_judge", action="store_true")
    parser.add_argument("--judge_api_url", default="http://a1000:8000/v1/chat/completions")
    parser.add_argument("--judge_model", default="openai/gpt-oss-120b")
    parser.add_argument("--judge_max_tokens", type=int, default=2048)
    parser.add_argument("--judge_reasoning_effort", default="low", choices=["low", "medium", "high", "none"])
    parser.add_argument("--judge_workers", type=int, default=8)

    return parser.parse_args()


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    ctx = DistContext(timeout_minutes=args.dist_timeout_minutes)
    args.ft_system_prompt_text = resolve_ft_system_prompt(args)

    samples = load_json_or_jsonl(args.eval_path)
    raw_docs = load_json_or_jsonl(args.docs_path)
    docs, dropped = filter_corpus(raw_docs, args.keep_degenerate_docs)

    if ctx.is_global_leader:
        print(f"Evaluation samples: {len(samples)}")
        print(f"Documentation entries: {len(raw_docs)} -> {len(docs)} in the retrieval corpus "
              f"(dropped: {dropped['degenerate']} degenerate, {dropped['pdf']} PDF, {dropped['empty']} empty)")
        print("FT system prompt: "
              + ("<none>" if args.ft_system_prompt_text is None
                 else repr(args.ft_system_prompt_text[:80] + ("..." if len(args.ft_system_prompt_text) > 80 else ""))))

    required = {"question", "expected_answer", "relevant_sections", "category"}
    for i, sample in enumerate(samples):
        missing = required - set(sample)
        if missing:
            raise ValueError(f"Sample {i} missing: {missing}")

    if not HAS_BM25:
        raise RuntimeError("Install rank-bm25.")

    # ── Fail fast on eval/corpus mismatch (instead of crashing mid-generation) ──
    # Deterministic, so every rank drops the same samples; dropping them from ALL
    # conditions keeps the conditions comparable.
    missing_oracle = [i for i, s in enumerate(samples) if not get_oracle_docs(docs, s["relevant_sections"])]
    if len(missing_oracle) == len(samples):
        raise ValueError(
            "None of the eval questions' relevant_sections match a chunk in --docs_path "
            f"({args.docs_path}). It must be the same chunks.jsonl that raft_generate.py used as --input "
            "(chunk ids are hashes of url|breadcrumbs|index, so regenerated chunks get new ids)."
        )
    if missing_oracle:
        if ctx.is_global_leader:
            ex = samples[missing_oracle[0]]["relevant_sections"]
            print(f"WARNING: dropping {len(missing_oracle)}/{len(samples)} eval samples whose oracle chunk "
                  f"is not in the retrieval corpus (e.g. {ex}). If they were degenerate chunks, "
                  f"use --keep_degenerate_docs.")
        drop = set(missing_oracle)
        samples = [s for i, s in enumerate(samples) if i not in drop]

    # BM25 index is cheap to build — every process builds its own.
    retriever = BM25Retriever(docs)

    if ctx.is_global_leader:
        retrieval_metrics = compute_retrieval_metrics(samples, retriever)
        print("\n" + "=" * 70)
        print("BM25 RETRIEVAL QUALITY")
        print("=" * 70)
        print(f"Recall@1 : {retrieval_metrics['recall_at_1']:.4f}")
        print(f"Recall@4 : {retrieval_metrics['recall_at_4']:.4f}")
        print(f"Recall@8 : {retrieval_metrics['recall_at_8']:.4f}")
        print("=" * 70)
    else:
        retrieval_metrics = None

    judge = None
    if args.use_judge and ctx.is_global_leader:
        print("\nSemantic judge:")
        print(f"  API: {args.judge_api_url}")
        print(f"  Model: {args.judge_model}")

        judge = LLMJudge(
            args.judge_api_url,
            args.judge_model,
            max_tokens=args.judge_max_tokens,
            reasoning_effort=None if args.judge_reasoning_effort == "none"
                            else args.judge_reasoning_effort,
        )

        # TEST CONNECTION
        try:
            r = requests.get(args.judge_api_url.rsplit("/v1/", 1)[0], timeout=10)
            print(f"[judge] server reachable: HTTP {r.status_code}")
        except Exception as e:
            print(f"[judge] SERVER CONNECTION FAILED: {repr(e)}")

    output_path = Path(args.output_path)
    if ctx.is_global_leader:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    all_results = {}

    def run_model(condition: str, model_path: str, mode: str):
        is_large = condition in args.large_model_conditions

        if is_large:
            participant_ranks = ctx.leader_ranks
            gather_group = ctx.leader_group
            am_participant = ctx.is_node_leader
            device_or_auto = "auto"
        else:
            participant_ranks = list(range(ctx.world_size))
            gather_group = None  # default group (every rank)
            am_participant = True
            device_or_auto = ctx.device

        model = None
        if am_participant:
            model = GenerationModel(model_path, device_or_auto)
            _check_fingerprint_collision(condition, model)

        ctx.barrier()

        result = evaluate_condition_distributed(
            name=condition,
            model=model,
            samples=samples,
            retriever=retriever,
            docs=docs,
            mode=mode,
            args=args,
            ctx=ctx,
            participant_ranks=participant_ranks,
            gather_group=gather_group,
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ctx.barrier()

        if not ctx.is_global_leader:
            return

        result["metrics"]["category"] = compute_category_metrics(result["predictions"])

        if judge is not None:
            print(f"\nRunning semantic judge for {condition}...")
            result["metrics"]["judge"] = compute_judge_metrics(
                result["predictions"], judge, workers=args.judge_workers,
            )

        all_results[condition] = result

    # ── Conditions ────────────────────────────────────────────────────
    if "baseline_2b" in args.conditions:
        run_model("baseline_2b", args.base_model_2b, "baseline")

    if "rag_2b" in args.conditions:
        run_model("rag_2b", args.base_model_2b, "rag_bm25")

    if "rag_oracle_2b" in args.conditions:
        run_model("rag_oracle_2b", args.base_model_2b, "rag_oracle")

    if "ft_2b" in args.conditions:
        if not args.ft_2b_path:
            raise ValueError("--ft_2b_path required for ft_2b")
        run_model("ft_2b", args.ft_2b_path, "ft_bm25")

    if "ft_oracle_2b" in args.conditions:
        if not args.ft_2b_path:
            raise ValueError("--ft_2b_path required for ft_oracle_2b")
        run_model("ft_oracle_2b", args.ft_2b_path, "ft_oracle")

    if "baseline_9b" in args.conditions:
        if not args.base_model_9b:
            raise ValueError("--base_model_9b required for baseline_9b")
        run_model("baseline_9b", args.base_model_9b, "baseline")

    if "rag_9b" in args.conditions:
        if not args.base_model_9b:
            raise ValueError("--base_model_9b required for rag_9b")
        run_model("rag_9b", args.base_model_9b, "rag_bm25")

    if "rag_oracle_9b" in args.conditions:
        if not args.base_model_9b:
            raise ValueError("--base_model_9b required for rag_oracle_9b")
        run_model("rag_oracle_9b", args.base_model_9b, "rag_oracle")

    if "ft_9b" in args.conditions:
        if not args.ft_9b_path:
            raise ValueError("--ft_9b_path required for ft_9b")
        run_model("ft_9b", args.ft_9b_path, "ft_bm25")

    if "ft_oracle_9b" in args.conditions:
        if not args.ft_9b_path:
            raise ValueError("--ft_9b_path required for ft_oracle_9b")
        run_model("ft_oracle_9b", args.ft_9b_path, "ft_oracle")

    if "baseline_27b" in args.conditions:
        if not args.base_model_27b:
            raise ValueError("--base_model_27b required for baseline_27b")
        run_model("baseline_27b", args.base_model_27b, "baseline")

    if "rag_27b" in args.conditions:
        if not args.base_model_27b:
            raise ValueError("--base_model_27b required for rag_27b")
        run_model("rag_27b", args.base_model_27b, "rag_bm25")

    # ── Summary + save (global leader only) ─────────────────────────────
    if ctx.is_global_leader:
        print("\n\n" + "=" * 118)
        print("FINAL RESULTS")
        print("=" * 118)
        print(
            f"{'Condition':<20}{'ROUGE-L':>12}{'BLEU-4':>12}{'Contain.':>12}"
            f"{'EM':>10}{'R@4':>10}{'Judge':>10}{'Tag':>8}"
        )
        print("-" * 118)

        for condition, result in all_results.items():
            m = result["metrics"]
            r4 = m.get("retrieval", {}).get("recall_at_4")
            judge_score = m.get("judge", {}).get("mean_score")
            tag = m.get("answer_tag_rate")

            print(
                f"{condition:<20}{m.get('rouge_l', 0):>12.4f}{m.get('bleu_4', 0):>12.4f}"
                f"{m.get('reference_containment', 0):>12.4f}{m.get('exact_match', 0):>10.4f}"
                f"{r4 if r4 is not None else '-':>10}{judge_score if judge_score is not None else '-':>10}"
                f"{tag if tag is not None else '-':>8}"
            )

        print("=" * 118)

        output = {
            "retrieval_metrics": retrieval_metrics,
            "n_eval_samples": len(samples),
            "ft_system_prompt": args.ft_system_prompt_text,
            "conditions": all_results,
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        print(f"\nFull results -> {output_path}")

    ctx.barrier()
    ctx.destroy()


if __name__ == "__main__":
    main()