"""Corpus pipeline: stream -> filter -> clean -> dedup -> tokenize -> fixed-length blocks.

Every step is domain-agnostic; domain knowledge lives only in the YAML `data.sources`.
A source may be `role: domain` (the corpus you want to learn) or `role: replay` (general text mixed in
to limit catastrophic forgetting).
"""
import gzip
import hashlib
import json
import logging
import lzma
import random
import re
import tarfile
import unicodedata
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np

logging.getLogger("pypdf").setLevel(logging.CRITICAL)
logging.getLogger("pypdf._cmap").setLevel(logging.CRITICAL)

# ------------------------------------------------------------------ readers


def _read_html(raw: str) -> str:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(raw, "html.parser")
        for t in soup(["script", "style", "nav", "footer", "header"]):
            t.decompose()
        return soup.get_text("\n")
    except ImportError:
        raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
        return re.sub(r"(?s)<[^>]+>", "\n", raw)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader  # pip install dapt[pdf]

    try:
        reader = PdfReader(str(path))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception:  # noqa: BLE001
        return ""


def _xml_text(raw: bytes, xpaths) -> str:
    """Text of the given sub-trees (e.g. './/BLOC_TEXTUEL' for DILA files); whole document if none match."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return ""
    nodes = [n for xp in xpaths for n in root.findall(xp)] or [root]
    return "\n".join("".join(n.itertext()) for n in nodes)


def _open_text(path: Path):
    n = path.name.lower()
    if n.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    if n.endswith(".xz"):
        return lzma.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, encoding="utf-8", errors="ignore")


def _iter_json_records(obj, field: str) -> Iterator[dict]:
    for it in (obj if isinstance(obj, list) else [obj]):
        if isinstance(it, dict) and isinstance(it.get(field), str):
            yield it
        elif isinstance(it, str):
            yield {field: it}


def _match_where(rec: dict, where) -> bool:
    if not isinstance(rec, dict):
        return False
    return all(str(rec.get(k)) == str(v) for k, v in (where or {}).items())


def _collect_data_files(path_str: str, patterns: list[str] | None = None) -> list[str]:
    p = Path(path_str)
    if not p.exists():
        return []
    if p.is_file():
        return [str(p)]
    exts = ("*.parquet", "*.jsonl", "*.jsonl.xz", "*.jsonl.zst", "*.jsonl.gz", "*.json", "*.json.gz", "*.xz")
    files: list[str] = []
    if patterns:
        for pat in patterns:
            files.extend(str(f) for f in p.rglob(pat) if f.is_file() and not f.name.startswith("."))
    else:
        for ext in exts:
            files.extend(str(f) for f in p.rglob(ext) if f.is_file() and not f.name.startswith("."))
    return sorted(set(files))


def _builder_for_files(files: list[str]) -> str:
    first = files[0].lower()
    if first.endswith(".parquet"):
        return "parquet"
    return "json"


def load_hf(src):
    from datasets import load_dataset  # pip install dapt[hf]

    local_files = []
    if src.get("local_path"):
        local_files = _collect_data_files(src["local_path"], src.get("data_patterns") or src.get("allow_patterns"))

    data_files = src.get("hf_data_files") or (local_files if local_files else None)
    split = src.get("hf_split", "train")

    if data_files:
        file_list = [data_files] if isinstance(data_files, str) else list(data_files)
        builder = _builder_for_files(file_list)
        return load_dataset(
            builder,
            data_files=file_list,
            split=split,
            streaming=True,
        )

    repo_id = src.get("hf_name")
    if repo_id in {"pile-of-law/pile-of-law", "joelniklaus/Multi_Legal_Pile"}:
        raise RuntimeError(
            f"'{repo_id}' (config={src.get('hf_config')}) relies on a legacy HF dataset script "
            "that is no longer supported by `datasets`. Provide local Parquet/JSONL files via "
            "`local_path` / `hf_data_files` or use a script-free dataset/subset."
        )

    kw = {"trust_remote_code": True} if src.get("hf_trust_remote_code", False) else {}
    return load_dataset(
        repo_id,
        src.get("hf_config", None),
        split=split,
        streaming=True,
        **kw,
    )


def _fmt_of(f: Path, forced: str) -> str:
    if forced != "auto":
        return forced
    n = f.name.lower()
    for suffix, fmt in (
        (".tar.gz", "tar.gz"),
        (".tgz", "tar.gz"),
        (".jsonl.gz", "jsonl"),
        (".jsonl.xz", "jsonl"),
        (".jsonl", "jsonl"),
        (".json", "json"),
        (".parquet", "parquet"),
        (".html", "html"),
        (".htm", "html"),
        (".xhtml", "html"),
        (".pdf", "pdf"),
        (".xml", "xml"),
        (".txt", "txt"),
        (".md", "txt"),
    ):
        if n.endswith(suffix):
            return fmt
    return ""


def iter_source(src) -> Iterator[dict]:
    """Yield {'text','source','path'}. `src` is one entry of data.sources; optional keys have defaults:
    name, path, format(auto|txt|md|html|pdf|xml|tar.gz|jsonl|json|parquet|hf), glob, text_field, where{field: value},
    xml_xpaths[], max_docs, hf_name/hf_config/hf_split/hf_data_files/hf_trust_remote_code/local_path."""
    name, path = src.get("name", ""), src.get("path", "")
    sfmt, tfield, where = src.get("format", "auto"), src.get("text_field", "text"), src.get("where")
    xp, max_docs, n = list(src.get("xml_xpaths") or []), src.get("max_docs", None), 0
    label = name or path

    def emit(text, where_):
        nonlocal n
        if max_docs is not None and n >= max_docs:
            return None
        n += 1
        return {"text": text, "source": label, "path": where_}

    def from_records(records, where_):
        for rec in records:
            if isinstance(rec.get(tfield), str) and _match_where(rec, where):
                e = emit(rec[tfield], where_)
                if e is None:
                    return
                yield e

    if sfmt == "hf":
        origin = src.get("local_path") or src.get("hf_name") or "hf"
        for i, rec in enumerate(load_hf(src)):
            if not (isinstance(rec.get(tfield), str) and _match_where(rec, where)):
                continue
            e = emit(rec[tfield], f"{origin}[{i}]")
            if e is None:
                return
            yield e
        return

    root = Path(path)
    if not root.exists():
        return
    files = (
        [root]
        if root.is_file()
        else sorted(
            p
            for p in root.glob(src.get("glob", "**/*"))
            if p.is_file()
            and not p.name.endswith(".part")
            and not any(part.startswith((".", "_")) for part in p.relative_to(root).parts)
        )
    )
    for f in files:
        fmt = _fmt_of(f, sfmt)
        if fmt == "txt":
            gen = iter([{"text": f.read_text(encoding="utf-8", errors="ignore")}])
            tf = "text"
        elif fmt == "html":
            gen = iter([{"text": _read_html(f.read_text(encoding="utf-8", errors="ignore"))}])
            tf = "text"
        elif fmt == "pdf":
            gen = iter([{"text": _read_pdf(f)}])
            tf = "text"
        elif fmt == "xml":
            gen = iter([{"text": _xml_text(f.read_bytes(), xp)}])
            tf = "text"
        elif fmt == "tar.gz":
            def members(f=f):
                with tarfile.open(f, "r|gz") as t:
                    for m in t:
                        if m.isfile() and m.name.lower().endswith(".xml"):
                            extracted = t.extractfile(m)
                            if extracted is not None:
                                yield {"text": _xml_text(extracted.read(), xp)}

            gen = members()
            tf = "text"
        elif fmt == "jsonl":
            def lines(f=f):
                with _open_text(f) as fh:
                    for line in fh:
                        if line.strip():
                            yield from _iter_json_records(json.loads(line), tfield)

            gen = lines()
            tf = tfield
        elif fmt == "json":
            gen = _iter_json_records(json.loads(f.read_text(encoding="utf-8", errors="ignore")), tfield)
            tf = tfield
        elif fmt == "parquet":
            import pyarrow.parquet as pq

            def rows(f=f):
                for batch in pq.ParquetFile(f).iter_batches():
                    yield from batch.to_pylist()

            gen = rows()
            tf = tfield
        else:
            continue

        for rec in from_records(gen, str(f)):
            yield rec

# ----------------------------------------------------------------- cleaning

_CTRL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _CTRL.sub("", text).replace("\u00ad", "")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

# -------------------------------------------------------------------- dedup


def exact_key(text: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", " ", text.lower()).strip().encode()).hexdigest()


def hash_unit(key: str) -> float:
    return int(key[:8], 16) / 16**8  # stable value in [0,1): used for the train/val split


class NearDedup:
    """MinHash + LSH, pure python. Fine for small sources (<1e5 docs). For the big ones use an external
    tool (datasketch / text-dedup) and keep `near_dedup: false`."""

    P = (1 << 61) - 1

    def __init__(self, threshold=0.85, num_perm=64, bands=16, k=5, seed=0):
        rng = random.Random(seed)
        self.a = [rng.randrange(1, self.P) for _ in range(num_perm)]
        self.b = [rng.randrange(0, self.P) for _ in range(num_perm)]
        self.threshold, self.bands, self.k = threshold, bands, k
        self.rows = num_perm // bands
        self.buckets = {}

    def _sig(self, text):
        w = text.lower().split()
        sh = {zlib.crc32(" ".join(w[i : i + self.k]).encode()) for i in range(max(1, len(w) - self.k + 1))}
        return [min((a * x + b) % self.P for x in sh) for a, b in zip(self.a, self.b)]

    def is_duplicate(self, text) -> bool:
        sig = self._sig(text)
        keys = [(i, tuple(sig[i * self.rows : (i + 1) * self.rows])) for i in range(self.bands)]
        for key in keys:
            for other in self.buckets.get(key, []):
                if sum(x == y for x, y in zip(sig, other)) / len(sig) >= self.threshold:
                    return True
        for key in keys:
            self.buckets.setdefault(key, []).append(sig)
        return False

# ------------------------------------------------------------------- blocks


def to_blocks(arrays: list, seq_len: int) -> np.ndarray:
    if not arrays:
        return np.zeros((0, seq_len), dtype=np.int32)
    cat = np.concatenate(arrays)
    n = len(cat) // seq_len
    return cat[: n * seq_len].reshape(n, seq_len)


class PackedDataset:
    """Memory-mapped (N, seq_len) int32 blocks written by `prepare`."""

    def __init__(self, path):
        self.blocks = np.load(path, mmap_mode="r")

    def __len__(self):
        return self.blocks.shape[0]

    def __getitem__(self, i):
        import torch

        ids = torch.from_numpy(np.array(self.blocks[i], dtype=np.int64))
        return {"input_ids": ids, "labels": ids.clone()}