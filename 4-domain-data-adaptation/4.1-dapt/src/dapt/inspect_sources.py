"""Dry-run a few documents of every source BEFORE the big job: checks paths, field names, filters, licences
and gives a tokens-per-document estimate, plus projected corpus token totals from your config."""
import contextlib
import gc
from itertools import islice
from pathlib import Path

from .data import clean_text, iter_source


def _resolve_local_hf(src: dict, download_dir: str = "data/raw") -> dict:
    """If an HF snapshot was pre-downloaded under download_dir/hf/<local_dir>, attach local_path."""
    src = dict(src)
    if src.get("format") == "hf" and src.get("local_dir"):
        candidate = Path(download_dir) / src["local_dir"]
        if candidate.exists():
            src["local_path"] = str(candidate)
    return src


def inspect(cfg, n: int = 2000) -> None:
    tok = None
    total_tokens = 0
    total_docs = 0
    total_chars = 0
    projected_domain_tokens = 0
    download_dir = cfg.get("download_dir", "data/raw")

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            cfg.model.name_or_path,
            trust_remote_code=cfg.model.trust_remote_code,
        )
    except Exception as e:  # noqa: BLE001
        print(f"(tokenizer unavailable, using chars/4: {type(e).__name__})")

    for raw_src in cfg.data.sources:
        src = _resolve_local_hf(raw_src, download_dir)
        name = src.get("name") or src.get("path")
        role = src.get("role", "domain")
        print(f"\n=== {name} [{role}] license: {src.get('license', '?')}")

        try:
            with contextlib.closing(iter_source(src)) as stream:
                raw_rows = list(islice(stream, n))

            if src.get("format") == "hf" and raw_rows:
                first = raw_rows[0]
                print(
                    "  hf fields:",
                    {k: (type(v).__name__, str(v)[:40]) for k, v in first.items()},
                )

            docs = [clean_text(r["text"]) for r in raw_rows if r.get("text")]
            gc.collect()

        except Exception as e:  # noqa: BLE001
            print(f"  ERROR: {type(e).__name__}: {e}")
            continue

        if not docs:
            print("  0 documents: check path/format/where/text_field")
            continue

        chars = sum(map(len, docs))
        avg_chars = chars / len(docs)

        if tok:
            tokens = sum(
                len(x)
                for x in tok(docs, add_special_tokens=False)["input_ids"]
            )
        else:
            tokens = chars // 4

        avg_tokens = tokens / len(docs)

        total_tokens += tokens
        total_docs += len(docs)
        total_chars += chars

        if role == "domain":
            if src.get("max_tokens"):
                projected_domain_tokens += int(src["max_tokens"])
            elif len(docs) < n:
                # Exhausted entire local source within sample window
                projected_domain_tokens += tokens * int(src.get("repeat", 1))

        print(
            f"  sampled {len(docs)} docs | "
            f"avg {avg_chars:,.0f} chars ~ {avg_tokens:,.0f} tokens/doc"
        )
        print(f"  sampled total tokens: {tokens:,}")
        print("  sample:", docs[0][:160].replace("\n", " "), "...")

    replay_frac = float(cfg.data.get("replay_fraction", 0.0))
    projected_total_tokens = (
        int(projected_domain_tokens / (1.0 - replay_frac))
        if 0.0 <= replay_frac < 1.0
        else projected_domain_tokens
    )
    projected_replay_tokens = projected_total_tokens - projected_domain_tokens

    print("\n" + "=" * 50)
    print("GLOBAL SUMMARY (sampled slice)")
    print("=" * 50)
    print(f"Total sampled documents : {total_docs:,}")
    print(f"Total sampled characters: {total_chars:,}")
    print(f"Total sampled tokens    : {total_tokens:,}")
    if total_docs:
        print(f"Average tokens/document : {total_tokens / total_docs:,.0f}")

    print("\n" + "=" * 50)
    print("PROJECTED CORPUS BUDGET (from config caps & replay_fraction)")
    print("=" * 50)
    print(f"Projected domain tokens : {projected_domain_tokens:,}")
    print(f"Projected replay tokens : {projected_replay_tokens:,} (replay_fraction={replay_frac:.2f})")
    print(f"Projected total tokens  : {projected_total_tokens:,}")