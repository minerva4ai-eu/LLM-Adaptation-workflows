"""Build the training mixture.

domain sources are read first (each capped by `max_tokens`, optionally `repeat`ed for small high-value text);
then replay sources are streamed until the replay share reaches data.replay_fraction of the final mixture.
Output (data.output_dir): train.npy, val_domain.npy, val_replay.npy, stats.json, manifest.jsonl
"""
import json
import re
from pathlib import Path

import numpy as np

from .data import NearDedup, clean_text, exact_key, hash_unit, iter_source, to_blocks


def _with_local_hf(src: dict, download_dir: str = "data/raw") -> dict:
    """Attach `local_path` if a pre-downloaded HF snapshot exists under download_dir."""
    item = dict(src)
    if item.get("format") == "hf" and item.get("local_dir") and not item.get("local_path"):
        candidate = Path(download_dir) / item["local_dir"]
        if candidate.exists():
            item["local_path"] = str(candidate)
    return item


def prepare(cfg, tokenizer=None) -> dict:
    d = cfg.data
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model.name_or_path,
            trust_remote_code=cfg.model.trust_remote_code,
        )

    eos = tokenizer.eos_token_id
    bos = tokenizer.bos_token_id if getattr(d, "add_bos", False) else None
    out = Path(d.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    seen: set = set()
    near = NearDedup(d.near_dedup_threshold, seed=d.seed)
    train_parts, val = [], {"domain": [], "replay": []}
    report = []
    download_dir = cfg.get("download_dir", "data/raw") if hasattr(cfg, "get") else getattr(cfg, "download_dir", "data/raw")

    def ingest(src, budget, role):
        src = _with_local_hf(src, download_dir)
        name = src.get("name") or src.get("path")
        min_chars = src.get("min_chars", d.min_chars)
        inc = re.compile(src["include_regex"]) if src.get("include_regex") else None
        exc = re.compile(src["exclude_regex"]) if src.get("exclude_regex") else None
        use_near = src.get("near_dedup", d.near_dedup)
        st = dict(
            name=name,
            role=role,
            license=src.get("license", ""),
            loaded=0,
            short=0,
            filtered=0,
            exact_dup=0,
            near_dup=0,
            docs=0,
            val_docs=0,
            train_tokens=0,
        )
        tr, vl, texts, keys = [], [], [], []
        done = False

        def flush():
            nonlocal done
            if not texts:
                return
            encoded = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
            for ids, key in zip(encoded, keys):
                arr = np.asarray(
                    ([bos] if bos is not None else []) + ids + ([eos] if eos is not None else []),
                    dtype=np.int32,
                )
                if hash_unit(key) < d.val_fraction:
                    vl.append(arr)
                    st["val_docs"] += 1
                else:
                    if budget and st["train_tokens"] >= budget:  # exact cap: stop admitting train docs
                        done = True
                        continue
                    tr.append(arr)
                    st["train_tokens"] += len(arr)
                st["docs"] += 1
            texts.clear()
            keys.clear()

        stream = iter_source(src)
        try:
            for rec in stream:
                st["loaded"] += 1
                raw_text = rec.get("text") if isinstance(rec, dict) else None
                if not raw_text:
                    st["filtered"] += 1
                    continue
                t = clean_text(raw_text)
                if len(t) < min_chars:
                    st["short"] += 1
                    continue
                if (inc and not inc.search(t)) or (exc and exc.search(t)):
                    st["filtered"] += 1
                    continue
                k = exact_key(t)
                if d.exact_dedup and k in seen:
                    st["exact_dup"] += 1
                    continue
                seen.add(k)
                if use_near and near.is_duplicate(t):
                    st["near_dup"] += 1
                    continue
                texts.append(t)
                keys.append(k)
                if len(texts) >= 256:
                    flush()
                    if done:
                        break
            flush()
        except RuntimeError as e:
            if "Dataset scripts are no longer supported" in str(e):
                raise RuntimeError(
                    f"{e}\nSource '{name}' ({src.get('hf_name')}) uses a legacy HF dataset script. "
                    "Point it to local/downloaded data files (e.g. local_path / data_files in Parquet/JSONL) "
                    "or a script-free dataset/subset instead."
                ) from e
            raise
        finally:
            stream.close()

        blocks = to_blocks(tr, d.seq_len)
        rep = int(src.get("repeat", 1))
        if rep > 1 and len(blocks):
            blocks = np.concatenate([blocks] * rep)
        st.update(
            train_blocks=int(blocks.shape[0]),
            repeat=rep,
            train_tokens_after_repeat=int(blocks.size),
        )
        if len(blocks):
            train_parts.append(blocks)
        val_blocks = to_blocks(vl, d.seq_len)
        if len(val_blocks):
            val[role].append(val_blocks)
        report.append(st)
        print(
            f"[{role}] {name}: {st['docs']} docs, {blocks.size / 1e6:.1f}M train tokens (x{rep}), "
            f"dropped short={st['short']} filtered={st['filtered']} dup={st['exact_dup'] + st['near_dup']}"
        )
        return st

    sources = list(d.sources)
    domain = [s for s in sources if s.get("role", "domain") == "domain"]
    replay = [s for s in sources if s.get("role", "domain") == "replay"]

    for s in domain:
        ingest(s, s.get("max_tokens"), "domain")
    domain_tokens = sum(r["train_tokens_after_repeat"] for r in report if r["role"] == "domain")

    f = float(d.replay_fraction)
    if replay and f > 0:
        budget = domain_tokens * f / (1.0 - f)
        wsum = sum(float(s.get("weight", 1)) for s in replay)
        for s in replay:
            share = budget * float(s.get("weight", 1)) / wsum
            ingest(s, min(share, s["max_tokens"]) if s.get("max_tokens") else share, "replay")
    elif replay:
        print("replay sources configured but data.replay_fraction=0: skipped")

    train = np.concatenate(train_parts) if train_parts else np.zeros((0, d.seq_len), dtype=np.int32)
    rng = np.random.default_rng(d.seed)
    if len(train):
        train = train[rng.permutation(len(train))]
    np.save(out / "train.npy", train)

    val_max_blocks = getattr(d, "val_max_blocks", None)
    for role, parts in val.items():
        v = np.concatenate(parts) if parts else np.zeros((0, d.seq_len), dtype=np.int32)
        if val_max_blocks is not None:
            v = v[: int(val_max_blocks)]
        if len(v):
            np.save(out / f"val_{role}.npy", v)

    rep_tokens = sum(r["train_tokens_after_repeat"] for r in report if r["role"] == "replay")
    stats = dict(
        seq_len=d.seq_len,
        tokenizer=cfg.model.name_or_path,
        train_blocks=int(len(train)),
        train_tokens=int(train.size),
        domain_tokens=int(domain_tokens),
        replay_tokens=int(rep_tokens),
        replay_share=round(rep_tokens / max(1, train.size), 4),
        sources=report,
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    with (out / "manifest.jsonl").open("w") as fh:
        for r in report:
            fh.write(
                json.dumps({k: r[k] for k in ("name", "role", "license", "docs", "train_tokens_after_repeat")})
                + "\n"
            )

    print(
        f"TOTAL {train.size / 1e6:.1f}M tokens | domain {domain_tokens / 1e6:.1f}M | "
        f"replay {rep_tokens / 1e6:.1f}M ({stats['replay_share']:.1%})"
    )
    return stats