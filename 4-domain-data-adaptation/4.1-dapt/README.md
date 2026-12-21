# DAPT: domain-adaptive pre-training for AI legal compliance (EU AI Act + GDPR)

End-to-end pipeline that downloads legal sources (EU legislation, EDPB / CNIL guidance,
French case law, ...), packs them with a general-purpose replay mix into fixed-length
token blocks, continues pre-training a base LLM (Qwen3-14B-Base) on them with
PyTorch Lightning + Hydra (FSDP / DeepSpeed / DDP), and measures domain gain and
forgetting with perplexity on held-out domain and replay sets.

```
scripts/download.py         ->  data/raw/...                       (official texts, PDFs, HF snapshots)
scripts/inspect_sources.py  ->  sanity report on every source      (what is read, how many docs/chars)
scripts/prepare.py          ->  data/processed/legal/*.npy + stats.json   (packed blocks)
scripts/evaluate.py         ->  reports/*.json                     (baseline, then post-training perplexity)
scripts/train.py            ->  outputs/<run>/checkpoints + final  (Lightning checkpoints + HF export)
scripts/export_hf.py        ->  <export_dir>                       (HF export from any Lightning checkpoint)
```

## Repository layout

```
.
├── configs/
│   ├── config.yaml                     # ALL generic defaults (model, data, train, trainer, eval, download)
│   └── experiment/legal_compliance.yaml    # everything specific to this run (sources, model path, distribution, LR/batch)
├── scripts/                            # thin Hydra entry points (one per pipeline step)
├── src/dapt/
│   ├── download.py                     # downloader: celex / url / discover / sitemap / index / hf_snapshot
│   ├── inspect_sources.py              # per-source sanity check before tokenising
│   ├── prepare.py                      # extraction, dedup, tokenisation, domain + replay mixing, packing
│   ├── data.py                         # PackedDataset (memory-mapped .npy blocks)
│   ├── lit.py                          # DaptModule, PackedDataModule, ThroughputMonitor, Trainer factory
│   ├── strategy.py                     # single / ddp / fsdp / deepspeed plans and strategies
│   ├── train.py                        # training entry (resume, final checkpoint, HF export)
│   ├── evaluate.py                     # perplexity evaluation on the val sets
│   ├── export.py                       # Lightning checkpoint -> HF checkpoint
│   └── utils.py
├── example/LegalCompliance/            # README, SOURCES.md, launch.sbatch for the legal run
└── tests/
```

## 0. Initialize the environment

```bash
uv sync                      # or: pip install -e .   (add ".[lora]" for LoRA)
```

Run every command from the `DAPT/` folder (paths are relative to it).

## How configuration works

Two files, and the command line wins over both:

- `configs/config.yaml`: every generic default, in labelled sections.
- `configs/experiment/legal_compliance.yaml`: what is specific to the run (model path, distribution,
  download list, data sources, batch / LR). Select it with `experiment=legal_compliance`.

```bash
E="experiment=legal_compliance"
python scripts/train.py $E train.max_steps=8 train.micro_batch_size=2
```

There are no `model=` / `trainer=` presets: set keys directly (e.g. `trainer.strategy=fsdp`).

## 1. Download the sources

```bash
python scripts/download.py $E        # On a login node: needs internet access
```

Each entry of `download:` has a `type`; entries with `required: false` may fail without failing the job.

| `type` | Does | Main keys |
|---|---|---|
| `celex` | Official texts through the EUR-Lex Cellar API | `celex` (list), `lang` (`eng`, `fra`), `dest_dir` |
| `url` | One file | `url`, `dest`, `kind` (`pdf`, `html`, ...) |
| `discover` | Listing pages -> detail pages -> files | `start`, `start_count`, `follow`, `exclude`, `take`, `depth`, `max_pages`, `max_files` |
| `sitemap` | Files whose URL matches a pattern in a sitemap | `sitemap`, `take`, `max_files` |
| `index` | Newest archive in a directory listing (DILA open data) | `url`, `pattern`, `pick: latest` |
| `hf_snapshot` | Pre-download a Hugging Face dataset (replay data, legal corpora) | `repo_id`, `repo_type`, `allow_patterns` |

Common keys: `name`, `dest_dir`, `license`, `required`. Global settings (`download_dir`,
`download_min_interval`, `download_retries`, `download_backoff`, `download_timeout`,
`download_user_agent`) are in `configs/config.yaml`.

- Check licences before training: the `license` field of every entry is recorded, and some sources need
  attention (CNIL web content is CC BY-ND, Pile of Law is CC BY-NC-SA, EDPB: verify). See `example/LegalCompliance/SOURCES.md`.

## 2. Inspect the sources

```bash
python scripts/inspect_sources.py $E
```

For every entry of `data.sources` it opens the files with the configured `format`, reads a few documents and
reports counts and characters kept/dropped. Run it before `prepare`: a wrong `format`, `xml_xpaths` or `hf` field
shows up here in seconds instead of after a multi-hour tokenisation.

## 3. Prepare the data

```bash
python scripts/prepare.py $E
```

Pipeline per source: read -> clean -> length filter (`min_chars`) -> exact dedup (+ optional near dedup)
-> tokenise (the **model's** tokenizer) -> cap (`max_tokens`) / upsample (`repeat`) -> mix domain and replay
-> pack into blocks of `data.seq_len` tokens -> split train / val.

Outputs in `data.output_dir`:

| file | content |
|---|---|
| `train.npy` | packed training blocks, shape `[N, seq_len]` |
| `val_domain.npy`, `val_replay.npy` | held-out blocks of each kind (forgetting monitor) |
| `stats.json` | tokens per source, dropped documents by reason, final domain / replay token counts |

**Changing `data.seq_len` requires re-running `prepare`.** The block width is baked into `train.npy`;
the number of optimizer steps is derived from it.

### `data.*` options

**Global**

| Option | Default | Description |
|---|---|---|
| `output_dir` | `data/processed` | Where the `.npy` files and `stats.json` go. |
| `seq_len` | `4096` | Tokens per packed block. Must be <= the model's context. |
| `min_chars` | `200` | Documents shorter than this are dropped (per-source override possible). |
| `exact_dedup` | `true` | Drop documents with identical normalised text. |
| `near_dedup` / `near_dedup_threshold` | `false` / `0.85` | MinHash near-duplicate removal (also settable per source). |
| `val_fraction` | `0.005` | Fraction of blocks held out for validation. |
| `val_max_blocks` | `1000` | Cap on validation blocks per set. |
| `replay_fraction` | `0.0` | Share of **replay** tokens in the final mix: `replay / (domain + replay)`. `0.20` -> 100M replay for 400M domain. |
| `add_bos` | `false` | Prepend BOS to each document. |
| `seed` | `42` | Shuffling and sampling. |

**`data.sources[*]`**

| Option | Description |
|---|---|
| `name`, `role` | Source id and `domain` or `replay`. |
| `path`, `glob`, `format` | Local files: `auto`, `txt`, `html`, `pdf`, `xml`, `tar.gz`, `jsonl`, `json`, `parquet`, `hf`. |
| `text_field`, `where` | For tabular formats: text column and `{field: value}` row filter. |
| `xml_xpaths` | For `xml` / `tar.gz` (DILA): XPaths holding the text, e.g. `[".//BLOC_TEXTUEL"]`. |
| `hf_name`, `hf_config`, `hf_split`, `hf_data_files`, `local_path` | For `format: hf` (streamed from the hub, or read from a local snapshot). |
| `max_docs`, `max_tokens` | Hard caps (domain bulk sources are tuned with `max_tokens`). |
| `repeat` | Upsampling factor for small curated domain sources (use lightly). |
| `weight` | Replay only: share of the replay budget (weights should sum to 1). |
| `include_regex`, `exclude_regex`, `min_chars`, `near_dedup`, `license` | Filters and metadata. |

Read `stats.json` after `prepare`: it contains the real token counts, which differ from the targets in the comments.

## 4. Evaluate the baseline

```bash
python scripts/evaluate.py $E eval.model_path=<base model>
```

Computes loss / perplexity of the model on `val_domain.npy` and `val_replay.npy` and writes
`<report_dir>/*.json`. Run it **before** training (baseline) and **after** (on `outputs/<run>/final`).

| Option | Default | Description |
|---|---|---|
| `eval.model_path` | `null` | HF model to evaluate (`null` -> `model.name_or_path`). |
| `eval.dtype` | `bfloat16` | Loading dtype. |
| `eval.device_map` | `null` | `auto` shards a model too large for one GPU over the visible GPUs. |
| `eval.batch_size` | `4` | Sequences per forward. |
| `eval.report_dir` | `reports` | Output folder. |

Expected outcome of a good run: domain perplexity **down**, replay perplexity **flat** (a rising replay
perplexity means forgetting: lower the LR, raise `data.replay_fraction`).

## 5. Train

```bash
sbatch example/LegalCompliance/launch_mi300a.sbatch                  # 4 nodes x 4 MI300A
```

Global batch (sequences) = `micro_batch_size x grad_accum_steps x world_size`; tokens per step = that x `data.seq_len`.
LR schedule: linear warm-up (`warmup_ratio`) then cosine to `lr x min_lr_ratio`. Steps are **optimizer** steps.

### Distribution (`trainer.*`)

| Setup | Overrides | Notes |
|---|---|---|
| dev / tiny model | (default) | 1 process |
| ddp | `trainer.strategy=ddp trainer.devices=8` | full replica per GPU: small models, LoRA |
| fsdp | `trainer.strategy=fsdp` | shards params / grads / optimizer; ~7B-70B |
| fsdp hybrid | `trainer.strategy=fsdp trainer.fsdp.sharding=hybrid` | multi-node: shard inside a node, replicate across nodes (the experiment default) |
| deepspeed ZeRO-2 / 3 | `trainer.strategy=deepspeed trainer.deepspeed.stage=2\|3` | stage 3 for the biggest models |
| + CPU offload | `trainer.deepspeed.offload_optimizer=true` | GPU memory is the limit; slower |

Set `trainer.devices` to GPUs **per node** and `trainer.num_nodes` to the number of nodes.

### Logged metrics

| metric | meaning |
|---|---|
| `train/loss`, `train/grad_norm`, `lr-AdamW/*` | training signal and schedule |
| `val/domain_loss`, `val/domain_ppl` | domain gain (every `eval_every` optimizer steps) |
| `val/replay_loss`, `val/replay_ppl` | forgetting monitor: must **not** rise |
| `perf/step_time_s` | wall time of one optimizer step |
| `perf/tokens_per_s`, `perf/tokens_per_s_per_gpu` | throughput |
| `perf/tflops_per_gpu`, `perf/mfu` | model FLOPs (6N + attention) and share of peak (`peak_tflops=980` for MI300A bf16, check your hardware) |
| `perf/max_mem_gib` | peak allocated GPU memory |
