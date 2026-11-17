# RAFT fine-tuning for a HPC documentation assistant

End-to-end pipeline that turns HPC documentations into a **RAFT**
(Retrieval-Augmented Fine-Tuning) dataset, fine-tunes Qwen3.5 models (2B / 9B)
on it with PyTorch Lightning + Hydra, and evaluates them against base-model and
RAG baselines on a held-out question set.

```
scrape_documentations.py  ->  chunks.jsonl
generate_raft_dataset.py  ->  raft_dataset.jsonl  (train)  +  raft_dataset_eval.jsonl  (eval)
train.py                  ->  outputs/<run_name>/best_model   (merged LoRA or full FT)
evaluate.py               ->  results/eval_results*.json
```

## Repository layout

```
.
├── train.py                    # Hydra entry point (Lightning Trainer)
├── evaluate.py                 # Distributed evaluation (all conditions, BM25, LLM judge)
├── configs/                    # Hydra configs (config.yaml + model/ training/ data/)
└── src/
    ├── generate_raft_dataset.py    # RAFT data generation via an OpenAI-compatible server (vLLM)
    ├── scrape_documentations.py    # Docs scraper + section-aware chunker
    ├── dataset.py              # RAFTDataset: chat formatting + answer-only label masking
    ├── data_module.py          # RAFTDataModule: train/val split, dynamic-padding collator
    └── model.py                # RAFTLightningModel: LoRA / full FT, loss, optimiser, export
```
## O. Initialize the uv environment 

```bash 
./install.sh rocm .venv #[rocm|cuda] [env_dir]
```

## 1. Scrape and chunk the documentation(s)
 
```bash
python src/scrape_documentations.py \
    --config-name=adastra_documentation \
    scrape.chunk_size_tokens=1000 
```
 
- Inputs: `scrape.urls_file`, `scrape.urls`, `scrape.sitemap`; optional `scrape.follow_links` crawl.
- **PDFs are never ingested**. Skipped PDFs are listed in `<output>.skipped_pdfs.txt`.
- Chunks are flagged `is_degenerate` (empty, boilerplate, duplicate, too short, low content, nav-like).
- Chunk `id` = first 16 hex chars of `sha256(url|breadcrumbs|chunk_index)`.
  **Regenerating chunks changes ids**, so always reuse the same `chunks.jsonl`
  for generation *and* evaluation.
### `scrape.*` options
 
**Sources**
 
| Option | Default | Description |
|---|---|---|
| `urls_file` | `hpc_doc_urls.txt` | Text file with one URL per line. Lines starting with `#` are ignored. Set to `null` to disable. |
| `urls` | `[]` | Extra URLs given inline as a list. |
| `sitemap` | `null` | URL of a `sitemap.xml`. Every `<loc>` is added; nested sitemap indexes are followed one level. |
 
All sources are combined and de-duplicated. PDF URLs are dropped at this stage.
 
**Crawling**
 
| Option | Default | Description |
|---|---|---|
| `follow_links` | `false` | Also crawl same-domain links found on the seed pages (breadth-first, single-threaded). |
| `max_depth` | `2` | Maximum link depth from the seed pages. Only used with `follow_links=true`. |
| `max_pages` | `200` | Cap on fetched pages. PDFs do not count. Without `follow_links`, it truncates the seed list. |
| `include_regex` | `null` | Only follow links matching this regex. Only used with `follow_links=true`. |
 
**Chunking**
 
| Option | Default | Description |
|---|---|---|
| `chunk_size_tokens` | `1000` | Maximum tokens per chunk. Sections larger than this are split on paragraph boundaries. |
| `min_chunk_tokens` | `20` | Chunks below this size with no code block are flagged `too_short`. |
| `overlap_tokens` | `0` | Tokens carried over from the end of one split chunk into the next. |
| `tokenizer` | `approx` | `approx` (no dependency, heuristic), `tiktoken` (`cl100k_base`), or `hf:<hub name or local path>`. |
 
**Networking**
 
| Option | Default | Description |
|---|---|---|
| `workers` | `6` | Concurrent fetch threads. Ignored when `follow_links=true`. |
| `delay` | `0.5` | Minimum seconds between two requests to the same host. |
| `timeout` | `20.0` | Per-request timeout in seconds. Transient errors (timeouts, 5xx, 429) are retried up to 4 times. |
| `user_agent` | `Mozilla/5.0 (compatible; raft-doc-scraper/1.0)` | `User-Agent` header sent with every request. |
 
**Output**
 
| Option | Default | Description |
|---|---|---|
| `output` | `./output/chunks.jsonl` | Destination JSONL file. Parent folders are created. |
| `questions_per_chunk` | `${raft.questions_per_chunk}` | Only used for the "estimated RAFT examples" line in the final summary. |
 
At the end the scraper prints a summary: pages fetched/failed, PDFs skipped, chunks by degenerate reason, token statistics, and the estimated number of RAFT examples.
 
### Chunk record
 
```jsonc
{
  // ── Identity ──────────────────────────────────────────────────────────
  // First 16 hex chars of sha256(url | "bc1>bc2>..." | chunk_index).
  "id": "ea62503faa119673",
 
  // ── Position in the document ──────────────────────────────────────────
  "title": "Adastra user documentation",       // heading of the section this chunk belongs to
  "section": "Adastra user documentation",
  "breadcrumbs": [                             // heading path from the page's top-level heading down to this section
    "Adastra user documentation"               //   e.g. ["Adastra’s architecture", "System overview"]
  ],                                           //   [] + title "Overview" = content before the first heading
  "document_title": "Adastra user documentation ",   // page title
 
  // ── Source ────────────────────────────────────────────────────────────
  "url": "https://dci.dci-gitlab.cines.fr/webextranet/",
 
  // ── Content ───────────────────────────────────────────────────────────
  // Body text of the chunk.
  "text": "....",
 
  // Code blocks found in the chunk
  "code": [],
 
  // ── Chunking info ─────────────────────────────────────────────────────
  "tokens": 613,        // token count of "text" (tokenizer set with scrape.tokenizer); a chunk never exceeds scrape.chunk_size_tokens (default 1000)
  "chunk_index": 0,     // 0 = first (or only) piece of the section; 1, 2, ...
 
  // ── Quality flag ──────────────────────────────────────────────────────
  // true = low-value chunk (too short with no code, navigation-like list, duplicate text).
  // Degenerate chunks are skipped as question sources and as distractors by default.
  "is_degenerate": false,
  "degenerate_reason": ""
}
```
 
---
 
## 2. Generate the RAFT dataset
 
Requires a running OpenAI-compatible server (e.g. vLLM).
 
```bash
python src/generate_raft_dataset.py \
    raft.input=data/chunks.jsonl \
    raft.output=data/raft_dataset.jsonl \
    raft.endpoint_url=http://localhost:8000/v1 \
    raft.model=openai/gpt-oss-120b \
    raft.questions_per_chunk=5 \
    raft.max_sample_tokens=4096 \
    raft.eval_fraction=0.15
```
 
Per chunk: generate questions -> sample distractor chunks under a token budget
-> (with probability `raft.refusal_probability`) drop the oracle chunk -> generate a
chain-of-thought answer ending in `<ANSWER>: ...`.
 
### `raft.*` options
 
**Data**
 
| Option | Default | Description |
|---|---|---|
| `input` | `${scrape.output}` | Chunk JSONL produced by step 1. |
| `output` | `./output/raft_dataset.jsonl` | Training dataset path. |
| `max_chunks` | `null` | Only process the first N chunks (smoke test). |
| `keep_degenerate` | `false` | Also use degenerate chunks as question sources. |
| `distractors_include_degenerate` | `false` | Also allow degenerate chunks as distractors. |
| `resume` | `false` | Append to the existing output and skip chunks whose id is already present. |
| `seed` | `42` | Seeds distractor sampling, oracle shuffling and refusal draws. Deterministic per chunk. |
 
**Model endpoint**
 
| Option | Default | Description |
|---|---|---|
| `endpoint_url` | `http://localhost:8000/v1` | OpenAI-compatible base URL. |
| `model` | `openai/gpt-oss-120b` | Model name as served by the endpoint. |
| `api_key` | `EMPTY` | API key. The `API_KEY` environment variable, if set, takes precedence. |
| `workers` | `8` | Number of chunks processed concurrently. |
| `temperature` | `0.5` | Sampling temperature for both question and answer calls. |
| `max_tokens` | `4096` | Completion cap per call. For reasoning models it includes reasoning tokens, so keep it well above `answer_reserve_tokens`. Truncated completions are dropped. |
| `question_reasoning_effort` | `low` | `low`, `medium`, `high` or `none` (parameter not sent). |
| `answer_reasoning_effort` | `medium` | Same choices, for the chain-of-thought answer call. |
 
**RAFT recipe**
 
| Option | Default | Description |
|---|---|---|
| `questions_per_chunk` | `5` | Questions generated per training chunk. |
| `num_distract_docs` | `4` | Distractor documents added to each context. |
| `refusal_probability` | `0.05` | Probability that the oracle chunk is omitted, giving a refusal-style example (`oracle_context` is `null`). |
 
**Length control**
 
| Option | Default | Description |
|---|---|---|
| `tokenizer` | `${scrape.tokenizer}` | `approx` (chars/3, conservative) or `hf:<hub name or local path>`. Use the trainer's tokenizer. `tiktoken` is not supported here. |
| `max_sample_tokens` | `4096` | Hard cap on `prompt + answer + template_overhead` for every kept sample. |
| `answer_reserve_tokens` | `1024` | Tokens reserved for the answer when budgeting the context. Check the answer percentiles in the summary and adjust. |
| `template_overhead_tokens` | `150` | Tokens the chat template and system prompt add at training time. |
| `min_distractors` | `2` | Drop a sample if fewer distractors fit the budget (capped at `num_distract_docs`). |
 
The context budget is `max_sample_tokens - answer_reserve_tokens - template_overhead_tokens` and must be at least 1000, otherwise the script stops. Chunks too large to be an oracle within the budget are skipped.
 
**Eval set**
 
| Option | Default | Description |
|---|---|---|
| `eval_fraction` | `0.0` | Fraction of chunks (by id) held out from training and used for the eval set. `0` disables eval generation. |
| `eval_output` | `null` | Eval JSONL path. Defaults to `<output stem>_eval.jsonl`. |
| `eval_questions_per_chunk` | `1` | Questions generated per held-out chunk. |
| `eval_seed` | `${raft.seed}` | Seed of the train/eval split. |
 
**Prompts**
 
| Option | Placeholders | Description |
|---|---|---|
| `question_system_prompt` | `{num_questions}` | System prompt for question generation. |
| `question_user_prompt` | `{context}`, `{num_questions}` | User prompt for question generation. |
| `cot_system_prompt` | none | System prompt for the answer. |
| `cot_user_prompt` | `{question}`, `{context}` | User prompt for the chain-of-thought answer. It must still require the final `<ANSWER>:` tag, since samples without it are dropped. |
 
At the end the generator prints a summary: samples kept, drop counts by reason (`dropped_too_few_distractors_fit`, `dropped_prompt_too_long`, `dropped_truncated_completion`, `dropped_no_answer_tag`, `dropped_sample_too_long`, `dropped_generation_error`, `chunks_skipped_oracle_too_big`) and p50/p90/p99/max token lengths.
 
### Training record
 
`raft_dataset.jsonl`. The fields actually used by training are `instruction` and `cot_answer`:
 
| field | meaning |
|---|---|
| `instruction` | `<DOCUMENT>..</DOCUMENT>` blocks (oracle + distractors, shuffled) + `\n` + question. Used verbatim as the user turn |
| `cot_answer` | reasoning + `##begin_quote##..##end_quote##` + `<ANSWER>: ...`. The supervised label |
| `question`, `answer`, `context`, `oracle_context` | provenance (`oracle_context` is `null` for refusal samples) |
| `source_chunk_id`, `source_url`, `num_tokens_*` | provenance / length accounting |
 
### Eval record
 
`raft_dataset_eval.jsonl`: `question`, `expected_answer`, `relevant_sections` (list of chunk ids), `category`, plus `oracle_context`, `cot_answer`, `source_chunk_id`, `source_url`. Held-out chunks are chosen **by chunk id** (`raft.eval_fraction`, `raft.eval_seed`), so no eval chunk is used as an oracle in training. The answer is generated over the oracle chunk alone, with no distractors and no refusal sampling. Evaluate against the **original, unsplit** `chunks.jsonl`, since retrieval must see the full corpus.
 
Length control: every kept sample satisfies
`prompt + answer + template_overhead <= raft.max_sample_tokens`. Set it **<= the
trainer's `model.max_length`**, otherwise `dataset.py` has to truncate.
 
```jsonc
{
  // ── Identity ──────────────────────────────────────────────────────────
  "id": "3a1ac8c1d3d997f1_0",          // "<source_chunk_id>_<question index>"
  "type": "text",
 
  // ── The question (bare, without any documents) ────────────────────────
  "question": "What type of supercomputer is Adastra and where is it located?",
 
  // ── The documents the model sees (kept for inspection; NOT used in training) ──
  // Parallel lists, same order as the <DOCUMENT> blocks in "instruction".
  // Order is shuffled: the oracle is NOT always first.
  "context": {
    "title": [
      ["Summit User Guide > Running Jobs > ... "],               // distractor 1
      ["Frontier User Guide > AMD GPUs > The Compute Unit"],     // distractor 2
      ["Adastra’s architecture > System overview"],              // ORACLE (gold chunk)
      ["Quantum Computing User Program (QCUP) Access > ..."],    // distractor 3
      ["Guided Tutorial: CLI > Adding a Pod to your Project"]    // distractor 4
    ],
    "sentences": [
      ["<full text of distractor 1>"],
      ["<full text of distractor 2>"],
      ["Adastra’s architecture > System overview\n\nAdastra is a French supercomputer hosted at CINES, ..."],
      ["<full text of distractor 3>"],
      ["<full text of distractor 4>"]
    ]
  },
 
  // ── Gold document ─────────────────────────────────────────────────────
  // The chunk the question was generated from.
  // null for "refusal" samples, where the oracle was deliberately left out of the context.
  "oracle_context": "Adastra’s architecture > System overview\n\nAdastra is a French supercomputer hosted at CINES, a Tier 1 computing site located in Montpellier. The Adastra supercomputer is an HPE-Cray EX system, combined with two ClusterStor E1000 storage systems. ...",
 
  // ── LABEL: what the model is trained to output (assistant turn) ───────
  // reasoning + ##begin_quote##...##end_quote## citation + final "<ANSWER>:" line
  "cot_answer": "**Step-by-step reasoning**\n\n1. Look for the document that describes “Adastra’s architecture”. ...\n   ##begin_quote## *“Adastra is a French supercomputer hosted at CINES, ...”* ##end_quote##\n...\n\n**Answer**\n\n<ANSWER>: Adastra is an HPE-Cray EX supercomputer located at the CINES Tier 1 computing centre in Montpellier, France.",
 
  // Short final answer only = the text after "<ANSWER>:". Not used for training.
  "answer": "Adastra is an HPE-Cray EX supercomputer located at the CINES Tier 1 computing centre in Montpellier, France.",
 
  // ── INPUT: full user turn, used verbatim by dataset.py ────────────────
  // "<DOCUMENT>…</DOCUMENT>" blocks (same order as context) joined by "\n\n",
  // then "\n", then the question.
  "instruction": "<DOCUMENT>Summit User Guide > ...</DOCUMENT>\n\n<DOCUMENT>Frontier User Guide > ...</DOCUMENT>\n\n<DOCUMENT>Adastra’s architecture > System overview\n\n...</DOCUMENT>\n\n<DOCUMENT>Quantum Computing User Program ...</DOCUMENT>\n\n<DOCUMENT>Guided Tutorial: CLI > ...</DOCUMENT>\nWhat type of supercomputer is Adastra and where is it located?",
 
  // ── Provenance (unused in training; used for splits and auditing) ─────
  "source_chunk_id": "3a1ac8c1d3d997f1",   // oracle chunk id; the validation split groups rows by this
  "source_url": "https://dci.dci-gitlab.cines.fr/webextranet/architecture/index.html",
 
  // ── Length accounting (tokenizer set with raft.tokenizer) ─────────────
  "num_tokens_prompt": 2242,               // instruction only
  "num_tokens_answer": 192,                // cot_answer only
  "num_tokens_total": 2584                 // prompt + answer + template overhead (default 150)
}
```

## 3. Train

Config is composed by Hydra (`configs/config.yaml`: `model`, `training`, `data`).
Run name / output dir: `outputs/${model.name}_raft_ft`.

```bash
python train.py                                   # default model config
python train.py model=qwen3_9b training.batch_size=2 training.max_epochs=5
python train.py model=qwen3_9b training.devices=8 training.accelerator=gpu
sbatch launch_train.sbatch                        # 4 nodes x 8 GCDs, MI250
```

Config keys read by the code:

| section | keys |
|---|---|
| `model` | `name`, `model_id`, `local_model_path`, `max_length`, `torch_dtype`, `load_in_4bit`, `load_in_8bit`, `lora.{enabled,r,lora_alpha,lora_dropout,target_modules}` |
| `training` | `batch_size`, `gradient_accumulation_steps`, `max_epochs`, `learning_rate`, `weight_decay`, `warmup_ratio`, `lr_scheduler`, `gradient_clip_val`, `precision`, `accelerator`, `strategy`, `devices`, `num_nodes`, `val_check_interval`, `log_every_n_steps`, `monitor`, `monitor_mode`, `save_top_k` |
| `data` | `train_path`, `eval_path`, `num_workers`, `enable_thinking` |
d

## 4. Evaluate

```bash
sbatch launch_eval.sbatch
```

Condition names are `<kind>_<size>`:

| condition | model | context in the prompt |
|---|---|---|
| `baseline_{2b,9b,27b}` | base | none |
| `rag_{2b,9b,27b}` | base | BM25 top-`--context_docs` (default 4), plain "Context / Question" prompt |
| `rag_oracle_{2b,9b}` | base | gold chunk(s) only (isolates the model from retrieval) |
| `ft_{2b,9b}` | RAFT fine-tuned | BM25 top-k, **training-format** prompt (`<DOCUMENT>` blocks, no labels) |
| `ft_oracle_{2b,9b}` | RAFT fine-tuned | gold chunk + `--oracle_distractors` BM25 distractors, shuffled with a fixed per-question seed |

Metrics: BM25 Recall@1/4/8, ROUGE-L, BLEU-4, reference containment, exact match,
`answer_tag_rate` (share of FT outputs that contain `<ANSWER>:`), optional LLM judge
(`--use_judge`, OpenAI-compatible endpoint, rank 0 only), plus breakdowns by category
and by retrieval hit/miss. Per-sample predictions are saved in the output JSON;
`--dump_prompts N` writes the first N prompts per condition next to it.

Distribution: data-parallel (one model replica per GPU, eval set sharded across all ranks)
by default; conditions listed in `--large_model_conditions` (27B) are sharded across the
GPUs of a node with `device_map="auto"` and only node leaders take part.

Things that must stay consistent between training and evaluation:

- system prompt for `ft_*` (`--ft_system_prompt train` imports `SYSTEM_PROMPT` from `src/dataset.py`);
- `--ft_enable_thinking` must equal `data.enable_thinking` used in training (default off);
- `--docs_path` must be the same `chunks.jsonl` that was used for generation.
