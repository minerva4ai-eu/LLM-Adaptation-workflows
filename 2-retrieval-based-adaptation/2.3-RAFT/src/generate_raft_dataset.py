import json
import logging
import os
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
from omegaconf import DictConfig
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("raft_generate")

DOC_WRAPPER_TOKENS = 12
QUESTION_TOKEN_ALLOWANCE = 64

_PDF_URL_RE = re.compile(r"\.pdf(?:$|[?#&/])", re.I)


class TokenCounter:
    def __init__(self, spec: str):
        self.spec = spec
        self._tok = None
        self._lock = threading.Lock()
        if spec.startswith("hf:"):
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(spec[3:])
            self._tok.model_max_length = int(1e9)
        elif spec == "approx":
            log.warning(
                "raft.tokenizer=approx: using a conservative chars/3 estimate. Use "
                "raft.tokenizer=hf:<path-to-your-model> so lengths match what the trainer sees."
            )
        else:
            raise ValueError(f"Unknown tokenizer {spec!r}; use 'approx' or 'hf:<model_name_or_path>'.")

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tok is None:
            return int(len(text) / 3.0) + 1
        with self._lock:
            return len(self._tok.encode(text, add_special_tokens=False))


@dataclass(frozen=True)
class LengthPolicy:
    max_sample_tokens: int
    answer_reserve_tokens: int
    template_overhead_tokens: int
    min_distractors: int

    @property
    def context_budget(self) -> int:
        return self.max_sample_tokens - self.answer_reserve_tokens - self.template_overhead_tokens


class Stats:
    def __init__(self):
        self._lock = threading.Lock()
        self.counts: Counter = Counter()
        self.prompt_tokens: List[int] = []
        self.answer_tokens: List[int] = []
        self.total_tokens: List[int] = []

    def add(self, key: str, n: int = 1):
        with self._lock:
            self.counts[key] += n

    def record_kept(self, prompt: int, answer: int, total: int):
        with self._lock:
            self.counts["kept"] += 1
            self.prompt_tokens.append(prompt)
            self.answer_tokens.append(answer)
            self.total_tokens.append(total)


def _pct(values: List[int], p: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    return s[min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))]


def print_summary(stats: Stats, policy: LengthPolicy, tokenizer_spec: str):
    line = "=" * 64
    c = stats.counts
    print("\n" + line)
    print(" RAFT GENERATION SUMMARY")
    print(line)
    print(f"Length budget:  max_sample_tokens={policy.max_sample_tokens}  "
          f"(context budget {policy.context_budget}, answer reserve {policy.answer_reserve_tokens}, "
          f"template overhead {policy.template_overhead_tokens})")
    print(f"Tokenizer:      {tokenizer_spec}")
    print("-" * 64)
    print(f"Samples kept:   {c['kept']}")
    dropped = {k: v for k, v in c.items() if k.startswith(("dropped_", "chunks_skipped_"))}
    for k, v in sorted(dropped.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<36} {v}")
    print("-" * 64)
    if stats.total_tokens:
        for name, vals in (("prompt", stats.prompt_tokens), ("answer", stats.answer_tokens),
                           ("total ", stats.total_tokens)):
            print(f"{name} tokens  p50={_pct(vals, 50):>5}  p90={_pct(vals, 90):>5}  "
                  f"p99={_pct(vals, 99):>5}  max={max(vals):>5}")
    else:
        print("No samples kept.")
    print(line + "\n")


def load_chunks(path: Path, skip_degenerate: bool = True) -> List[Dict[str, Any]]:
    chunks = []
    n_pdf = 0
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                log.warning("Skipping malformed JSON on line %d: %s", line_num, e)
                continue
            if not obj.get("text"):
                continue
            if skip_degenerate and obj.get("is_degenerate"):
                continue
            if _PDF_URL_RE.search(obj.get("url") or ""):
                n_pdf += 1
                continue
            chunks.append(obj)
    if n_pdf:
        log.info("Ignored %d chunk(s) whose source URL is a PDF.", n_pdf)
    if not chunks:
        raise ValueError(f"No usable chunks found in {path}")
    return chunks


def _render_chunk_content(chunk: Dict[str, Any]) -> str:
    parts = []
    title = chunk.get("title") or chunk.get("document_title")
    breadcrumbs = chunk.get("breadcrumbs") or []
    if breadcrumbs:
        parts.append(" > ".join(breadcrumbs))
    elif title:
        parts.append(title)

    text = chunk.get("text", "").strip()
    parts.append(text)

    for code_block in chunk.get("code") or []:
        lang = code_block.get("language", "")
        code_text = code_block.get("text", "")
        if not code_text:
            continue
        fenced = f"```{lang}\n{code_text}\n```"
        if fenced in text:
            continue
        parts.append(fenced)

    return "\n\n".join(p for p in parts if p)


def chunk_display_content(chunk: Dict[str, Any]) -> str:
    cached = chunk.get("_content")
    return cached if cached is not None else _render_chunk_content(chunk)


def build_document_block(docs: List[str]) -> str:
    return "\n\n".join(f"<DOCUMENT>{doc}</DOCUMENT>" for doc in docs)


def build_instruction(docs: List[str], question: str) -> str:
    return build_document_block(docs) + "\n" + question


def chunk_title(chunk: Dict[str, Any]) -> str:
    breadcrumbs = chunk.get("breadcrumbs")
    if breadcrumbs:
        return " > ".join(breadcrumbs)
    return chunk.get("document_title") or chunk.get("title") or chunk.get("id") or "Untitled"


def chunk_category(chunk: Dict[str, Any]) -> str:
    breadcrumbs = chunk.get("breadcrumbs") or []
    if breadcrumbs:
        return breadcrumbs[0]
    return chunk.get("document_title") or chunk.get("title") or "general"


def extract_final_answer(cot_answer: str) -> Optional[str]:
    m = re.search(r"<ANSWER>:\s*(.*)", cot_answer, re.S)
    return m.group(1).strip() if m else None


def split_train_eval(
    chunks: List[Dict[str, Any]], eval_fraction: float, seed: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if eval_fraction <= 0:
        return chunks, []
    if eval_fraction >= 1:
        return [], chunks

    rng = random.Random(seed)
    ids = [c.get("id") for c in chunks]
    rng.shuffle(ids)
    n_eval = max(1, round(len(ids) * eval_fraction))
    eval_ids = set(ids[:n_eval])

    train_chunks = [c for c in chunks if c.get("id") not in eval_ids]
    eval_chunks = [c for c in chunks if c.get("id") in eval_ids]
    return train_chunks, eval_chunks


def build_context(
    oracle_chunk: Dict[str, Any],
    distractor_chunks: List[Dict[str, Any]],
    include_oracle: bool,
    rng: random.Random,
) -> List[Tuple[str, str]]:
    pairs = [(chunk_title(c), chunk_display_content(c)) for c in distractor_chunks]
    if include_oracle:
        pairs.append((chunk_title(oracle_chunk), chunk_display_content(oracle_chunk)))
    rng.shuffle(pairs)
    return pairs


def pick_distractors(
    oracle: Dict[str, Any],
    pool: List[Dict[str, Any]],
    n: int,
    budget_tokens: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    if n <= 0 or budget_tokens <= 0 or not pool:
        return []
    k = min(len(pool), n * 6 + 1)
    picked: List[Dict[str, Any]] = []
    used = 0
    for cand in rng.sample(pool, k):
        if cand.get("id") == oracle.get("id"):
            continue
        cost = cand["_ntok"] + DOC_WRAPPER_TOKENS
        if used + cost > budget_tokens:
            continue
        picked.append(cand)
        used += cost
        if len(picked) == n:
            break
    return picked


class RaftGenerator:
    def __init__(
        self,
        endpoint_url: str,
        api_key: str,
        model: str,
        question_system_prompt: str,
        question_user_prompt: str,
        cot_system_prompt: str,
        cot_user_prompt: str,
        question_reasoning_effort: Optional[str],
        answer_reasoning_effort: Optional[str],
        temperature: float,
        max_tokens: int,
    ):
        self.client = OpenAI(base_url=endpoint_url, api_key=api_key)
        self.model = model
        self.q_system = question_system_prompt.strip()
        self.q_user_tpl = question_user_prompt.strip()
        self.cot_system = cot_system_prompt.strip()
        self.cot_user_tpl = cot_user_prompt.strip()
        self.question_reasoning_effort = question_reasoning_effort
        self.answer_reasoning_effort = answer_reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens

    def check_connection(self):
        try:
            self.client.models.list()
        except Exception as e:
            raise RuntimeError(
                f"Could not reach the endpoint at {self.client.base_url}. "
                f"Is your vLLM server running? Original error: {e}"
            )

    @retry(wait=wait_random_exponential(min=2, max=60), stop=stop_after_attempt(6))
    def _chat(self, system: str, user: str, reasoning_effort: Optional[str]) -> Tuple[str, str]:
        extra_body = {}
        if reasoning_effort:
            extra_body["reasoning_effort"] = reasoning_effort

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            extra_body=extra_body or None,
        )
        choice = response.choices[0]
        finish = choice.finish_reason or ""
        content = (choice.message.content or "").strip()
        if not content and finish != "length":
            raise ValueError("Empty completion from model")
        return content, finish

    def generate_questions(self, chunk: Dict[str, Any], num_questions: int) -> List[str]:
        content = chunk_display_content(chunk)
        system = self.q_system.format(num_questions=num_questions) if "{num_questions}" in self.q_system else self.q_system
        user = self.q_user_tpl.format(context=content, num_questions=num_questions)
        raw, _ = self._chat(system, user, self.question_reasoning_effort)

        questions = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            line = re.sub(r"^\s*(\d+[\.\)]|[-*•])\s*", "", line).strip()
            if line:
                questions.append(line)
        return questions[:num_questions] if questions else questions

    def generate_cot_answer(self, question: str, context_block: str) -> Tuple[str, str]:
        user = self.cot_user_tpl.format(question=question, context=context_block)
        return self._chat(self.cot_system, user, self.answer_reasoning_effort)


def build_datapoint(
    datapoint_id: str,
    question: str,
    oracle_chunk: Dict[str, Any],
    context_pairs: List[Tuple[str, str]],
    include_oracle: bool,
    cot_answer: str,
    instruction: str,
    n_prompt: int,
    n_answer: int,
    n_total: int,
    doctype: str = "text",
) -> Dict[str, Any]:
    titles = [[title] for title, _ in context_pairs]
    docs = [text for _, text in context_pairs]

    return {
        "id": datapoint_id,
        "type": doctype,
        "question": question,
        "context": {"title": titles, "sentences": [[d] for d in docs]},
        "oracle_context": chunk_display_content(oracle_chunk) if include_oracle else None,
        "cot_answer": cot_answer,
        "answer": extract_final_answer(cot_answer),
        "instruction": instruction,
        "source_chunk_id": oracle_chunk.get("id"),
        "source_url": oracle_chunk.get("url"),
        "num_tokens_prompt": n_prompt,
        "num_tokens_answer": n_answer,
        "num_tokens_total": n_total,
    }


def build_eval_sample(
    eval_id: str,
    question: str,
    chunk: Dict[str, Any],
    cot_answer: str,
) -> Optional[Dict[str, Any]]:
    final_answer = extract_final_answer(cot_answer)
    if not final_answer:
        return None

    return {
        "id": eval_id,
        "question": question,
        "expected_answer": final_answer,
        "relevant_sections": [chunk.get("id")],
        "category": chunk_category(chunk),
        "oracle_context": chunk_display_content(chunk),
        "cot_answer": cot_answer,
        "source_chunk_id": chunk.get("id"),
        "source_url": chunk.get("url"),
    }


def process_chunk_for_eval(
    chunk: Dict[str, Any],
    generator: RaftGenerator,
    num_questions: int,
) -> List[Dict[str, Any]]:
    eval_samples: List[Dict[str, Any]] = []
    try:
        questions = generator.generate_questions(chunk, num_questions)
    except Exception as e:
        log.error("Eval question generation failed for chunk %s: %s", chunk.get("id"), e)
        return eval_samples

    context_block = build_document_block([chunk_display_content(chunk)])

    for q_idx, question in enumerate(questions):
        try:
            cot_answer, finish_reason = generator.generate_cot_answer(question, context_block)
        except Exception as e:
            log.error("Eval answer generation failed for chunk %s question %d: %s",
                      chunk.get("id"), q_idx, e)
            continue

        if finish_reason == "length":
            log.warning("Truncated eval completion for chunk %s question %d; skipping",
                        chunk.get("id"), q_idx)
            continue

        sample = build_eval_sample(
            eval_id=f"eval_{chunk.get('id')}_{q_idx}",
            question=question,
            chunk=chunk,
            cot_answer=cot_answer,
        )
        if sample is None:
            log.warning("No <ANSWER>: tag in eval completion for chunk %s question %d; skipping",
                        chunk.get("id"), q_idx)
            continue
        eval_samples.append(sample)

    return eval_samples


def process_chunk(
    chunk: Dict[str, Any],
    pool: List[Dict[str, Any]],
    generator: RaftGenerator,
    cfg: DictConfig,
    policy: LengthPolicy,
    counter: TokenCounter,
    stats: Stats,
) -> List[Dict[str, Any]]:
    datapoints: List[Dict[str, Any]] = []

    oracle_cost = chunk["_ntok"] + DOC_WRAPPER_TOKENS
    if oracle_cost + QUESTION_TOKEN_ALLOWANCE > policy.context_budget:
        stats.add("chunks_skipped_oracle_too_big")
        return datapoints

    try:
        questions = generator.generate_questions(chunk, cfg.questions_per_chunk)
    except Exception as e:
        log.error("Question generation failed for chunk %s: %s", chunk.get("id"), e)
        return datapoints

    rng = random.Random(f"{cfg.seed}|{chunk.get('id')}")
    num_distract_docs = cfg.num_distract_docs
    refusal_probability = cfg.refusal_probability
    min_distractors = min(policy.min_distractors, num_distract_docs)

    for q_idx, question in enumerate(questions):
        include_oracle = rng.random() >= refusal_probability

        budget = policy.context_budget - counter.count(question)
        if include_oracle:
            budget -= oracle_cost
        distractors = pick_distractors(chunk, pool, num_distract_docs, budget, rng)
        if len(distractors) < min_distractors:
            stats.add("dropped_too_few_distractors_fit")
            continue

        context_pairs = build_context(chunk, distractors, include_oracle, rng)
        docs = [text for _, text in context_pairs]
        instruction = build_instruction(docs, question)

        prompt_tokens = counter.count(instruction)
        if prompt_tokens + policy.answer_reserve_tokens + policy.template_overhead_tokens > policy.max_sample_tokens:
            stats.add("dropped_prompt_too_long")
            continue

        try:
            cot_answer, finish_reason = generator.generate_cot_answer(question, build_document_block(docs))
        except Exception as e:
            log.error("Answer generation failed for chunk %s question %d: %s", chunk.get("id"), q_idx, e)
            stats.add("dropped_generation_error")
            continue

        if finish_reason == "length":
            stats.add("dropped_truncated_completion")
            continue
        if extract_final_answer(cot_answer) is None:
            stats.add("dropped_no_answer_tag")
            continue

        answer_tokens = counter.count(cot_answer)
        total_tokens = prompt_tokens + answer_tokens + policy.template_overhead_tokens
        if total_tokens > policy.max_sample_tokens:
            stats.add("dropped_sample_too_long")
            continue

        datapoints.append(
            build_datapoint(
                datapoint_id=f"{chunk.get('id')}_{q_idx}",
                question=question,
                oracle_chunk=chunk,
                context_pairs=context_pairs,
                include_oracle=include_oracle,
                cot_answer=cot_answer,
                instruction=instruction,
                n_prompt=prompt_tokens,
                n_answer=answer_tokens,
                n_total=total_tokens,
            )
        )
        stats.record_kept(prompt_tokens, answer_tokens, total_tokens)

    return datapoints


def load_processed_ids(output_path: Path) -> set:
    processed = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if obj.get("source_chunk_id"):
                        processed.add(obj["source_chunk_id"])
                except json.JSONDecodeError:
                    continue
    return processed


def norm_effort(value: str) -> Optional[str]:
    return None if value == "none" else value


def run(cfg: DictConfig):
    random.seed(cfg.seed)

    if os.environ.get("API_KEY") is not None:
        cfg.api_key = os.environ["API_KEY"]

    logging.info(f"Configuration loaded. Generating {cfg.questions_per_chunk} question(s) per chunk using model '{cfg.model}'.")
    logging.info(f"num_distract_docs: {cfg.num_distract_docs}, refusal_probability: {cfg.refusal_probability}")
    if cfg.eval_fraction > 0:
        logging.info(
            f"eval_fraction: {cfg.eval_fraction}, eval_questions_per_chunk: {cfg.eval_questions_per_chunk}, "
            f"eval_seed: {cfg.eval_seed}"
        )
    logging.info(f"Will use endpoint_url: {cfg.endpoint_url}.")
    logging.info(f"Output will be written to {cfg.output}.")

    counter = TokenCounter(cfg.tokenizer)
    policy = LengthPolicy(
        max_sample_tokens=cfg.max_sample_tokens,
        answer_reserve_tokens=cfg.answer_reserve_tokens,
        template_overhead_tokens=cfg.template_overhead_tokens,
        min_distractors=cfg.min_distractors,
    )
    if policy.context_budget < 1000:
        raise ValueError(
            f"Context budget is only {policy.context_budget} tokens "
            f"(max_sample_tokens {policy.max_sample_tokens} - answer_reserve {policy.answer_reserve_tokens} "
            f"- template_overhead {policy.template_overhead_tokens}). Raise raft.max_sample_tokens "
            "or lower raft.answer_reserve_tokens."
        )
    log.info("Length policy: max_sample_tokens=%d -> context budget %d tokens "
             "(answer reserve %d, template overhead %d).",
             policy.max_sample_tokens, policy.context_budget,
             policy.answer_reserve_tokens, policy.template_overhead_tokens)

    all_chunks = load_chunks(Path(cfg.input), skip_degenerate=False)
    log.info("Loaded %d chunks from %s", len(all_chunks), cfg.input)
    for c in all_chunks:
        c["_content"] = _render_chunk_content(c)
        c["_ntok"] = counter.count(c["_content"])

    chunks = all_chunks if cfg.keep_degenerate else [c for c in all_chunks if not c.get("is_degenerate")]
    pool = all_chunks if cfg.distractors_include_degenerate else [c for c in all_chunks if not c.get("is_degenerate")]
    if not chunks or not pool:
        raise ValueError("No usable chunks after filtering degenerate ones.")

    ntoks = sorted(c["_ntok"] for c in chunks)
    log.info("Chunk size (tokens): median=%d  p90=%d  max=%d  | distractor pool: %d chunks",
             ntoks[len(ntoks) // 2], ntoks[int(len(ntoks) * 0.9)], ntoks[-1], len(pool))

    if cfg.max_chunks:
        chunks = chunks[: cfg.max_chunks]
        log.info("Limiting to first %d chunks (raft.max_chunks)", len(chunks))

    train_chunks, held_out_chunks = split_train_eval(chunks, cfg.eval_fraction, cfg.eval_seed)
    if cfg.eval_fraction > 0:
        log.info(
            "Split %d chunks -> %d for training / %d held out for eval "
            "(eval_fraction=%.3f, eval_seed=%d)",
            len(chunks), len(train_chunks), len(held_out_chunks),
            cfg.eval_fraction, cfg.eval_seed,
        )
    chunks = train_chunks

    output_path = Path(cfg.output)

    if cfg.resume:
        processed_ids = load_processed_ids(output_path)
        before = len(chunks)
        chunks = [c for c in chunks if c.get("id") not in processed_ids]
        log.info("Resuming: skipping %d already-processed chunks", before - len(chunks))

    generator = RaftGenerator(
        endpoint_url=cfg.endpoint_url,
        api_key=cfg.api_key,
        model=cfg.model,
        question_system_prompt=cfg.question_system_prompt,
        question_user_prompt=cfg.question_user_prompt,
        cot_system_prompt=cfg.cot_system_prompt,
        cot_user_prompt=cfg.cot_user_prompt,
        question_reasoning_effort=norm_effort(cfg.question_reasoning_effort),
        answer_reasoning_effort=norm_effort(cfg.answer_reasoning_effort),
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )
    generator.check_connection()
    log.info("Connected to endpoint %s, using model %s", cfg.endpoint_url, cfg.model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    out_mode = "a" if cfg.resume else "w"
    total_datapoints = 0
    stats = Stats()

    try:
        with open(output_path, out_mode, encoding="utf-8") as out_f, \
             ThreadPoolExecutor(max_workers=cfg.workers) as pool_exec:

            futures = {
                pool_exec.submit(process_chunk, chunk, pool, generator, cfg, policy, counter, stats): chunk
                for chunk in chunks
            }

            for future in tqdm(as_completed(futures), total=len(futures), desc="Chunks"):
                chunk = futures[future]
                try:
                    datapoints = future.result()
                except Exception as e:
                    log.error("Unhandled error on chunk %s: %s", chunk.get("id"), e)
                    continue

                if not datapoints:
                    continue

                with write_lock:
                    for dp in datapoints:
                        out_f.write(json.dumps(dp, ensure_ascii=False) + "\n")
                    out_f.flush()
                    total_datapoints += len(datapoints)
    except Exception as e:
        logging.error(f"An unexpected error occurred during the process: {e}", exc_info=True)
        return

    log.info(f"Data successfully written to {output_path}. Process completed.")
    log.info("Wrote %d RAFT datapoints total.", total_datapoints)
    print_summary(stats, policy, cfg.tokenizer)

    if held_out_chunks:
        eval_output_path = (
            Path(cfg.eval_output) if cfg.eval_output
            else output_path.with_name(output_path.stem + "_eval.jsonl")
        )
        eval_output_path.parent.mkdir(parents=True, exist_ok=True)

        log.info(
            "Generating eval set from %d held-out chunks -> %s (%d question(s)/chunk)",
            len(held_out_chunks), eval_output_path, cfg.eval_questions_per_chunk,
        )

        total_eval_samples = 0
        try:
            with open(eval_output_path, "w", encoding="utf-8") as eval_f, \
                 ThreadPoolExecutor(max_workers=cfg.workers) as pool_exec:

                futures = {
                    pool_exec.submit(
                        process_chunk_for_eval, chunk, generator, cfg.eval_questions_per_chunk
                    ): chunk
                    for chunk in held_out_chunks
                }

                for future in tqdm(as_completed(futures), total=len(futures), desc="Eval chunks"):
                    chunk = futures[future]
                    try:
                        eval_samples = future.result()
                    except Exception as e:
                        log.error("Unhandled error on eval chunk %s: %s", chunk.get("id"), e)
                        continue

                    if not eval_samples:
                        continue

                    with write_lock:
                        for sample in eval_samples:
                            eval_f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        eval_f.flush()
                        total_eval_samples += len(eval_samples)
        except Exception as e:
            logging.error(f"An unexpected error occurred during eval-set generation: {e}", exc_info=True)
            return

        log.info(f"Eval set written to {eval_output_path}.")
        log.info("Wrote %d eval datapoints total.", total_eval_samples)
        log.info(
            "Run evaluate.py with --eval_path %s --docs_path %s "
            "(the ORIGINAL, unsplit input -- retrieval must see the full corpus).",
            eval_output_path, cfg.input,
        )


@hydra.main(config_path="../configs/dataset_gen/", config_name="template", version_base=None)
def main(cfg: DictConfig):
    run(cfg.raft)


if __name__ == "__main__":
    main()