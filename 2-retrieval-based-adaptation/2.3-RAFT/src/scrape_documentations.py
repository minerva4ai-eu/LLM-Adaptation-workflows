import hashlib
import json
import os
import logging
import re
import statistics
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse

import hydra
import requests
from bs4 import BeautifulSoup
from omegaconf import DictConfig
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("docs_to_jsonl")


def _pick_html_parser() -> str:
    try:
        import lxml
        return "lxml"
    except ImportError:
        log.warning(
            "lxml not available (pip install lxml for faster/more lenient parsing) "
            "-- falling back to Python's built-in html.parser."
        )
        return "html.parser"


HTML_PARSER = _pick_html_parser()

_PDF_URL_RE = re.compile(r"\.pdf(?:$|[?#&/])", re.I)


def is_pdf_url(url: str) -> bool:
    return bool(_PDF_URL_RE.search(url or ""))


class FetchError(Exception):
    pass


class PermanentFetchError(Exception):
    pass


class PdfSkipped(Exception):
    pass


class DomainRateLimiter:
    def __init__(self, delay: float):
        self.delay = delay
        self.meta_lock = threading.Lock()
        self.domain_locks: Dict[str, threading.Lock] = {}
        self.last_request: Dict[str, float] = {}

    def _lock_for(self, domain: str) -> threading.Lock:
        with self.meta_lock:
            if domain not in self.domain_locks:
                self.domain_locks[domain] = threading.Lock()
            return self.domain_locks[domain]

    def wait(self, url: str):
        if self.delay <= 0:
            return
        domain = urlparse(url).netloc
        lock = self._lock_for(domain)
        with lock:
            elapsed = time.time() - self.last_request.get(domain, 0.0)
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)
            self.last_request[domain] = time.time()


@retry(
    wait=wait_random_exponential(min=1, max=15),
    stop=stop_after_attempt(4),
    retry=retry_if_exception_type(FetchError),
)
def fetch_url(
    session: requests.Session,
    url: str,
    timeout: float,
    rate_limiter: DomainRateLimiter,
    user_agent: str,
) -> str:
    if is_pdf_url(url):
        raise PdfSkipped(url)

    rate_limiter.wait(url)
    try:
        resp = session.get(url, timeout=timeout, headers={"User-Agent": user_agent}, stream=True)
    except requests.RequestException as e:
        raise FetchError(str(e))

    try:
        if resp.status_code == 429 or resp.status_code >= 500:
            raise FetchError(f"HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise PermanentFetchError(f"HTTP {resp.status_code} for {url}")

        content_type = (resp.headers.get("Content-Type") or "").lower()
        disposition = (resp.headers.get("Content-Disposition") or "").lower()
        if "application/pdf" in content_type or ".pdf" in disposition or is_pdf_url(resp.url):
            raise PdfSkipped(url)

        try:
            body = resp.content
        except requests.RequestException as e:
            raise FetchError(str(e))

        if body[:1024].lstrip().startswith(b"%PDF"):
            raise PdfSkipped(url)

        if resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = resp.apparent_encoding
        return resp.text
    finally:
        resp.close()


def fetch_sitemap_urls(sitemap_url: str, timeout: float, user_agent: str) -> List[str]:
    import xml.etree.ElementTree as ET

    resp = requests.get(sitemap_url, timeout=timeout, headers={"User-Agent": user_agent})
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = [el.text.strip() for el in root.findall(".//sm:loc", ns) if el.text]

    urls = []
    for loc in locs:
        if loc.endswith(".xml"):
            try:
                urls.extend(fetch_sitemap_urls(loc, timeout, user_agent))
            except Exception as e:
                log.warning("Could not follow nested sitemap %s: %s", loc, e)
        else:
            urls.append(loc)
    return urls


def crawl_same_domain(
    seed_urls: List[str],
    max_depth: int,
    max_pages: int,
    session: requests.Session,
    rate_limiter: DomainRateLimiter,
    timeout: float,
    user_agent: str,
    include_regex: Optional[str],
) -> Tuple[Dict[str, str], Set[str], int]:
    allowed_domains = {urlparse(u).netloc for u in seed_urls}
    include_re = re.compile(include_regex) if include_regex else None

    visited: Set[str] = set()
    queue = deque((u, 0) for u in seed_urls)
    fetched: Dict[str, str] = {}
    skipped_pdfs: Set[str] = set()
    failed = 0

    pbar = tqdm(total=max_pages, desc="Crawling")
    while queue and len(fetched) < max_pages:
        url, depth = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        try:
            html = fetch_url(session, url, timeout, rate_limiter, user_agent)
        except PdfSkipped:
            skipped_pdfs.add(url)
            continue
        except Exception as e:
            failed += 1
            log.warning("Failed to fetch %s during crawl: %s", url, e)
            continue

        fetched[url] = html
        pbar.update(1)

        if depth >= max_depth:
            continue
        soup = BeautifulSoup(html, HTML_PARSER)
        for a in soup.find_all("a", href=True):
            link = urljoin(url, a["href"]).split("#")[0]
            parsed = urlparse(link)
            if parsed.netloc not in allowed_domains or parsed.scheme not in ("http", "https"):
                continue
            if include_re and not include_re.search(link):
                continue
            if is_pdf_url(link):
                skipped_pdfs.add(link)
                continue
            if link not in visited:
                queue.append((link, depth + 1))
    pbar.close()
    return fetched, skipped_pdfs, failed


HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
CONTENT_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "table", "blockquote", "dt", "dd"]

NOISE_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "button", "svg", "iframe"}
NOISE_CLASS_RE = re.compile(
    r"(sidebar|table-of-contents|^toc$|toc-|toctree|breadcrumb|edit-page|edit-this-page|"
    r"pagination|navbar|md-header|md-footer|headerlink|sphinxsidebar|skip-link|"
    r"announcement|cookie|feedback-widget)",
    re.I,
)

MAIN_CONTAINER_SELECTORS = [
    "main", "article", '[role="main"]',
    "#content", ".content", ".md-content__inner", ".document",
    ".rst-content", ".markdown-body", ".wy-nav-content",
    ".theme-doc-markdown", ".theme-doc-markdown-container",
]

LANG_CLASS_RE = re.compile(r"(?:language|lang)-([\w+-]+)", re.I)
HIGHLIGHT_CLASS_RE = re.compile(r"highlight-([\w+-]+)", re.I)

BOILERPLATE_RE = re.compile(
    r"^(table of contents|on this page|edit this page.*|previous\s*next|"
    r"was this page helpful\??|skip to content|back to top)$",
    re.I,
)


def clean_heading_text(text: str) -> str:
    text = re.sub(r"[\u00b6#]+\s*$", "", text)
    return text.strip()


def strip_permalink_anchors(container):
    for a in container.find_all("a", class_=re.compile(r"header ?link", re.I)):
        if getattr(a, "decomposed", False) or a.attrs is None:
            continue
        a.decompose()
    for a in container.find_all("a", href=re.compile(r"^#")):
        if getattr(a, "decomposed", False) or a.attrs is None:
            continue
        if a.get_text(strip=True) in ("¶", "#", "\u00b6"):
            a.decompose()


def find_main_container(soup: BeautifulSoup):
    best, best_len = None, 0
    for sel in MAIN_CONTAINER_SELECTORS:
        try:
            matches = soup.select(sel)
        except Exception:
            continue
        for el in matches:
            try:
                text_len = len(el.get_text(strip=True))
            except Exception:
                continue
            if text_len > best_len:
                best, best_len = el, text_len
    if best is not None and best_len > 200:
        return best
    return soup.body or soup


def clean_container(container):
    for tag in container.find_all(list(NOISE_TAGS)):
        if getattr(tag, "decomposed", False) or tag.attrs is None:
            continue
        tag.decompose()
    for tag in container.find_all(True):
        if getattr(tag, "decomposed", False) or tag.attrs is None:
            continue
        classes = " ".join(tag.get("class", []) or [])
        id_ = tag.get("id", "") or ""
        if NOISE_CLASS_RE.search(classes) or NOISE_CLASS_RE.search(id_):
            tag.decompose()
    strip_permalink_anchors(container)
    return container


def detect_code_language(pre_tag) -> str:
    try:
        code_tag = pre_tag.find("code") or pre_tag
        for tag in (code_tag, pre_tag):
            for c in tag.get("class") or []:
                m = LANG_CLASS_RE.match(c)
                if m:
                    return m.group(1).lower()
            data_lang = tag.get("data-lang") or tag.get("data-language")
            if data_lang:
                return data_lang.lower()
        for ancestor in pre_tag.parents:
            if ancestor is None or not hasattr(ancestor, "get"):
                break
            for c in ancestor.get("class") or []:
                m = HIGHLIGHT_CLASS_RE.match(c)
                if m and m.group(1) not in ("default", "notranslate"):
                    return m.group(1).lower()
            if getattr(ancestor, "name", None) == "body":
                break
    except Exception as e:
        log.debug("Language detection failed for a code block, defaulting to 'text': %s", e)
    return "text"


def render_table_as_text(table_tag) -> str:
    try:
        rows = []
        for tr in table_tag.find_all("tr"):
            cells = tr.find_all(["th", "td"])
            row_text = " | ".join(c.get_text(" ", strip=True) for c in cells)
            if row_text.strip(" |"):
                rows.append(row_text)
        return "\n".join(rows)
    except Exception as e:
        log.debug("Failed to render a table, skipping it: %s", e)
        return ""


def get_document_title(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        return clean_heading_text(h1.get_text(" ", strip=True))
    if soup.title and soup.title.get_text(strip=True):
        raw = soup.title.get_text(strip=True)
        for sep in (" | ", " — ", " · ", " - "):
            if sep in raw:
                return raw.split(sep)[0].strip()
        return raw
    return "Untitled"


def extract_sections(container, base_url: str) -> List[Dict[str, Any]]:
    heading_stack: List[Tuple[int, str]] = []
    sections: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    def flush():
        nonlocal current
        if current and (current["text_parts"] or current["code"]):
            sections.append(current)
        current = None

    for tag in container.find_all(CONTENT_TAGS):
        try:
            if tag.name in ("p", "li", "blockquote", "dt", "dd") and tag.find_parent(
                ["pre", "table", "li", "p", "blockquote", "dt", "dd"]
            ):
                continue
            if tag.name == "pre" and tag.find_parent("table"):
                continue

            if tag.name in HEADING_TAGS:
                level = int(tag.name[1])
                text = clean_heading_text(tag.get_text(" ", strip=True))
                if not text:
                    continue
                flush()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
                current = {
                    "breadcrumbs": [t for _, t in heading_stack],
                    "title": text,
                    "text_parts": [],
                    "code": [],
                }
                continue

            if current is None:
                current = {"breadcrumbs": [], "title": "Overview", "text_parts": [], "code": []}

            if tag.name == "pre":
                code_text = tag.get_text().strip("\n")
                if not code_text:
                    continue
                lang = detect_code_language(tag)
                current["code"].append({"language": lang, "text": code_text})
                current["text_parts"].append(f"```{lang}\n{code_text}\n```")
            elif tag.name == "table":
                table_text = render_table_as_text(tag)
                if table_text:
                    current["text_parts"].append(table_text)
            elif tag.name == "li":
                item_text = tag.get_text(" ", strip=True)
                if item_text:
                    current["text_parts"].append(f"- {item_text}")
            else:
                block_text = tag.get_text(" ", strip=True)
                if block_text:
                    current["text_parts"].append(block_text)
        except Exception as e:
            log.debug("Skipping one malformed element on %s (%s): %s", base_url, getattr(tag, "name", "?"), e)
            continue

    flush()
    return sections


def extract_page(html: str, url: str) -> Tuple[str, List[Dict[str, Any]]]:
    soup = BeautifulSoup(html, HTML_PARSER)
    document_title = get_document_title(soup)
    container = clean_container(find_main_container(soup))
    sections = extract_sections(container, url)
    return document_title, sections


class TokenCounter:
    def __init__(self, mode: str):
        self.mode = mode
        self._enc = None
        self._hf_tok = None
        if mode == "tiktoken":
            import tiktoken
            self._enc = tiktoken.get_encoding("cl100k_base")
        elif mode.startswith("hf:"):
            from transformers import AutoTokenizer
            self._hf_tok = AutoTokenizer.from_pretrained(mode.split("hf:", 1)[1])
            self._hf_tok.model_max_length = int(1e9)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.mode == "tiktoken":
            return len(self._enc.encode(text))
        if self.mode.startswith("hf:"):
            return len(self._hf_tok.encode(text, add_special_tokens=False))
        words = len(text.split())
        chars = len(text)
        return max(1, round((chars / 4 + words * 1.3) / 2))


def pack_section_into_chunks(
    section: Dict[str, Any], max_tokens: int, overlap_tokens: int, counter: TokenCounter
) -> List[Dict[str, Any]]:
    paragraphs = section["text_parts"]
    chunks: List[Dict[str, Any]] = []
    current_paras: List[str] = []
    current_tokens = 0

    for para in paragraphs:
        p_tokens = counter.count(para)
        if current_paras and current_tokens + p_tokens > max_tokens:
            chunks.append({"text": "\n\n".join(current_paras).strip()})
            if overlap_tokens > 0:
                overlap_paras, tokens_acc = [], 0
                for prev in reversed(current_paras):
                    t = counter.count(prev)
                    if tokens_acc + t > overlap_tokens:
                        break
                    overlap_paras.insert(0, prev)
                    tokens_acc += t
                current_paras, current_tokens = overlap_paras, tokens_acc
            else:
                current_paras, current_tokens = [], 0
        current_paras.append(para)
        current_tokens += p_tokens

    if current_paras:
        chunks.append({"text": "\n\n".join(current_paras).strip()})
    if not chunks:
        chunks = [{"text": ""}]

    for c in chunks:
        c["code"] = [
            cb for cb in section["code"]
            if f"```{cb['language']}\n{cb['text']}\n```" in c["text"]
        ]
    return chunks


def classify_chunk(
    text: str, code: List[Dict[str, str]], token_count: int, min_tokens: int, seen_hashes: set
) -> Tuple[bool, str]:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    if not normalized:
        return True, "empty"
    if BOILERPLATE_RE.match(normalized):
        return True, "boilerplate"

    content_hash = hashlib.sha256(normalized.encode()).hexdigest()
    if content_hash in seen_hashes:
        return True, "duplicate_content"
    seen_hashes.add(content_hash)

    if token_count < min_tokens and not code:
        return True, "too_short"

    alnum_ratio = sum(ch.isalnum() for ch in normalized) / max(len(normalized), 1)
    if alnum_ratio < 0.2 and not code:
        return True, "low_content"

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    bullet_lines = [ln for ln in lines if ln.startswith("- ")]
    if bullet_lines and len(bullet_lines) == len(lines) and not code:
        avg_words = sum(len(ln[2:].split()) for ln in bullet_lines) / len(bullet_lines)
        has_sentence_punct = any(ch in text for ch in ".!?")
        if avg_words <= 6 and not has_sentence_punct:
            return True, "nav_like"

    return False, ""


def collect_urls(cfg: DictConfig) -> Tuple[List[str], List[str]]:
    urls: List[str] = []
    if cfg.urls_file:
        with open(cfg.urls_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    urls.append(line)
    if cfg.urls:
        urls.extend(cfg.urls)
    if cfg.sitemap:
        urls.extend(fetch_sitemap_urls(cfg.sitemap, cfg.timeout, cfg.user_agent))

    seen: Set[str] = set()
    unique: List[str] = []
    pdfs: List[str] = []
    for u in urls:
        if u in seen:
            continue
        seen.add(u)
        (pdfs if is_pdf_url(u) else unique).append(u)
    return unique, pdfs


def print_summary(stats: Dict[str, Any], cfg: DictConfig):
    tokens = stats["tokens_usable"]
    line = "=" * 64
    print("\n" + line)
    print(" SCRAPE + CHUNK SUMMARY")
    print(line)
    print(f"Pages requested:            {stats['pages_requested']}")
    print(f"Pages fetched OK:           {stats['pages_fetched']}")
    print(f"PDFs skipped (not ingested):{stats['pdfs_skipped']:>5}")
    print(f"Pages failed:               {stats['pages_failed']}")
    print("-" * 64)
    print(f"Total chunks written:       {stats['chunks_total']}")
    print(f"  usable (non-degenerate):  {stats['chunks_usable']}")
    print(f"  flagged degenerate:       {stats['chunks_degenerate']}")
    for reason, count in stats["degenerate_reasons"].most_common():
        print(f"      {reason:<20} {count}")
    print("-" * 64)
    if tokens:
        print(f"Token stats (usable chunks, tokenizer={cfg.tokenizer}):")
        print(f"  total tokens:             {sum(tokens):,}")
        print(f"  mean/chunk:               {statistics.mean(tokens):.1f}")
        print(f"  median/chunk:             {statistics.median(tokens):.1f}")
        print(f"  min / max:                {min(tokens)} / {max(tokens)}")
    else:
        print("No usable chunks -- no token stats to report.")
    print("-" * 64)
    print(f"Code blocks extracted:      {stats['code_blocks']}")
    est = stats["chunks_usable"] * cfg.questions_per_chunk
    print(f"Estimated RAFT examples @ {cfg.questions_per_chunk} questions/chunk: {est:,}")
    print(line + "\n")


def run(cfg: DictConfig):
    session = requests.Session()
    rate_limiter = DomainRateLimiter(cfg.delay)
    counter = TokenCounter(cfg.tokenizer)

    seed_urls, seed_pdfs = collect_urls(cfg)
    skipped_pdfs: Set[str] = set(seed_pdfs)
    if seed_pdfs:
        log.info("Excluded %d PDF URL(s) from the input list (PDFs are never ingested).", len(seed_pdfs))
    if cfg.max_pages and not cfg.follow_links:
        seed_urls = seed_urls[: cfg.max_pages]
    if not seed_urls:
        raise ValueError("No non-PDF URLs to process. Set scrape.urls_file, scrape.urls and/or scrape.sitemap.")
    log.info("Collected %d seed URL(s).", len(seed_urls))

    if cfg.follow_links:
        fetched_html, crawl_pdfs, pages_failed = crawl_same_domain(
            seed_urls, cfg.max_depth, cfg.max_pages, session, rate_limiter,
            cfg.timeout, cfg.user_agent, cfg.include_regex,
        )
        skipped_pdfs |= crawl_pdfs
    else:
        fetched_html: Dict[str, str] = {}
        pages_failed = 0
        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            futures = {
                pool.submit(fetch_url, session, url, cfg.timeout, rate_limiter, cfg.user_agent): url
                for url in seed_urls
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Fetching"):
                url = futures[future]
                try:
                    fetched_html[url] = future.result()
                except PdfSkipped:
                    skipped_pdfs.add(url)
                except Exception as e:
                    pages_failed += 1
                    log.warning("Failed to fetch %s: %s", url, e)

    pages_requested = len(fetched_html) + len(skipped_pdfs) + pages_failed
    if skipped_pdfs:
        log.info("Skipped %d PDF(s) in total.", len(skipped_pdfs))

    seen_hashes: set = set()
    stats = {
        "pages_requested": pages_requested,
        "pages_fetched": len(fetched_html),
        "pages_failed": pages_failed,
        "pdfs_skipped": len(skipped_pdfs),
        "chunks_total": 0,
        "chunks_usable": 0,
        "chunks_degenerate": 0,
        "degenerate_reasons": Counter(),
        "code_blocks": 0,
        "tokens_usable": [],
    }

    output_path = Path(cfg.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if skipped_pdfs:
        skipped_path = output_path.with_suffix(".skipped_pdfs.txt")
        skipped_path.write_text("\n".join(sorted(skipped_pdfs)) + "\n", encoding="utf-8")
        log.info("Wrote the list of skipped PDFs to %s", skipped_path)

    with open(output_path, "w", encoding="utf-8") as out_f:
        for url, html in tqdm(fetched_html.items(), desc="Parsing"):
            try:
                document_title, sections = extract_page(html, url)
            except Exception as e:
                log.error("Failed to parse %s: %s", url, e, exc_info=True)
                continue

            for section in sections:
                parts = pack_section_into_chunks(section, cfg.chunk_size_tokens, cfg.overlap_tokens, counter)
                for chunk_index, part in enumerate(parts):
                    text = part["text"]
                    code = part["code"]
                    token_count = counter.count(text)
                    is_deg, reason = classify_chunk(text, code, token_count, cfg.min_chunk_tokens, seen_hashes)
                    chunk_id = hashlib.sha256(
                        f"{url}|{'>'.join(section['breadcrumbs'])}|{chunk_index}".encode()
                    ).hexdigest()[:16]

                    record = {
                        "id": chunk_id,
                        "title": section["title"],
                        "section": section["title"],
                        "breadcrumbs": section["breadcrumbs"],
                        "document_title": document_title,
                        "url": url,
                        "text": text,
                        "code": code,
                        "tokens": token_count,
                        "chunk_index": chunk_index,
                        "is_degenerate": is_deg,
                        "degenerate_reason": reason,
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                    stats["chunks_total"] += 1
                    stats["code_blocks"] += len(code)
                    if is_deg:
                        stats["chunks_degenerate"] += 1
                        stats["degenerate_reasons"][reason] += 1
                    else:
                        stats["chunks_usable"] += 1
                        stats["tokens_usable"].append(token_count)

    log.info("Wrote %d chunks to %s", stats["chunks_total"], output_path)
    print_summary(stats, cfg)


@hydra.main(config_path="../configs/dataset_gen/", config_name="template", version_base=None)
def main(cfg: DictConfig):
    run(cfg.scrape)


if __name__ == "__main__":
    main()