"""Robust, dependency-free downloader (stdlib urllib) driven by a list of specs from the Hydra config.

Guarantees, per file:
  * retries with exponential backoff + jitter (5xx, 429, 408, timeouts, resets), honours numeric & HTTP-date Retry-After
  * streaming to <file>.part, atomic rename, resume with HTTP Range after an interrupted/truncated transfer
  * truncation check (Content-Length / Content-Range) + content validation (HTML/XHTML/PDF/gzip/XML sanity)
  * bot-challenge / WAF detection (HTTP 202, 403/503 challenge pages up to 250 KB): reported as failure, never saved
  * ordered fallback URLs, per-host politeness delay, idempotent re-runs (valid files are skipped)
  * early-stop crawling when max_files is reached and query-safe XML sitemap detection
  * Hugging Face dataset snapshot pre-downloading (supports repo-level & config-level snapshots)
  * a manifest (url, final url, status, bytes, sha256, licence, error) for every file, written at the end
Spec types: url | celex | discover | sitemap | index | hf_snapshot
"""
import datetime as dt
from email.utils import parsedate_to_datetime
import hashlib
import http.client
import json
import os
import random
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse

UA = "Mozilla/5.0 (compatible; dapt-research/0.1; +https://europa.eu)"
CELLAR = "https://publications.europa.eu/resource/celex/"
EURLEX_HTML = "https://eur-lex.europa.eu/legal-content/{lang2}/TXT/HTML/?uri=CELEX:{celex}"
LANG2 = {"eng": "EN", "fra": "FR", "deu": "DE", "spa": "ES", "ita": "IT", "nld": "NL", "por": "PT"}
CHALLENGE = (
    b"awswaf",
    b"aws-waf",
    b"just a moment",
    b"attention required",
    b"access denied",
    b"cf-browser-verification",
    b"captcha",
    b"enable javascript",
    b"challenge-platform",
    b"_cf_chl_opt",
)


class FetchError(Exception):
    """Permanent for this URL (try the next fallback)."""


class RetryableError(FetchError):
    """Transient: worth another attempt."""


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _parse_retry_after(val: str):
    if not val:
        return None
    val = val.strip()
    if val.replace(".", "", 1).isdigit():
        return max(0.0, float(val))
    try:
        dt_val = parsedate_to_datetime(val)
        now = dt.datetime.now(dt_val.tzinfo or dt.timezone.utc)
        return max(0.0, (dt_val - now).total_seconds())
    except Exception:  # noqa: BLE001
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_file(path: Path, kind: str, min_bytes: int):
    """Return None if the file looks like a real document of `kind`, else a reason string."""
    size = path.stat().st_size
    if size < min_bytes:
        return f"too small ({size} bytes < {min_bytes})"
    with open(path, "rb") as f:
        head = f.read(250_000)
        f.seek(max(0, size - 2048))
        tail = f.read()

    if size <= 250_000:
        low = head.lower()
        if any(m in low for m in CHALLENGE):
            return "looks like a bot-challenge / access-denied page"

    h = head[:4096].lower()
    if kind == "html" and not any(m in h for m in (b"<html", b"<!doctype html", b"<body", b"<?xml")):
        return "not HTML/XHTML"
    if kind == "pdf" and (not head.startswith(b"%PDF-") or b"%%EOF" not in tail):
        return "not a complete PDF (bad header or missing %%EOF)"
    if kind == "gzip" and head[:2] != b"\x1f\x8b":
        return "not gzip data"
    if kind == "xml" and b"<" not in h:
        return "not XML"
    return None


class Fetcher:
    def __init__(self, user_agent=UA, timeout=60, retries=5, backoff=2.0, min_interval=1.0, sleep=time.sleep):
        self.ua, self.timeout, self.retries, self.backoff = user_agent, timeout, retries, backoff
        self.min_interval, self.sleep, self._last = min_interval, sleep, {}

    def _polite(self, url):
        host = urlparse(url).netloc
        wait = self.min_interval - (time.monotonic() - self._last.get(host, -1e9))
        if wait > 0:
            self.sleep(wait)
        self._last[host] = time.monotonic()

    # ---- one HTTP attempt: streams into `part`, resuming if a partial file exists
    def _attempt(self, url, part: Path, headers):
        hdr = {
            "User-Agent": self.ua,
            "Accept": "*/*",
            "Accept-Encoding": "identity",
            **(headers or {}),
        }
        resume = part.stat().st_size if part.exists() else 0
        if resume:
            hdr["Range"] = f"bytes={resume}-"
        try:
            resp = urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=self.timeout)
        except urllib.error.HTTPError as e:
            if e.code == 416:  # stale partial file
                part.unlink(missing_ok=True)
                raise RetryableError("416 range not satisfiable, restarting")
            if e.code in (408, 425, 429, 500, 502, 503, 504):
                err = RetryableError(f"HTTP {e.code}")
                err.retry_after = _parse_retry_after(e.headers.get("Retry-After", ""))
                raise err
            if e.code == 300:
                raise FetchError("HTTP 300 (multiple choices / ambiguous resource)")
            raise FetchError(f"HTTP {e.code}")
        except (urllib.error.URLError, socket.timeout, ConnectionError, http.client.HTTPException) as e:
            raise RetryableError(f"network error: {e}")

        status = resp.status
        if status == 202 or resp.headers.get("x-amzn-waf-action"):
            resp.close()
            raise FetchError("HTTP 202 / WAF challenge: the site wants a JavaScript browser")

        if status == 206 and resume:
            m = re.match(r"bytes (\d+)-\d+/(\d+|\*)", resp.headers.get("Content-Range", ""))
            if not m or int(m.group(1)) != resume:
                resp.close()
                part.unlink(missing_ok=True)
                raise RetryableError("bad Content-Range, restarting")
            mode = "ab"
            total = int(m.group(2)) if m.group(2) != "*" else None
        else:
            mode = "wb"  # fresh download, or server ignored Range
            cl = resp.headers.get("Content-Length")
            total = int(cl) if cl and cl.isdigit() else None

        info = {"final_url": resp.geturl(), "content_type": resp.headers.get("Content-Type", "")}
        try:
            with open(part, mode) as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        except (socket.timeout, ConnectionError, http.client.IncompleteRead, http.client.HTTPException) as e:
            raise RetryableError(f"transfer interrupted: {type(e).__name__}")  # `part` kept -> next attempt resumes
        finally:
            resp.close()

        size = part.stat().st_size
        if total is not None and size != total:
            raise RetryableError(f"truncated ({size}/{total} bytes)")
        return info

    def get(self, url, dest, headers=None, kind="any", min_bytes=1, force=False):
        """Download one URL. Returns a result dict; never raises for expected failures."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        res = {"url": url, "dest": str(dest), "retrieved": _now(), "attempts": 0}
        if dest.exists() and not force and kind != "auto" and validate_file(dest, kind, min_bytes) is None:
            return {**res, "status": "cached", "bytes": dest.stat().st_size, "sha256": sha256_file(dest)}

        part = dest.with_name(dest.name + ".part")
        last = None
        for attempt in range(1, self.retries + 1):
            res["attempts"] = attempt
            try:
                self._polite(url)
                info = self._attempt(url, part, headers)
                why = validate_file(part, "any" if kind == "auto" else kind, min_bytes)
                if why:
                    part.unlink(missing_ok=True)
                    raise FetchError(why)
                os.replace(part, dest)
                if kind == "auto":
                    dest = _fix_suffix(dest)
                    res["dest"] = str(dest)
                return {**res, **info, "status": "ok", "bytes": dest.stat().st_size, "sha256": sha256_file(dest)}
            except RetryableError as e:
                last = str(e)
                if attempt < self.retries:
                    delay = getattr(e, "retry_after", None)
                    if delay is None:
                        delay = (self.backoff ** (attempt - 1)) + random.uniform(0.1, 0.75)
                    self.sleep(min(delay, 120))
            except FetchError as e:
                part.unlink(missing_ok=True)
                return {**res, "status": "failed", "error": str(e)}
        return {**res, "status": "failed", "error": f"gave up after {self.retries} attempts: {last}"}

    def get_first(self, urls, dest, **kw):
        errors = []
        for u in urls:
            r = self.get(u, dest, **kw)
            if r["status"] != "failed":
                return r
            errors.append(f"{u} -> {r['error']}")
        return {
            "url": urls[0],
            "dest": str(dest),
            "status": "failed",
            "error": " | ".join(errors),
            "retrieved": _now(),
            "attempts": 0,
        }


def _fix_suffix(p: Path) -> Path:
    """For auto-detected files: give the file the extension that matches its content."""
    with open(p, "rb") as f:
        head = f.read(16)
    want = ".pdf" if head.startswith(b"%PDF-") else ".gz" if head[:2] == b"\x1f\x8b" else None
    if want and not p.name.lower().endswith((want, ".tgz", ".tar.gz")):
        q = p.with_name(p.stem + want if p.suffix in (".html", ".bin") else p.name + want)
        os.replace(p, q)
        return q
    return p


def _slug(url: str) -> str:
    u = urlparse(url)
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(u.path).name or "index")[:80]
    return f"{base}-{hashlib.sha1(url.encode()).hexdigest()[:8]}"


def _links(raw: bytes, base: str):
    txt = raw.decode("utf-8", "ignore")
    found = re.findall(r"""href\s*=\s*["']([^"'#]+)["']""", txt, flags=re.I) + re.findall(
        r"<loc>\s*([^<\s]+)\s*</loc>", txt
    )
    seen, out = set(), []
    for h in found:
        u = urljoin(base, h.replace("&amp;", "&"))
        if u not in seen and u.startswith("http"):
            seen.add(u)
            out.append(u)
    return out


# ---------------------------------------------------------------- spec handlers

def _do_url(f: Fetcher, spec, root: Path):
    """{type: url, url|urls: [...], dest: rel/path.ext, kind: html|pdf|gzip|xml|any, min_bytes}"""
    urls = list(spec.get("urls") or [spec["url"]])
    return [
        f.get_first(
            urls,
            root / spec["dest"],
            headers=dict(spec.get("headers") or {}),
            kind=spec.get("kind", "any"),
            min_bytes=int(spec.get("min_bytes", 1)),
        )
    ]


def _do_celex(f: Fetcher, spec, root: Path):
    """{type: celex, celex: [...], lang: eng, dest_dir}: EU legal acts / CJEU judgments via the Cellar API.
    Cellar needs no JavaScript challenge (EUR-Lex does), content-negotiated by Accept/Accept-Language."""
    lang = spec.get("lang", "eng")
    base = spec.get("base_url", CELLAR)
    out = []
    for celex in spec["celex"]:
        urls = [base + quote(celex, safe="")]
        if not spec.get("base_url"):
            urls.append(EURLEX_HTML.format(lang2=LANG2.get(lang, "EN"), celex=quote(celex, safe="")))
        dest = root / spec["dest_dir"] / f"{re.sub(r'[^A-Za-z0-9]+', '_', celex)}_{lang}.html"
        hdr = {"Accept": "application/xhtml+xml, text/html;q=0.9", "Accept-Language": lang}
        out.append(f.get_first(urls, dest, headers=hdr, kind="html", min_bytes=int(spec.get("min_bytes", 3000))))
    return out


def _fetch_page(f: Fetcher, url, root: Path):
    r = f.get(url, root / ".pages" / (_slug(url) + ".html"), kind="any", min_bytes=1)
    return r, (Path(r["dest"]).read_bytes() if r["status"] != "failed" else b"")


def _download_targets(f, urls, spec, root):
    out = []
    for u in urls:
        suffix = ".bin" if "." not in Path(urlparse(u).path).name else ""
        out.append(
            f.get(
                u,
                root / spec["dest_dir"] / (_slug(u) + suffix),
                kind="auto" if spec.get("kind", "auto") == "auto" else spec["kind"],
                min_bytes=int(spec.get("min_bytes", 200)),
            )
        )
    return out


def _do_discover(f: Fetcher, spec, root: Path):
    """{type: discover, start: [urls], follow: regex (pages to expand), take: regex (files to download),
        depth: 2, max_pages, max_files, same_host: true, dest_dir}"""
    take = re.compile(spec["take"])
    follow = re.compile(spec["follow"]) if spec.get("follow") else None
    exclude = re.compile(spec["exclude"]) if spec.get("exclude") else None
    max_files = int(spec.get("max_files", 500))
    max_pages = int(spec.get("max_pages", 200))

    start = list(spec["start"])
    if spec.get("start_count"):  # "https://x/list?page={i}" x start_count pages
        start = [u.format(i=i) for u in start for i in range(int(spec["start_count"]))]

    host = lambda u: urlparse(u).netloc.lower().removeprefix("www.")  # noqa: E731
    hosts = {host(u) for u in start}
    frontier, seen, targets, out = list(start), set(start), [], []
    pages = 0

    for _ in range(int(spec.get("depth", 2)) + 1):
        if len(targets) >= max_files:
            break
        nxt = []
        for page in frontier:
            if pages >= max_pages or len(targets) >= max_files:
                break
            pages += 1
            r, raw = _fetch_page(f, page, root)
            if r["status"] == "failed":
                out.append({**r, "name": spec.get("name")})
                continue
            for u in _links(raw, page):
                if spec.get("same_host", True) and host(u) not in hosts:
                    continue
                if exclude and exclude.search(u):
                    continue
                if take.search(u) and u not in targets:
                    targets.append(u)
                    if len(targets) >= max_files:
                        break
                elif follow and follow.search(u) and u not in seen:
                    seen.add(u)
                    nxt.append(u)
        frontier = nxt

    targets = targets[:max_files]
    if not targets:
        out.append(
            {
                "url": ";".join(start[:2]) + (" ..." if len(start) > 2 else ""),
                "status": "failed",
                "dest": "",
                "retrieved": _now(),
                "attempts": 0,
                "error": "discovery found 0 files: the site layout probably differs from the `follow`/`take` regexes",
            }
        )
    return out + _download_targets(f, targets, spec, root)


def _do_sitemap(f: Fetcher, spec, root: Path):
    """{type: sitemap, sitemap: url, take: regex, max_files, dest_dir}: robust alternative to crawling."""
    take = re.compile(spec["take"])
    todo, seen_xml, urls, n = [spec["sitemap"]], {spec["sitemap"]}, [], 0
    max_sitemaps = int(spec.get("max_sitemaps", 100))

    while todo and n < max_sitemaps:
        n += 1
        r, raw = _fetch_page(f, todo.pop(0), root)
        if r["status"] == "failed":
            return [r]
        for u in _links(raw, r["url"]):
            if urlparse(u).path.lower().endswith(".xml"):
                if u not in seen_xml:
                    seen_xml.add(u)
                    todo.append(u)
            else:
                urls.append(u)

    urls = [u for u in dict.fromkeys(urls) if take.search(u)][: int(spec.get("max_files", 500))]
    if not urls:
        return [
            {
                "url": spec["sitemap"],
                "status": "failed",
                "dest": "",
                "retrieved": _now(),
                "attempts": 0,
                "error": "sitemap yielded 0 URLs matching `take`",
            }
        ]
    return _download_targets(f, urls, spec, root)


def _do_index(f: Fetcher, spec, root: Path):
    """{type: index, url: directory-listing, pattern: regex, pick: latest|all, dest_dir, kind: gzip}
    e.g. DILA open data: https://echanges.dila.gouv.fr/OPENDATA/CASS/ (multi-GB tar.gz, resumable)."""
    r, raw = _fetch_page(f, spec["url"], root)
    if r["status"] == "failed":
        return [r]
    pat = re.compile(spec["pattern"])
    hits = sorted({u for u in _links(raw, spec["url"]) if pat.search(Path(urlparse(u).path).name)})
    if not hits:
        return [{**r, "status": "failed", "error": f"no link matches {spec['pattern']!r} in the listing"}]
    if spec.get("pick", "latest") == "latest":
        hits = hits[-1:]
    return [
        f.get(
            u,
            root / spec["dest_dir"] / Path(urlparse(u).path).name,
            kind=spec.get("kind", "gzip"),
            min_bytes=int(spec.get("min_bytes", 1000)),
        )
        for u in hits
    ]


def _do_hf_snapshot(f: Fetcher, spec, root: Path):
    """{type: hf_snapshot, repo_id, repo_type: dataset, allow_patterns: [...], revision, dest_dir}
    Pre-downloads Hugging Face repos/subsets locally during the download phase."""
    try:
        from huggingface_hub import snapshot_download

        dest = root / spec["dest_dir"]
        dest.mkdir(parents=True, exist_ok=True)
        p = snapshot_download(
            repo_id=spec["repo_id"],
            repo_type=spec.get("repo_type", "dataset"),
            allow_patterns=list(spec.get("allow_patterns") or []) or None,
            ignore_patterns=list(spec.get("ignore_patterns") or []) or None,
            revision=spec.get("revision"),
            local_dir=str(dest),
        )
        total_bytes = sum(fp.stat().st_size for fp in Path(p).rglob("*") if fp.is_file())
        return [
            {
                "url": f"hf://{spec['repo_id']}",
                "dest": p,
                "status": "ok",
                "bytes": total_bytes,
                "retrieved": _now(),
                "attempts": 1,
            }
        ]
    except Exception as e:  # noqa: BLE001
        return [
            {
                "url": f"hf://{spec['repo_id']}",
                "dest": "",
                "status": "failed",
                "retrieved": _now(),
                "attempts": 1,
                "error": f"{type(e).__name__}: {e}",
            }
        ]


HANDLERS = {
    "url": _do_url,
    "celex": _do_celex,
    "discover": _do_discover,
    "sitemap": _do_sitemap,
    "index": _do_index,
    "hf_snapshot": _do_hf_snapshot,
}


def download_all(
    specs,
    root,
    min_interval=1.0,
    user_agent=UA,
    fetcher=None,
    manifest_name="_download_manifest.jsonl",
    retries=5,
    backoff=2.0,
    timeout=60,
):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    f = fetcher or Fetcher(
        user_agent=user_agent,
        min_interval=min_interval,
        retries=retries,
        backoff=backoff,
        timeout=timeout,
    )
    results = []
    for spec in specs:
        kind = spec["type"]
        required = bool(spec.get("required", kind in ("url", "celex", "hf_snapshot")))
        for r in HANDLERS[kind](f, spec, root):
            r.update(name=spec.get("name", kind), type=kind, required=required, license=spec.get("license", ""))
            results.append(r)
    with open(root / manifest_name, "w") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return results


def summarize(results) -> bool:
    """Print a report; return False if any *required* download failed."""
    by = {}
    for r in results:
        by.setdefault(r["name"], []).append(r)
    ok_all = True
    print(f"{'source':28} {'ok':>4} {'cached':>6} {'failed':>6} {'MB':>8}")
    for name, rs in by.items():
        n_ok = sum(r["status"] == "ok" for r in rs)
        n_c = sum(r["status"] == "cached" for r in rs)
        n_f = sum(r["status"] == "failed" for r in rs)
        mb = sum(r.get("bytes", 0) for r in rs) / 1e6
        print(f"{name:28} {n_ok:4d} {n_c:6d} {n_f:6d} {mb:8.1f}")
        shown = 0
        for r in rs:
            if r["status"] == "failed":
                ok_all &= not r["required"]
                if shown < 3:
                    print(
                        f"    [{'REQUIRED' if r['required'] else 'optional'}] {r['url']}\n"
                        f"        {str(r.get('error'))[:260]}"
                    )
                shown += 1
        if n_f > shown:
            print(f"    ... and {n_f - shown} more failures (see _download_manifest.jsonl)")
    print("OK" if ok_all else "FAILED: at least one required download failed (see above)")
    return ok_all