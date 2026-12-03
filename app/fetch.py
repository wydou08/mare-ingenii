"""
Mare Ingenii — fetch tiers.

Two jobs, both cheap and model-free:
  1. Classify a URL into a `source_type` (which decides HOW we'd fetch it).
  2. Decide whether we even need to fetch — the *body-wins* rule: if your email
     already carries substantial text, that IS the source. No scraping attempted,
     no failure state. Your paste beats any scraper.

`fetch_source()` is the real, tiered implementation:

    youtube        -> caption transcript (youtube-transcript-api)
    arxiv          -> the abstract via arXiv's own API (beats scraping the page)
    wikipedia      -> the REST summary API
    pdf            -> pypdf text extraction
    web/paper/...  -> HTTP GET with a browser User-Agent, then trafilatura

NO SUBSTITUTION ON FAILURE. If a URL is dead, paywalled, or blocked, this returns
None and the card is marked `failed` (which derives a RED status). It does NOT go
looking for "a similar article". This is a curated collection: the right response
to a missing bottle is to report its absence, not to pour something else.

Nothing here calls a model, and nothing about a card ever leaves the machine —
only the URL you saved is requested, and only from the site it points at.
INGENII_FETCH=0 disables the network entirely.
"""

from __future__ import annotations

import io
import os
import re
from urllib.parse import urlparse, quote

# how much real text in the body counts as "the body carries the content"
BODY_WINS_MIN_CHARS = 80

# head-biased cap: the lede carries the substance
MAX_CHARS = int(os.environ.get("INGENII_FETCH_CHARS", "8000"))
TIMEOUT = int(os.environ.get("INGENII_FETCH_TIMEOUT", "25"))

# Sites that block non-browser clients answer 403 to a default python UA.
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/126.0 Safari/537.36")


def classify_url(url: str) -> str:
    host = (urlparse(url).netloc or "").lower()
    path = (urlparse(url).path or "").lower()
    if "youtu.be" in host or "youtube.com" in host:
        return "youtube"
    if host in ("x.com", "twitter.com", "t.co") or host.endswith(".t.co"):
        return "tweet"
    if "arxiv.org" in host:
        return "arxiv"
    if "wikipedia.org" in host:
        return "wikipedia"
    if "huggingface.co" in host and "/papers" in path:
        return "paper"
    if "archive.org" in host:
        return "archive"
    if "chatgpt.com" in host and "/s/" in path:
        return "share"
    if path.endswith(".pdf"):
        return "pdf"
    return "web"


def pick_source_type(urls: list[str]) -> str:
    """A card's source_type comes from its first URL, or 'text' if it's a pure idea."""
    if not urls:
        return "text"
    return classify_url(urls[0])


def decide_fetch(body_text: str, source_type: str) -> str:
    """The fetch_status recorded BEFORE any real fetch.
    A successful fetch upgrades 'pending' -> 'fetched'."""
    if len(body_text.strip()) >= BODY_WINS_MIN_CHARS:
        return "body"                     # your note is enough — don't fetch
    if source_type == "text":
        return "title_only"               # pure spark, empty body
    if source_type in ("tweet", "share"):
        # fetch-hostile AND no substantial body -> we can't retrieve it
        return "unfetchable"
    return "pending"                       # fetchable tier


# ---------------------------------------------------------------------------
# tiers
# ---------------------------------------------------------------------------

def _trim(text):
    if not text:
        return None
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text).strip()
    return text[:MAX_CHARS] or None


def _get(url, **kw):
    import requests
    return requests.get(url, headers={"User-Agent": UA, "Accept-Language": "en,fr;q=0.8"},
                        timeout=TIMEOUT, **kw)


def _fetch_html(url):
    """Readable article text. trafilatura strips nav/sidebar/footer boilerplate,
    which a tag-stripping regex cannot do."""
    import trafilatura
    r = _get(url)
    if r.status_code != 200 or not r.text:
        return None
    return _trim(trafilatura.extract(r.text, include_comments=False,
                                     include_tables=True, favor_precision=True))


def _fetch_pdf(url):
    from pypdf import PdfReader
    r = _get(url)
    if r.status_code != 200:
        return None
    reader = PdfReader(io.BytesIO(r.content))
    out = []
    for page in reader.pages[:20]:                    # 20 pages is plenty for a card
        out.append(page.extract_text() or "")
        if sum(len(p) for p in out) > MAX_CHARS:
            break
    return _trim("\n".join(out))


def _fetch_youtube(url):
    from youtube_transcript_api import YouTubeTranscriptApi
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    if not m:
        return None
    vid = m.group(1)
    for langs in (["en"], ["fr"], None):
        try:
            tr = (YouTubeTranscriptApi.get_transcript(vid, languages=langs) if langs
                  else YouTubeTranscriptApi.get_transcript(vid))
            return _trim(" ".join(seg["text"] for seg in tr))
        except Exception:                              # noqa: BLE001
            continue
    return None


def _fetch_arxiv(url):
    """arXiv publishes an API; use it instead of scraping the abstract page."""
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", url)
    if not m:
        return _fetch_html(url)
    r = _get("http://export.arxiv.org/api/query?id_list=" + m.group(1))
    if r.status_code != 200:
        return None
    # The Atom feed opens with its OWN <title> ("ArXiv Query: search_query=..."),
    # so scope to the <entry> block or you extract the query back out of itself.
    entry = re.search(r"<entry>(.*?)</entry>", r.text, re.S)
    scope = entry.group(1) if entry else ""
    title = re.search(r"<title>(.*?)</title>", scope, re.S)
    summary = re.search(r"<summary>(.*?)</summary>", scope, re.S)
    parts = [re.sub(r"\s+", " ", t.group(1)).strip() for t in (title, summary) if t]
    return _trim("\n\n".join(parts)) if parts else None


def _fetch_wikipedia(url):
    slug = (urlparse(url).path or "").rsplit("/", 1)[-1]
    host = urlparse(url).netloc or "en.wikipedia.org"
    if not slug:
        return _fetch_html(url)
    r = _get("https://%s/api/rest_v1/page/summary/%s" % (host, quote(slug)))
    if r.status_code == 200:
        extract = r.json().get("extract")
        if extract:
            return _trim(extract)
    return _fetch_html(url)


_TIERS = {
    "youtube": _fetch_youtube,
    "arxiv": _fetch_arxiv,
    "wikipedia": _fetch_wikipedia,
    "pdf": _fetch_pdf,
}


def fetch_source(url, source_type, title=""):
    """Extracted source text, or None.

    Never raises — a fetch failure must not stop a card being created; that is
    what fetch_status records. `title` is accepted and ignored: it exists only so
    older call sites keep working. Nothing about your card is ever sent anywhere.
    """
    if os.environ.get("INGENII_FETCH") == "0":
        return None
    if not url:
        return None
    fn = _TIERS.get(source_type, _fetch_html)
    try:
        text = fn(url)
    except Exception:                                  # noqa: BLE001
        return None
    return text if (text and len(text) > 200) else None
