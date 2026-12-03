"""
Mare Ingenii — Card schema.

One email -> one or more Cards. A Card is the atomic unit of your idea-space:
it becomes a single point in Qdrant (vector = embedding of title+summary+entities,
payload = everything below) and a single glowy node in the 3D UI.

Design decisions baked in here (from our conversation):
  - `kind` is your loose bucket (article/idea/diy/...), NORMALIZED. It is NOT the
    map axis. It's for filtering ("show only my own ideas").
  - `entities[]` is the emergent map axis, read from CONTENT, and may hold MANY
    entities — a multi-entity card is a *bridge* between regions (serendipity fuel).
  - Two timestamps: `date` = when you had the idea (the axis you care about);
    `ingested_at` = when Mare Ingenii saw it. Never conflate them.
  - Fuzzy dates are first-class: `date_precision` + `date_raw` so "summer 2003"
    stays honest instead of pretending to be a precise day.
  - `holding_bay` = the launchpad for ill-defined sparks, not a junk drawer.
  - `status` (blue/yellow/red) is DERIVED, never hand-maintained.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict


# --- controlled value sets (kept as plain strings; enums would be overkill) ---

# `kind`: your normalized buckets. The extractor maps messy prefixes onto these
# (Articles/Article -> article, IDEA/Ideas/Idea -> idea, etc.).
KINDS = {"article", "idea", "diy", "project", "book", "quote", "note", "other"}

# `source_type`: decides the fetch tier. Derived from the URL (or "text" if none).
SOURCE_TYPES = {
    "web",         # blog / news article  -> searxng reader
    "arxiv",       # arxiv.org            -> abstract fetch
    "paper",       # huggingface papers   -> abstract fetch
    "archive",     # archive.org          -> metadata / public-domain text
    "youtube",     # youtu.be / youtube   -> captions/transcript
    "pdf",         # *.pdf                -> text extraction
    "tweet",       # x.com / t.co         -> usually body-wins (you paste the text)
    "share",       # chatgpt.com/s/ ...   -> typically unfetchable -> title-only
    "text",        # no URL: a pure idea
}

# `fetch_status`: how we got (or didn't get) the source content.
FETCH_STATUS = {
    "body",        # your own note carried the content; no fetch needed (body wins)
    "fetched",     # source successfully fetched (real mode)
    "pending",     # fetchable, but the spike stubbed the fetch (flip on in real mode)
    "failed",      # we TRIED and could not retrieve it: dead, paywalled, 403.
                   # No substitute is ever fetched — the card goes red so you can
                   # go and get it yourself (or paste the text into a re-send).
    "unfetchable", # fetch-hostile & no body text (share links, bare tweets)
    "title_only",  # empty body, no fetch: a "don't-you-dare-forget" spark
}

DATE_PRECISION = {"day", "month", "year", "approx"}
DATE_SOURCE = {"origdate", "email", "manual"}
# A colour must tell you WHAT TO DO, not merely that something is wrong.
STATUS = {
    "blue",    # fine, never opened
    "yellow",  # used (set from the UI)
    "red",     # the fetch was tried and FAILED — fix the URL, or paste the text
    "orange",  # fetch-hostile source (tweet/share link) — paste the text yourself
    "purple",  # orphan / holding bay — no region; needs context to be placed
}


@dataclass
class Card:
    # identity
    id: str
    msg_id: str                       # source email id -> dedup / idempotency

    # your bucket + what it's about
    kind: str                         # normalized content type
    title: str                        # cleaned subject title (original language kept)
    summary: str                      # normalized to English
    entities: list[str]               # emergent; may be many; ["unclassified"] if unplaceable
    entity_confidence: float          # 0..1 — low value routes to the holding bay

    # content + provenance
    urls: list[str] = field(default_factory=list)
    source_type: str = "text"
    body_text: str = ""               # your own note, cleaned of signatures
    kind_raw: str = ""                # original content type
    title_original: str = ""          # YOUR subject-line title, verbatim
    lang: str = "en"                  # detected language of the ORIGINAL
    fetch_status: str = "title_only"

    # dual timestamps (+ fuzziness)
    date: str = ""                    # canonical origin, best-guess ISO ("2003-06-01")
    date_precision: str = "day"
    date_raw: str = ""                # verbatim original ("summer 2003") when fuzzy
    date_source: str = "email"
    ingested_at: str = ""             # when Mare Ingenii saw it

    # routing / display (all DERIVED)
    holding_bay: bool = False
    used: bool = False                # you marked it used, from the UI
    edited_at: str = ""               # set when YOU edit title/summary;
                                      # re-extraction refuses to overwrite these
    status: str = "blue"
    pinned_origin: bool = False       # card #0 sits at (0,0,0)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


def make_card_id(msg_id: str, index: int) -> str:
    """Stable id for a card: hash(msg_id + split-index). Re-running the pipeline
    on the same email yields the same ids -> safe idempotent Qdrant upserts."""
    h = hashlib.sha1(f"{msg_id}::{index}".encode("utf-8")).hexdigest()[:12]
    return f"card_{h}"


# Why a card needs attention, and what YOU would do about it. Displayed in the
# detail panel; keep these short and actionable.
ATTENTION = {
    "red":    ("fetch failed", "the link is dead, paywalled, or blocking us — "
                               "fix the URL, or re-send the email with the text pasted in"),
    "orange": ("can't be fetched", "this kind of link can't be read automatically — "
                                   "re-send the email with the text pasted in"),
    "purple": ("no home yet", "no usable entities, so nothing placed it in a region. "
                              "Editing the text here will NOT re-place it — placement "
                              "comes from entities, so it needs the orphan rescue pass."),
}


def derive_status(card: Card) -> str:
    """Derived, never hand-maintained. Each colour is a DIFFERENT job for you:
    red = we tried to fetch and failed; orange = unfetchable by nature;
    purple = no region; yellow = you marked it used; blue = fine.

    Attention colours WIN over `used`: a card you have drawn on can still be
    missing its content, and hiding that would be worse than losing the tick."""
    if card.fetch_status == "failed":
        return "red"
    if card.fetch_status == "unfetchable":
        return "orange"
    if card.holding_bay:
        return "purple"
    if card.used:
        return "yellow"
    return "blue"
