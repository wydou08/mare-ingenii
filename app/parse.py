"""
Mare Ingenii — email parsing & normalization.

This is deliberately built for the messy format you get when you copy-paste
straight out of gmail.com: a subject line, then "Inbox",
sometimes "Summarize this email", a sender line, a date line like
"Thu, Jul 30, 9:39 AM (5 days ago)", a "to me" line, then the body — with the
occasional "Enviado desde mi Galaxy" signature trailing the body.

When you switch to IMAP, the raw email gives you clean RFC-822 headers (real
Subject, Date with a YEAR, Message-ID) — so this parser's job shrinks. We keep the
same ParsedEmail output shape either way, so nothing downstream changes.

Nothing here talks to a model. It only produces clean, structured input.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from datetime import datetime


# a block separator is a line of 5+ dashes (that's how your paste delimits emails)
BLOCK_SPLIT = re.compile(r"^-{5,}\s*$", re.MULTILINE)

# gmail web scaffolding we strip out entirely
CRUFT_LINES = {
    "inbox",
    "summarize this email",
    "enviado desde mi galaxy",     # Samsung signature (Spanish)
    "sent from my galaxy",
    "to me",
}
CRUFT_PREFIXES = ("to me", "to ")   # "to me, Alex" / "to Alex, me"

# a gmail short date line, e.g. "Thu, Jul 30, 9:39 AM (5 days ago)"
# NOTE: gmail omits the year for recent mail, so we can't read it here — IMAP will
# give us the real year. For the spike we assume the current year (see _guess_year).
DATE_RE = re.compile(
    r"^[A-Z][a-z]{2},\s+([A-Z][a-z]{2})\s+(\d{1,2}),\s+(\d{1,2}):(\d{2})\s*([AP]M)"
)

URL_RE = re.compile(r"https?://[^\s<>()\"']+")

# an origdate line in the BODY: "origdate: 1998-06" / "origdate: summer 2003" / "origdate: in 1999"
ORIGDATE_RE = re.compile(r"^\s*origdate\s*:\s*(.+?)\s*$", re.IGNORECASE)

# sender line: "Alex Example <alex@example.com>". Add your own display name(s) via
# INGENII_SENDER_NAMES="Alex Example,alexe" so bare-name sender lines are dropped too.
_NAMES = [re.escape(n.strip()) for n in os.environ.get("INGENII_SENDER_NAMES", "").split(",") if n.strip()]
SENDER_RE = re.compile("(" + "|".join(_NAMES + [r"<[^>]+@[^>]+>"]) + ")", re.IGNORECASE)

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}


@dataclass
class ParsedEmail:
    msg_id: str
    subject: str                       # full raw subject line (kind + title together)
    kind_raw: str                      # text before the first ":" in the subject
    title: str                         # text after the first ":" (or whole subject)
    body: str                          # cleaned body (signatures/cruft removed)
    urls: list[str] = field(default_factory=list)
    email_date: str = ""               # ISO, from the gmail date line (year assumed)
    # origdate overrides, if the body declared one:
    origdate_raw: str = ""             # verbatim ("summer 2003") or "" if none
    raw: str = ""                      # the original block, for debugging


def split_blocks(text: str) -> list[str]:
    blocks = [b.strip() for b in BLOCK_SPLIT.split(text)]
    return [b for b in blocks if b]


def _guess_year(month_num: int, now: datetime | None = None) -> int:
    """Gmail hides the year for recent mail. Assume the most recent past occurrence:
    if the month is after the current month, it must have been last year."""
    now = now or datetime.now()
    year = now.year
    if month_num > now.month:
        year -= 1
    return year


def _extract_date(lines: list[str]) -> str:
    for ln in lines:
        m = DATE_RE.match(ln.strip())
        if not m:
            continue
        mon, day, hh, mm, ampm = m.groups()
        month_num = MONTHS.get(mon)
        if not month_num:
            return ""
        hour = int(hh) % 12
        if ampm == "PM":
            hour += 12
        year = _guess_year(month_num)
        try:
            return datetime(year, month_num, int(day), hour, int(mm)).isoformat()
        except ValueError:
            return ""
    return ""


def _is_cruft(line: str) -> bool:
    low = line.strip().lower()
    if low in CRUFT_LINES:
        return True
    if any(low.startswith(p) and len(low) < 40 for p in CRUFT_PREFIXES):
        return True
    if DATE_RE.match(line.strip()):
        return True
    if SENDER_RE.search(line) and len(line) < 60:
        return True
    return False


def _clean_body(body_lines: list[str]) -> tuple[str, str]:
    """Return (clean_body, origdate_raw). Pulls out an `origdate:` line if present."""
    origdate_raw = ""
    kept = []
    for ln in body_lines:
        m = ORIGDATE_RE.match(ln)
        if m:
            origdate_raw = m.group(1).strip()
            continue
        kept.append(ln)
    # trim leading/trailing blank lines
    text = "\n".join(kept).strip()
    return text, origdate_raw


def parse_block(block: str) -> ParsedEmail:
    lines = block.splitlines()
    msg_id = "sample_" + hashlib.sha1(block.encode("utf-8")).hexdigest()[:10]

    # --- subject = everything before the first "Inbox" line (usually just line 1) ---
    subj_lines, rest_start = [], 0
    for i, ln in enumerate(lines):
        if ln.strip().lower() == "inbox":
            rest_start = i + 1
            break
        subj_lines.append(ln)
    else:
        # no "Inbox" marker: take the first non-empty line as the subject
        subj_lines = lines[:1]
        rest_start = 1
    subject = " ".join(s.strip() for s in subj_lines if s.strip()).strip()

    # --- date (search the whole block; the date line lives in the header area) ---
    email_date = _extract_date(lines)

    # --- body = everything after the header, minus cruft ---
    body_candidates = [ln for ln in lines[rest_start:] if not _is_cruft(ln)]
    body, origdate_raw = _clean_body(body_candidates)

    # --- urls (from the whole block so we never miss one) ---
    urls = URL_RE.findall(block)

    # --- kind : title  (split on the FIRST colon) ---
    if ":" in subject:
        kind_raw, title = subject.split(":", 1)
    else:
        kind_raw, title = "", subject
    kind_raw, title = kind_raw.strip(), title.strip()
    # if the "title" is really the pasted article/tweet text, that's fine — the
    # extractor will distill a proper title from it.

    # remove bare URLs from the body so body_text is *your note*, not the link
    body_note = URL_RE.sub("", body).strip()

    return ParsedEmail(
        msg_id=msg_id,
        subject=subject,
        kind_raw=kind_raw,
        title=title,
        body=body_note,
        urls=urls,
        email_date=email_date,
        origdate_raw=origdate_raw,
        raw=block,
    )


def parse_text(text: str) -> list[ParsedEmail]:
    return [parse_block(b) for b in split_blocks(text)]
