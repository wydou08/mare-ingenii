"""
Mare Ingenii — shared ingestion helper.

Both ingestion sources (IMAP, ideas-JSON) end up with a subject, a body, an
optional email date, and an id. This turns that into the SAME `ParsedEmail` that
parse.py produces from copy-pasted Gmail — so everything downstream (extract →
cards) behaves identically no matter where the idea came from.

We reuse parse.py's own regexes (URL_RE, ORIGDATE_RE) so the rules never drift.
"""

from __future__ import annotations

import re

from parse import ParsedEmail, URL_RE, ORIGDATE_RE

# A Mare Ingenii email is one you tagged: a short tag, a colon, then a real title.
# Structural on purpose — never a list of known tags, so any tag you invent later
# still gets in. Untagged mail (Google "Security alert" etc.) has no colon at all.
SUBJECT_RE = re.compile(r"^\s*[^:]{1,40}:")

def is_tagged(subject: str) -> bool:
    return bool(SUBJECT_RE.match(subject or ""))

def make_parsed(subject: str, body: str, email_date: str, msg_id: str) -> ParsedEmail:
    subject = (subject or "").strip()
    body = body or ""

    # kind : title  (split on the FIRST colon) — same as parse.parse_block
    if ":" in subject:
        kind_raw, title = subject.split(":", 1)
    else:
        kind_raw, title = "", subject
    kind_raw, title = kind_raw.strip(), title.strip()

    # pull an `origdate:` line out of the body (if present)
    origdate_raw, kept = "", []
    for ln in body.splitlines():
        m = ORIGDATE_RE.match(ln)
        if m:
            origdate_raw = m.group(1).strip()
            continue
        kept.append(ln)
    body_clean = "\n".join(kept).strip()

    urls = URL_RE.findall(body)
    body_note = URL_RE.sub("", body_clean).strip()   # body_text = your note, not the link

    return ParsedEmail(
        msg_id=msg_id, subject=subject, kind_raw=kind_raw, title=title,
        body=body_note, urls=urls, email_date=email_date or "",
        origdate_raw=origdate_raw, raw=body,
    )
