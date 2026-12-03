"""
Mare Ingenii — Gmail (IMAP) source.

Pulls messages from the tagged inbox and turns each into a ParsedEmail. IMAP gives
clean RFC-822 headers, so unlike copy-paste we get the real Subject, a Date with a
year, and a Message-ID for idempotency.

Credentials come from the environment (never hard-code them):
    INGENII_IMAP_HOST   default imap.gmail.com
    INGENII_IMAP_USER   your gmail address
    INGENII_IMAP_PASS   a Gmail APP PASSWORD (needs 2FA + IMAP enabled)

`parsed_from_message()` is split out so the parsing can be tested without a live
connection.
"""

from __future__ import annotations

import email
import hashlib
import imaplib
import os
from email.header import decode_header
from email.utils import parsedate_to_datetime

from parse import ParsedEmail
from ingest.common import make_parsed, is_tagged


def _decode(value: str | None) -> str:
    if not value:
        return ""
    out = ""
    for txt, enc in decode_header(value):
        out += txt.decode(enc or "utf-8", "replace") if isinstance(txt, bytes) else txt
    return out


def _plain_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            disp = str(part.get("Content-Disposition", ""))
            if part.get_content_type() == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload:
                    return payload.decode(part.get_content_charset() or "utf-8", "replace")
        return ""
    payload = msg.get_payload(decode=True)
    return payload.decode(msg.get_content_charset() or "utf-8", "replace") if payload else ""


def parsed_from_message(raw_bytes: bytes) -> ParsedEmail:
    msg = email.message_from_bytes(raw_bytes)
    subject = _decode(msg.get("Subject", ""))
    try:
        dt = parsedate_to_datetime(msg.get("Date"))
        email_date = dt.isoformat() if dt else ""
    except Exception:
        email_date = ""
    body = _plain_body(msg)
    msg_id = (msg.get("Message-ID") or "").strip() or \
        "imap_" + hashlib.sha1(raw_bytes[:400]).hexdigest()[:10]
    return make_parsed(subject, body, email_date, msg_id)


def _fetch_batch(M, ids: list[bytes], spec: str, chunk: int = 200) -> dict[int, bytes]:
    """Fetch `spec` for many messages in ONE round trip per chunk.

    Per-message fetching is latency-bound, not bandwidth-bound: 545 sequential
    round trips to Gmail cost minutes even when each payload is a few hundred
    bytes. IMAP lets us ask for a whole set at once, which collapses that to a
    handful of round trips.

    imaplib returns an interleaved list — a (prefix, payload) tuple per message,
    each followed by a b')'. The sequence number is the first token of the prefix.
    """
    out: dict[int, bytes] = {}
    for start in range(0, len(ids), chunk):
        part = b",".join(ids[start:start + chunk]).decode()
        typ, data = M.fetch(part, spec)
        if typ != "OK" or not data:
            continue
        for item in data:
            if not isinstance(item, tuple) or len(item) < 2:
                continue
            try:
                seq = int(item[0].split()[0])
            except (ValueError, IndexError):
                continue
            out[seq] = item[1]
    return out


def _cheap_msg_id(M, i, message_id: str) -> str:
    """The msg_id WITHOUT downloading the message. Matches parsed_from_message
    exactly: the Message-ID header if present, else a hash of the first 400 bytes
    (which we fetch as a partial body, a few hundred bytes instead of the lot)."""
    if message_id:
        return message_id
    typ, d = M.fetch(i, "(BODY.PEEK[]<0.400>)")
    if not (d and d[0]):
        return ""
    return "imap_" + hashlib.sha1(d[0][1]).hexdigest()[:10]


def from_imap(mailbox: str = "INBOX", criteria: str = "ALL",
              limit: int | None = None,
              skip_ids: set[str] | None = None) -> list[ParsedEmail]:
    """Pull tagged messages. `skip_ids` are msg_ids already ingested — they are
    identified from headers alone and never downloaded, which is what makes an
    incremental refresh take seconds instead of half an hour."""
    host = os.environ.get("INGENII_IMAP_HOST", "imap.gmail.com")
    user = os.environ.get("INGENII_IMAP_USER")
    password = os.environ.get("INGENII_IMAP_PASS")
    if not user or not password:
        raise SystemExit("Set INGENII_IMAP_USER and INGENII_IMAP_PASS "
                         "(a Gmail app password) before running --imap.")
    skip_ids = skip_ids or set()
    M = imaplib.IMAP4_SSL(host)
    M.login(user, password)
    M.select(mailbox)
    try:
        typ, data = M.search(None, criteria)
        ids = data[0].split()
        if limit:
            ids = ids[-int(limit):]
        out, skipped, already = [], [], 0
        total = len(ids)
        print(f"  {total} message(s) in {mailbox}", flush=True)

        # --- pass 1: every subject + message-id, batched -------------------
        heads = _fetch_batch(M, ids, "(BODY.PEEK[HEADER.FIELDS (SUBJECT MESSAGE-ID)])")
        tagged: list[tuple[bytes, int, str, str]] = []      # (imap_id, seq, subject, mid)
        for i in ids:
            seq = int(i)
            blob = heads.get(seq)
            if not blob:
                continue
            head = email.message_from_bytes(blob)
            subject = _decode(head.get("Subject", ""))
            if not is_tagged(subject):
                skipped.append(subject)
                continue
            tagged.append((i, seq, subject, (head.get("Message-ID") or "").strip()))

        # --- pass 2: hash-derived ids for messages with no Message-ID ------
        need_hash = [i for i, _, _, mid in tagged if not mid]
        heads400 = _fetch_batch(M, need_hash, "(BODY.PEEK[]<0.400>)") if need_hash else {}

        # --- pass 3: full download, ONLY for messages we don't already have -
        wanted = []
        for i, seq, subject, mid in tagged:
            if skip_ids:
                the_id = mid or ("imap_" + hashlib.sha1(heads400[seq]).hexdigest()[:10]
                                 if seq in heads400 else "")
                if the_id and the_id in skip_ids:
                    already += 1
                    continue
            wanted.append((i, subject))
        if wanted:
            print(f"  downloading {len(wanted)} new message(s)", flush=True)
        bodies = _fetch_batch(M, [i for i, _ in wanted], "(RFC822)", chunk=50)
        for i, subject in wanted:
            raw = bodies.get(int(i))
            if raw:
                out.append(parsed_from_message(raw))
                print(f"    new: {subject[:60]}", flush=True)

        if skipped:
            print(f"  skipped {len(skipped)} untagged message(s):")
            for s in skipped:
                print(f"    - {s[:70]}")
        if already:
            print(f"  {already} already in the store — not downloaded")
        return out
    finally:
        try:
            M.close()
        finally:
            M.logout()
