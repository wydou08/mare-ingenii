#!/usr/bin/env python3
"""
Mare Ingenii — ideas -> inbox (one-time backfill of pre-email ideas).

Reads your ideas JSON and appends each idea as a real email into your Gmail inbox,
so it joins the ONE source (the inbox) that ingestion reads. Each idea's original
date is preserved via an `origdate:` line in the body (handles fuzzy dates too).

    { "title": "Idea: Book Idea",
      "origDate": "2023-04-22 12:47:37",
      "contents": "..." }
  -> Subject: Idea: Book Idea
     Body:    origdate: 2023-04-22 12:47:37
              <contents>

DEFAULT IS DRY-RUN: it prints what it would send and connects to nothing. Review
the output, then re-run with --send to actually append. Run once.

Credentials (env):
    INGENII_IMAP_USER   your gmail address
    INGENII_IMAP_PASS   a Gmail APP PASSWORD (2FA on + IMAP enabled)
    INGENII_IMAP_HOST   default imap.gmail.com

    python3 ideas_to_inbox.py my_ideas.json            # dry run (safe)
    python3 ideas_to_inbox.py my_ideas.json --send     # actually append
"""

from __future__ import annotations
import config  # noqa: F401  (loads .env)
import argparse
import imaplib
import json
import os
import ssl
import sys
import time
from email.message import EmailMessage
from email.utils import formatdate


def build_message(idea: dict, user: str) -> tuple[EmailMessage, str, str]:
    subject = (idea.get("title") or "").strip()
    origdate = (idea.get("origDate") or idea.get("origdate") or "").strip()
    contents = idea.get("contents") or ""
    body = (f"origdate: {origdate}\n\n" if origdate else "") + contents

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = user
    msg["Date"] = formatdate(localtime=True)   # = ingested_at; NOT the idea's date
    msg.set_content(body, cte="quoted-printable")
    return msg, subject, origdate


def main():
    ap = argparse.ArgumentParser(description="Append ideas JSON into the Gmail inbox")
    ap.add_argument("json_file", help="path to your ideas JSON")
    ap.add_argument("--send", action="store_true",
                    help="actually append to the inbox (default: dry run, sends nothing)")
    a = ap.parse_args()

    ideas = json.load(open(a.json_file, encoding="utf-8"))
    if isinstance(ideas, dict):
        ideas = [ideas]

    user = os.environ.get("INGENII_IMAP_USER")
    no_date = [i for i in ideas if not (i.get("origDate") or i.get("origdate"))]

    if not a.send:
        print(f"\nDRY RUN — {len(ideas)} ideas, nothing will be sent.\n")
        for n, idea in enumerate(ideas, 1):
            _, subject, origdate = build_message(idea, user or "you@example.com")
            preview = (idea.get("contents") or "").strip().replace("\n", " ")[:60]
            print(f"{n:4}. [{origdate or 'NO DATE':19}] {subject[:44]:44} | {preview}")
        if no_date:
            print(f"\n⚠  {len(no_date)} idea(s) have NO origDate — they'd be dated 'today'. "
                  "Fix those in the JSON first if it matters.")
        print("\nLooks right? Re-run with --send to append for real (once).\n")
        return

    # --- real send ---
    password = os.environ.get("INGENII_IMAP_PASS")
    host = os.environ.get("INGENII_IMAP_HOST", "imap.gmail.com")
    if not user or not password:
        sys.exit("Set INGENII_IMAP_USER and INGENII_IMAP_PASS (app password) first.")

    M = imaplib.IMAP4_SSL(host, ssl_context=ssl.create_default_context())
    M.login(user, password)
    try:
        ok = 0
        for n, idea in enumerate(ideas, 1):
            msg, subject, _ = build_message(idea, user)
            M.append("INBOX", "", imaplib.Time2Internaldate(time.time()), msg.as_bytes())
            ok += 1
            print(f"{n:4}/{len(ideas)}  appended: {subject[:60]}")
        print(f"\nDone — {ok} ideas appended to the inbox. This was the one-time run.\n")
    finally:
        M.logout()


if __name__ == "__main__":
    main()
