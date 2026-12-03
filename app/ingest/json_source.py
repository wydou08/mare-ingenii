"""
Mare Ingenii — ideas-JSON source.

Imports a file of ideas directly, no email needed. Expects a JSON array:

    { "title": "Idea: Board game about lighthouse keepers",
      "origDate": "2023-04-22",
      "contents": "Co-op game where each player keeps a light burning...\n" }

Used by `refresh` when INGENII_SOURCE=json (see examples/ideas.example.json).

`title` becomes the subject, `origDate` becomes the card's true origin date (via
the origdate mechanism), and `contents` becomes the body. No hand-formatting, no
quote-stripping — the JSON is read as-is.
"""

from __future__ import annotations

import hashlib
import json

from parse import ParsedEmail
from ingest.common import make_parsed


def from_json(path: str) -> list[ParsedEmail]:
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data, dict):
        data = [data]
    out = []
    for e in data:
        title = (e.get("title") or "").strip()
        contents = e.get("contents") or ""
        origdate = (e.get("origDate") or e.get("origdate") or "").strip()
        # prepend an origdate line so make_parsed handles it the same way as email
        body = (f"origdate: {origdate}\n" if origdate else "") + contents
        msg_id = "ideas_" + hashlib.sha1((title + "|" + origdate).encode("utf-8")).hexdigest()[:10]
        out.append(make_parsed(title, body, "", msg_id))
    return out
