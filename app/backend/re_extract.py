#!/usr/bin/env python3
"""
Mare Ingenii — re-extraction pass.

    python3 -m backend.re_extract --dry-run
    python3 -m backend.re_extract --limit 5      # try a handful first
    python3 -m backend.re_extract                # the whole backlog

WHAT THIS IS FOR
----------------
Most article cards were summarised from a SUBJECT LINE ALONE, because
`fetch_source()` was a stub returning None. That is where guesswork like "likely
due to its interface" came from. Now that the fetcher is real, those cards can be
rebuilt from the actual source text.

Targets cards whose `fetch_status` is `pending` (a URL that was never fetched) or
`failed` (a fetch that was attempted and lost). `title_only` cards have no URL and
`unfetchable` ones can't be read, so both are skipped — nothing to fetch.

TWO THINGS THIS GETS RIGHT
--------------------------
1. YOUR EDITS ARE NEVER OVERWRITTEN. Any card carrying `edited_at` was rewritten
   by you in the UI. The whole email is skipped — re-extracting one card of an
   email while keeping another would leave a half-rebuilt message.

2. OLD CARDS ARE DELETED FIRST. Card ids are `msg_id` + index, so if an email
   yielded 3 cards before and yields 2 now, the third would survive forever as an
   orphaned point that no longer corresponds to anything. Delete-then-write.

`used` and `title_original` are carried across, since neither comes from the model.
This never re-reads your mailbox: it rebuilds ParsedEmail from what is already
stored, then fetches the URL.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime

import config  # noqa: F401  (loads .env)

from backend.store import Store, card_text, derive_status_dict
from parse import ParsedEmail

TARGET_STATUSES = {"pending", "failed"}


def preflight() -> None:
    """Fail loudly BEFORE touching the store.

    Three silent failures are possible otherwise:

    * INGENII_MODE unset defaults to `mock`, and extract_cards falls back to
      offline heuristics — junk cards indistinguishable from real ones once written.
    * llmster down: taxonomy assignment fails and new labels land in `misc/`.
    * llmster UP BUT NO MODEL LOADED. `GET /v1/models` lists what is DOWNLOADED,
      not what is resident, so it answers 200 and the old check passed — then
      every completion 400s and the whole run silently falls back to mock. The
      only honest test is to ask the model to produce one token.
    """
    import requests
    mode = os.environ.get("INGENII_MODE", "mock")
    if mode == "mock":
        raise SystemExit(
            "refusing to run in mock mode — cards would be offline junk.\n"
            "  set INGENII_MODE=llmster in app/.env")

    endpoint = os.environ.get("INGENII_LLM_ENDPOINT", "http://localhost:1234/v1")
    model = os.environ.get("INGENII_MODEL", "model_x")
    try:
        r = requests.post(f"{endpoint}/chat/completions", timeout=60, json={
            "model": model, "max_tokens": 1,
            "messages": [{"role": "user", "content": "ok"}]})
    except Exception as exc:                                    # noqa: BLE001
        raise SystemExit(f"model endpoint unreachable at {endpoint} "
                         f"({type(exc).__name__}). Start llmster, then re-run.")
    if r.status_code != 200:
        raise SystemExit(
            f"the model did not answer ({r.status_code}: {r.text[:120]}).\n"
            f"  Load '{model}' in LM Studio — a listed model is not a loaded one.")

    ollama = os.environ.get("INGENII_OLLAMA", "http://localhost:11434")
    try:
        requests.get(f"{ollama}/api/tags", timeout=10).raise_for_status()
    except Exception as exc:                                    # noqa: BLE001
        raise SystemExit(f"ollama unreachable at {ollama} ({type(exc).__name__}) — "
                         "embeddings would fail.")

def rebuild_parsed(cards: list[dict]) -> ParsedEmail:
    """Reconstruct the source email from stored payloads. Every field the
    extractor needs was kept on the card, so the mailbox is not touched."""
    first = cards[0]
    title = first.get("title_original", "") or ""
    kind_raw = first.get("kind_raw", "") or ""
    # keep the trailing colon when there is no title — "Ideas:" is a real,
    # meaningful subject (a multi-block email), and "Ideas" would not re-split.
    subject = f"{kind_raw}: {title}".rstrip() if kind_raw else title
    body = max((c.get("body_text", "") or "" for c in cards), key=len)
    urls: list[str] = []
    for c in cards:
        for u in c.get("urls", []) or []:
            if u not in urls:
                urls.append(u)
    return ParsedEmail(
        msg_id=first.get("msg_id", ""), subject=subject, kind_raw=kind_raw,
        title=title, body=body, urls=urls,
        email_date=first.get("ingested_at", ""),
        origdate_raw=first.get("date_raw", "") or "",
    )


def main():
    ap = argparse.ArgumentParser(description="Re-extract cards that never had their source")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, help="only process N emails (testing)")
    a = ap.parse_args()

    if not a.dry_run:
        preflight()

    store = Store()
    points = store.all_points(with_vectors=False)
    by_msg: dict[str, list[dict]] = defaultdict(list)
    for p in points:
        pl = p["payload"]
        if pl.get("pinned_origin"):
            continue
        by_msg[pl.get("msg_id", "")].append(pl)

    todo, protected = [], []
    for msg_id, cards in by_msg.items():
        if not msg_id or not any(c.get("urls") for c in cards):
            continue
        if not any(c.get("fetch_status") in TARGET_STATUSES for c in cards):
            continue
        if any(c.get("edited_at") for c in cards):
            protected.append(cards[0].get("title", ""))
            continue
        todo.append((msg_id, cards))

    if a.limit:
        todo = todo[:a.limit]

    print(f"  {len(by_msg)} email(s) in the store")
    print(f"  {len(todo)} to re-extract · {len(protected)} skipped (you edited them)")
    for t in protected[:8]:
        print(f"    protected: {t[:60]}")

    if a.dry_run:
        for msg_id, cards in todo[:15]:
            st = cards[0].get("fetch_status")
            print(f"    [{st:<8}] {(cards[0].get('urls') or [''])[0][:64]}")
        if len(todo) > 15:
            print(f"    ... and {len(todo)-15} more")
        print("\nDRY RUN — nothing fetched, nothing written.")
        return

    from extract import extract_cards

    now = datetime.now().isoformat()
    rebuilt = failed = 0
    for n, (msg_id, old_cards) in enumerate(todo, 1):
        pe = rebuild_parsed(old_cards)
        try:
            new_cards = [c.to_dict() for c in extract_cards(pe, now)]
        except Exception as exc:                                  # noqa: BLE001
            print(f"  [{n}/{len(todo)}] extract failed ({type(exc).__name__}) — kept old: "
                  f"{pe.title[:40]}", flush=True)
            failed += 1
            continue
        if not new_cards:
            print(f"  [{n}/{len(todo)}] no cards produced — kept old: {pe.title[:40]}",
                  flush=True)
            failed += 1
            continue

        got = new_cards[0].get("fetch_status")
        if got not in ("fetched", "body"):
            # The fetch still did not work. Keep the existing card — replacing it
            # with an equally empty one gains nothing — but RECORD the failure on
            # it, so it turns red and shows up under "needs you" instead of
            # sitting there blue and looking merely un-tried.
            for c in old_cards:
                c["fetch_status"] = got
                store.set_payload_fields(c["id"], {
                    "fetch_status": got, "status": derive_status_dict(c)})
            print(f"  [{n}/{len(todo)}] {got} — kept old, flagged: {pe.title[:40]}",
                  flush=True)
            failed += 1
            continue

        # carry across what the model does not own
        keep_used = any(c.get("used") for c in old_cards)
        for c in new_cards:
            c["title_original"] = old_cards[0].get("title_original", "")
            c["used"] = keep_used
            c["x"] = old_cards[0].get("x", 0.0)
            c["y"] = old_cards[0].get("y", 0.0)
            c["z"] = old_cards[0].get("z", 0.0)
            c["status"] = derive_status_dict(c)

        for c in old_cards:                      # delete BEFORE writing
            store.delete_card(c["id"])
        store.upsert_cards(new_cards)
        rebuilt += 1
        chars = len(new_cards[0].get("summary", ""))
        print(f"  [{n}/{len(todo)}] {len(old_cards)}->{len(new_cards)} card(s), "
              f"summary {chars}c | {new_cards[0].get('title','')[:40]}", flush=True)

    print(f"\nrebuilt {rebuilt} email(s), {failed} could not be fetched (now flagged red)")
    print("entities changed, so positions are stale — run RE-FIT next.")


if __name__ == "__main__":
    main()
