#!/usr/bin/env python3
"""
Mare Ingenii — incremental refresh.

    python3 -m backend.refresh --dry-run     # what WOULD be ingested
    python3 -m backend.refresh               # ingest it for real

Fetches the inbox, skips every message already in Qdrant, extracts cards from
what's left, assigns them into the APPROVED regions, places them inside the
EXISTING space, and upserts. Nothing already in the store moves.

This is the "Refresh" half of the design:

  REFRESH (this file)  new cards are positioned relative to their nearest
                       existing neighbours. Existing coordinates are untouched,
                       so the map you have learned to navigate stays put.

  RE-FIT (backend.refit)  re-runs UMAP over the whole corpus. Better global
                       structure, but every card moves. Deliberate, not automatic.

Dedup memory lives in the STORE (`known_msg_ids`), not in a local checkpoint, so
it survives --fresh, machine moves, and anything else that clears local files.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from datetime import datetime

import config  # noqa: F401  (loads .env)

from backend.store import Store, card_text
from extract import extract_cards
from taxonomy import assign_labels, place_card, _paths_for_card

REGIONS_PATH = os.environ.get("INGENII_REGIONS", "regions.json")
TAXONOMY_PATH = "taxonomy.json"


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

def load_regions() -> list[dict]:
    if not os.path.exists(REGIONS_PATH):
        raise SystemExit(f"{REGIONS_PATH} not found — copy regions.example.json to regions.json first.")
    return json.load(open(REGIONS_PATH, encoding="utf-8"))["regions"]


def load_label_map() -> dict:
    if not os.path.exists(TAXONOMY_PATH):          # first run: start empty, labels are added as cards arrive
        json.dump({"label_map": {}}, open(TAXONOMY_PATH, "w", encoding="utf-8"))
    return json.load(open(TAXONOMY_PATH, encoding="utf-8"))["label_map"]


def place_in_existing_space(store: Store, vector: list[float],
                            k: int = 6) -> tuple[float, float, float]:
    """Position a new card at the similarity-weighted centroid of its nearest
    existing neighbours, with a small jitter so co-located cards don't stack.
    Existing cards never move."""
    near = store.neighbours(vector, k=k)
    pts = [(n["score"], n["payload"]) for n in near
           if all(a in n["payload"] for a in ("x", "y", "z"))]
    if not pts:
        return (0.0, 0.0, 0.0)
    total = sum(max(s, 0.0) for s, _ in pts) or 1.0
    x = sum(max(s, 0.0) * p["x"] for s, p in pts) / total
    y = sum(max(s, 0.0) * p["y"] for s, p in pts) / total
    z = sum(max(s, 0.0) * p["z"] for s, p in pts) / total
    j = lambda: random.uniform(-1.5, 1.5)          # noqa: E731
    return (round(x + j(), 3), round(y + j(), 3), round(z + j(), 3))


def run_refresh(dry_run: bool = False, mailbox: str = "INBOX",
                limit: int | None = None) -> dict:
    """The Refresh, callable. `main()` is the CLI wrapper; the /refresh endpoint
    calls this directly so the HTTP path and the terminal path stay identical."""
    a = argparse.Namespace(dry_run=dry_run, mailbox=mailbox, limit=limit)

    if not a.dry_run:
        preflight()

    store = Store()
    known = store.known_msg_ids()
    print(f"  store knows {len(known)} source message(s)")

    source = os.environ.get("INGENII_SOURCE", "imap").lower()
    if source == "json":
        # No mailbox: read a JSON file of ideas (see examples/ideas.example.json).
        # Entries are identified by title + date, so re-running only adds new ones.
        from ingest.json_source import from_json
        path = os.environ.get("INGENII_JSON_PATH", "ideas.json")
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found — set INGENII_JSON_PATH, or copy examples/ideas.example.json there.")
        incoming = from_json(path)
        if a.limit:
            incoming = incoming[:a.limit]
    else:
        from ingest.imap_source import from_imap
        # skip_ids means known messages are identified from headers and never
        # downloaded — a refresh costs seconds, not the half hour a full pull takes.
        incoming = from_imap(mailbox=a.mailbox, limit=a.limit, skip_ids=known)
    fresh = [pe for pe in incoming if pe.msg_id not in known]
    print(f"  {len(fresh)} NEW entr{'y' if len(fresh) == 1 else 'ies'} from {source}")

    if not fresh:
        print("nothing new — store is up to date.")
        return {"new_messages": 0, "cards": 0}

    for pe in fresh:
        print(f"    + {pe.subject[:70]}")
    if a.dry_run:
        print("\nDRY RUN — nothing extracted, nothing written.")
        return {"new_messages": len(fresh), "cards": 0, "dry_run": True}

    # ---- extract ----------------------------------------------------------
    now = datetime.now().isoformat()
    cards: list[dict] = []
    for n, pe in enumerate(fresh, 1):
        got = [c.to_dict() for c in extract_cards(pe, now)]
        cards.extend(got)
        print(f"  [{n}/{len(fresh)}] +{len(got)} card(s) | {pe.subject[:45]}", flush=True)

    # ---- assign into the APPROVED regions ---------------------------------
    label_map = load_label_map()
    new_labels = Counter(e for c in cards for e in c.get("entities", [])
                         if e and e != "unclassified" and e not in label_map)
    if new_labels:
        print(f"  {len(new_labels)} label(s) not in the taxonomy — assigning")
        assigned = assign_labels(new_labels, load_regions())
        # A label that only reached `misc/` came from the safety net, not from a
        # real decision. Persisting it would poison the taxonomy: the label would
        # look "known" forever and never be retried.
        good = {k: v for k, v in assigned.items() if not v.startswith("misc/")}
        dropped = len(assigned) - len(good)
        if dropped:
            print(f"  {dropped} label(s) unassigned (misc) — not saved, will retry next time")
        label_map.update(good)
        if good:
            tax = json.load(open(TAXONOMY_PATH, encoding="utf-8"))
            tax["label_map"] = label_map
            json.dump(tax, open(TAXONOMY_PATH, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)

    for c in cards:
        c.update(place_card(_paths_for_card(c, label_map)))

    # ---- embed, place, upsert --------------------------------------------
    for c in cards:
        vec = store.embed(card_text(c))
        c["x"], c["y"], c["z"] = place_in_existing_space(store, vec)
    store.upsert_cards(cards)

    homed = sum(1 for c in cards if c["placement"] == "homed")
    bridge = sum(1 for c in cards if c["placement"] == "bridge")
    orphan = sum(1 for c in cards if c["placement"] == "orphan")
    print(f"\nadded {len(cards)} card(s) from {len(fresh)} email(s) — "
          f"{homed} homed · {bridge} bridge · {orphan} orphan")
    print("existing cards were not moved. Use Re-Fit to reconsider the ensemble.")
    return {"new_messages": len(fresh), "cards": len(cards),
            "homed": homed, "bridge": bridge, "orphan": orphan}


def main():
    ap = argparse.ArgumentParser(description="Ingest only new email into the store")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be ingested, change nothing")
    ap.add_argument("--mailbox", default="INBOX")
    ap.add_argument("--limit", type=int, help="cap messages fetched (testing)")
    a = ap.parse_args()
    run_refresh(dry_run=a.dry_run, mailbox=a.mailbox, limit=a.limit)


if __name__ == "__main__":
    main()
