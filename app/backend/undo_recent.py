#!/usr/bin/env python3
"""
Mare Ingenii — undo the cards a bad run just wrote.

    python3 -m backend.undo_recent --dry-run
    python3 -m backend.undo_recent --emails 7

Deletes the cards from the N most recently ingested EMAILS. Because dedup lives
in the store, deleting them makes those messages look new again — so the next
`refresh` re-ingests them properly. Nothing in your mailbox is touched.

Use it when a run produced junk: mock fallbacks because no model was loaded,
a half-finished pass, a mistaken import.

Groups by `msg_id` and works in email order, so an email that produced 3 cards
loses all 3 — never a partial email.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import config  # noqa: F401  (loads .env)

from backend.store import Store


def main():
    ap = argparse.ArgumentParser(description="Delete the most recently ingested cards")
    ap.add_argument("--emails", type=int, default=7,
                    help="how many recent source emails to remove (default 7)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    store = Store()
    cards = [p["payload"] for p in store.all_points(with_vectors=False)
             if not p["payload"].get("pinned_origin")]

    by_msg: dict[str, list] = defaultdict(list)
    for c in cards:
        if c.get("msg_id"):
            by_msg[c["msg_id"]].append(c)

    # newest email first, by the latest ingested_at among its cards
    order = sorted(by_msg.items(),
                   key=lambda kv: max((c.get("ingested_at") or "") for c in kv[1]),
                   reverse=True)[:a.emails]

    print(f"  {len(cards)} card(s) from {len(by_msg)} email(s)")
    print(f"  removing the {len(order)} most recent email(s):\n")
    doomed = []
    for msg_id, group in order:
        stamp = max((c.get("ingested_at") or "") for c in group)[:19]
        print(f"    {stamp}  {len(group)} card(s)  {group[0].get('title','')[:52]}")
        for c in group:
            edits = " [EDITED — will be lost]" if c.get("edited_at") else ""
            if edits:
                print(f"        ! {c.get('title','')[:52]}{edits}")
            doomed.append(c)

    print(f"\n  {len(doomed)} card(s) would be deleted")
    if a.dry_run:
        print("\nDRY RUN — nothing deleted.")
        return

    for c in doomed:
        store.delete_card(c["id"])
    print(f"\ndeleted {len(doomed)} card(s) from {len(order)} email(s).")
    print("those messages count as NEW again — run refresh (with a model loaded).")


if __name__ == "__main__":
    main()
