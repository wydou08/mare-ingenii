#!/usr/bin/env python3
"""
Mare Ingenii — repair pass.

    python3 -m backend.repair --dry-run
    python3 -m backend.repair                 # all three steps
    python3 -m backend.repair --status-only   # step 1 only, no model at all
    python3 -m backend.repair --place-only    # step 3 only

Two jobs, both on cards ALREADY in the store. Neither re-reads any email and
neither touches your edits.

1. RESTATUS (no model, no network beyond Qdrant)
   Every card was classified when `red` meant "anything wrong". The colours now
   say what to DO — red: the fetch failed; orange: unfetchable by nature;
   purple: no region; yellow: you marked it used. Stored statuses are stale until
   something recomputes them, so the "needs you" chip currently shows one colour
   for three different problems. Payload-only write, nothing re-embedded.

2. RE-PLACE (model, only for genuinely new labels)
   Re-extraction produces NEW entities but does not assign regions — placement
   belongs to the taxonomy stage, not the extractor. So a rebuilt card can end up
   with no home_path at all, and the map shows it as unplaced. This assigns any
   label missing from taxonomy.json into the approved regions, then re-runs
   placement for every card that needs it. Payload-only: the vectors were already
   rewritten with the new entities during re-extraction.

3. ORPHAN RESCUE (model)
   Orphans carry entities=['unclassified'] — the extractor declined to label
   them, so `_paths_for_card` produced no path and they fell into the holding
   bay. Placement comes from entities, so no amount of editing the text in the UI
   re-places them. This asks the model for a region from title + your own words,
   choosing ONLY from the approved regions in regions.json.

   A rescued card is re-embedded (its entities changed, so its meaning did) and
   placed near its new neighbours. Existing cards never move.
"""

from __future__ import annotations

import argparse
import json
import os

import config  # noqa: F401  (loads .env)

from backend.store import Store, card_text, derive_status_dict

REGIONS_PATH = os.environ.get("INGENII_REGIONS", "regions.json")

SYSTEM_RESCUE = """You place a single idea into one region of a fixed taxonomy.

You are given the region list, the idea's title, and the person's own words.
Choose the ONE region that best fits what the idea is ABOUT.

- The region name MUST be copied exactly from the list. Never invent one.
- Also return 1-4 short lowercase entity labels describing the idea's content.
- If the text is genuinely too empty to judge, return {"region": null}.

OUTPUT: a single JSON object and NOTHING else:
{"region": "<name>", "entities": ["<label>", ...]}"""


def load_regions() -> list[dict]:
    if not os.path.exists(REGIONS_PATH):
        raise SystemExit(f"{REGIONS_PATH} not found — copy regions.example.json to regions.json first.")
    return json.load(open(REGIONS_PATH, encoding="utf-8"))["regions"]


def restatus(store: Store, dry_run: bool = False) -> int:
    points = store.all_points(with_vectors=False)
    print(f"  {len(points)} card(s) in the store")
    changed = []
    for p in points:
        pl = p["payload"]
        want = derive_status_dict(pl)
        if want != pl.get("status"):
            changed.append((pl.get("id"), pl.get("status"), want, pl.get("title", "")))

    from collections import Counter
    moves = Counter(f"{old} -> {new}" for _, old, new, _ in changed)
    for move, n in moves.most_common():
        print(f"    {n:>4}  {move}")
    print(f"  {len(changed)} card(s) need a new status")
    if dry_run or not changed:
        return len(changed)
    for n, (cid, _, want, _) in enumerate(changed, 1):
        store.set_payload_fields(cid, {"status": want})
        if n % 100 == 0:
            print(f"    {n}/{len(changed)}", flush=True)
    print(f"  restatused {len(changed)} card(s) — nothing re-embedded")
    return len(changed)


def rescue_orphans(store: Store, dry_run: bool = False) -> int:
    from taxonomy import slug, _chat, _json_object

    regions = load_regions()
    valid = {r["name"] for r in regions}
    block = "\n".join(f'- {r["name"]}: {r["scope"]}' for r in regions)

    points = store.all_points(with_vectors=False)
    orphans = [p["payload"] for p in points
               if p["payload"].get("placement") == "orphan"
               and not p["payload"].get("pinned_origin")]
    print(f"  {len(orphans)} orphan(s)")
    if dry_run:
        for pl in orphans[:15]:
            print(f"    {pl.get('title','')[:60]}")
        if len(orphans) > 15:
            print(f"    ... and {len(orphans)-15} more")
        print("\nDRY RUN — nothing written.")
        return 0

    rescued = 0
    for n, pl in enumerate(orphans, 1):
        text = (pl.get("body_text") or pl.get("summary") or "").strip()[:1200]
        user = (f"Approved regions:\n{block}\n\n"
                f"Title: {pl.get('title_original') or pl.get('title','')}\n"
                f"Their words:\n{text or '(none)'}\n\nReturn the JSON object now.")
        try:
            got = _json_object(_chat(
                [{"role": "system", "content": SYSTEM_RESCUE},
                 {"role": "user", "content": user}], max_tokens=300))
        except Exception as exc:                                  # noqa: BLE001
            print(f"  [{n}/{len(orphans)}] failed — {type(exc).__name__}", flush=True)
            continue

        region = slug(str(got.get("region") or ""))
        if region not in valid:
            print(f"  [{n}/{len(orphans)}] no region — stays in the holding bay: "
                  f"{pl.get('title','')[:44]}", flush=True)
            continue

        ents = [slug(e) for e in (got.get("entities") or []) if slug(e)][:4] or [region]
        pl.update({"entities": ents, "home_path": region, "touches": [],
                   "placement": "homed", "holding_bay": False})
        pl["status"] = derive_status_dict(pl)
        # entities changed, so the card MEANS something different now — re-embed
        # and re-place it near its new neighbours. Nothing else moves.
        vec = store.embed(card_text(pl))
        from backend.refresh import place_in_existing_space
        pl["x"], pl["y"], pl["z"] = place_in_existing_space(store, vec)
        store.upsert_cards([pl])
        rescued += 1
        print(f"  [{n}/{len(orphans)}] -> {region:<22} {pl.get('title','')[:40]}", flush=True)

    print(f"\nrescued {rescued} of {len(orphans)} orphan(s)")
    return rescued


def replace_cards(store: Store, dry_run: bool = False) -> int:
    """Give every card a region again after re-extraction rewrote its entities."""
    from collections import Counter
    from taxonomy import assign_labels, place_card, _paths_for_card

    tax_path = "taxonomy.json"
    tax = json.load(open(tax_path, encoding="utf-8"))
    label_map = tax["label_map"]

    points = store.all_points(with_vectors=False)
    cards = [p["payload"] for p in points if not p["payload"].get("pinned_origin")]

    needs = [c for c in cards
             if not c.get("home_path") and not c.get("touches")
             or any(e not in label_map for e in (c.get("entities") or [])
                    if e and e != "unclassified")]
    print(f"  {len(needs)} card(s) need placing")
    unknown = Counter(e for c in needs for e in (c.get("entities") or [])
                      if e and e != "unclassified" and e not in label_map)
    print(f"  {len(unknown)} label(s) not in the taxonomy")
    if dry_run:
        for lbl, n in unknown.most_common(15):
            print(f"    {n:>3}  {lbl}")
        print("\nDRY RUN — nothing written.")
        return 0

    if unknown:
        assigned = assign_labels(unknown, load_regions())
        good = {k: v for k, v in assigned.items() if not v.startswith("misc/")}
        if len(assigned) - len(good):
            print(f"  {len(assigned)-len(good)} label(s) unassigned — not saved, will retry")
        label_map.update(good)
        tax["label_map"] = label_map
        json.dump(tax, open(tax_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)

    placed = 0
    for n, c in enumerate(needs, 1):
        got = place_card(_paths_for_card(c, label_map))
        c.update(got)
        if got["placement"] == "orphan":
            c["holding_bay"] = True
        fields = {"home_path": got.get("home_path"), "touches": got.get("touches", []),
                  "entity_paths": got.get("entity_paths", []),
                  "placement": got["placement"], "holding_bay": bool(c.get("holding_bay"))}
        fields["status"] = derive_status_dict({**c, **fields})
        store.set_payload_fields(c["id"], fields)
        placed += 1
        if n % 100 == 0:
            print(f"    {n}/{len(needs)}", flush=True)

    from collections import Counter as C2
    dist = C2(c.get("placement") for c in needs)
    print(f"  placed {placed}: " + " · ".join(f"{v} {k}" for k, v in dist.most_common()))
    return placed


def resolve_card(store: Store, card_id: str, body_text: str | None = None,
                 urls: list | None = None) -> dict | None:
    """Per-card version of the rescue, for a card YOU just fixed by hand.

    Why this has to exist: red/orange/purple come from `fetch_status` and
    `placement`. Editing the title or summary touches neither, so a flagged card
    could never be cleared from the UI — you would paste the article in and watch
    it stay purple forever. This marks the content as present (because you
    supplied it), re-derives entities and a region from the text, re-embeds, and
    keeps the card exactly where it is.
    """
    from taxonomy import slug, _chat, _json_object

    card = store.get_card(card_id)
    if not card:
        return None
    if body_text is not None:
        card["body_text"] = body_text
    if urls is not None:
        card["urls"] = [u for u in urls if u.strip()]

    text = (card.get("body_text") or "").strip()
    if len(text) >= 80:
        card["fetch_status"] = "body"          # you supplied it; nothing to fetch
    elif not card.get("urls"):
        card["fetch_status"] = "title_only"

    regions = load_regions()
    valid = {r["name"] for r in regions}
    block = "\n".join(f'- {r["name"]}: {r["scope"]}' for r in regions)
    user = (f"Approved regions:\n{block}\n\n"
            f"Title: {card.get('title_original') or card.get('title','')}\n"
            f"Their words:\n{text[:1500] or '(none)'}\n\nReturn the JSON object now.")
    try:
        got = _json_object(_chat([{"role": "system", "content": SYSTEM_RESCUE},
                                  {"role": "user", "content": user}], max_tokens=300))
    except Exception:                                          # noqa: BLE001
        got = {}

    region = slug(str(got.get("region") or ""))
    if region in valid:
        ents = [slug(e) for e in (got.get("entities") or []) if slug(e)][:4] or [region]
        card.update({"entities": ents, "home_path": region, "touches": [],
                     "entity_paths": [region], "placement": "homed",
                     "holding_bay": False})
    card["status"] = derive_status_dict(card)
    store.upsert_cards([card])                 # re-embeds; x/y/z already on the card
    return card


def run_repair(dry_run: bool = False, status_only: bool = False,
               place_only: bool = False) -> dict:
    store = Store()
    n_status = n_place = n_rescue = 0
    if not place_only:
        print("— restatus —")
        n_status = restatus(store, dry_run)
    if not status_only:
        print("\n— re-place —")
        n_place = replace_cards(store, dry_run)
    if not (status_only or place_only):
        print("\n— orphan rescue —")
        n_rescue = rescue_orphans(store, dry_run)
    print(f"\ndone: {n_status} restatused, {n_place} placed, {n_rescue} rescued")
    return {"restatused": n_status, "placed": n_place, "rescued": n_rescue}


def main():
    ap = argparse.ArgumentParser(description="Recompute statuses and rescue orphans")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-only", action="store_true",
                    help="recompute statuses only — no model calls at all")
    ap.add_argument("--place-only", action="store_true",
                    help="re-place cards only (after a re-extraction)")
    a = ap.parse_args()
    run_repair(dry_run=a.dry_run, status_only=a.status_only, place_only=a.place_only)


if __name__ == "__main__":
    main()
