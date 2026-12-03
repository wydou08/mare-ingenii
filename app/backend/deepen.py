#!/usr/bin/env python3
"""
Mare Ingenii — deepening (sub-entities).

    python3 -m backend.deepen --propose        # writes subentities.json for you to edit
    python3 -m backend.deepen --apply          # applies whatever the file now says
    python3 -m backend.deepen --relabel        # re-assign EVERY label (after editing regions.json)
    python3 -m backend.deepen --propose-regions  # re-propose the CONTINENTS from the store

Regions are the map's continents. Sub-entities are the countries: `software-and-
devops/self-hosting`, `home-and-living/kitchen-reno`. A card's path gains a second
segment; nothing else about it changes.

GRANULARITY IS EARNED — BUT ONLY FOR PROPOSALS
----------------------------------------------
The model is only ASKED to propose splits for regions that already hold enough
cards, and only for sub-entities that would hold enough labels. That threshold
exists so the model does not invent structure that the corpus has not grown into.

It does NOT constrain YOU. Anything you write into subentities.json by hand is
applied exactly as written, at any size. A `birdwatching` sub-entity holding 8 cards is
a perfectly good sub-entity if you want it — the threshold is a brake on the
model's imagination, not on yours.

THE FILE
--------
{
  "home-and-living": [
    {"name": "kitchen-reno",
     "labels": ["interior design", "cabinetry"],   # entity labels -> this sub
     "tags":   ["Kitchen Reno"]}                   # OR the email tag (kind_raw)
  ],
  "software-and-devops": [
    {"name": "self-hosting", "labels": ["docker", "proxmox", "nas"]}
  ]
}

`labels` match a card's entities. `tags` match the verbatim subject prefix
(`kind_raw`) — the way to give a PROJECT its own home, since "Kitchen Reno:" is
something you write, not something the extractor infers. A card matching by tag
is assigned regardless of what its entities say.

Delete a region's entry to leave it undivided. Rename freely: names are slugified.

PROCEDURE
---------
1. python3 -m backend.deepen --propose
2. edit subentities.json — rename, delete, merge, add your own
3. python3 -m backend.deepen --apply
4. python3 -m backend.refit          (paths changed, so the map should be redrawn)
5. reload the UI — sub-entities appear under their region in the filter drawer

Re-runnable at any time: --apply always recomputes every card's path from the
file as it currently stands, so removing a sub-entity un-deepens those cards.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import config  # noqa: F401  (loads .env)

from backend.store import Store, derive_status_dict

SUBS_PATH = os.environ.get("INGENII_SUBENTITIES", "subentities.json")
TAXONOMY_PATH = "taxonomy.json"
REGIONS_PATH = os.environ.get("INGENII_REGIONS", "regions.json")

# thresholds for what the MODEL may propose (never a limit on hand edits)
MIN_REGION_CARDS = int(os.environ.get("INGENII_DEEPEN_MIN_REGION", "60"))
MIN_SUB_LABELS = int(os.environ.get("INGENII_DEEPEN_MIN_SUB", "4"))

SYSTEM_DEEPEN = """You are dividing ONE region of a personal idea-map into
sub-entities. You get the region's name and scope, and the entity labels that
occur inside it with their card counts.

Propose 2 to 7 sub-entities that carve this region along its NATURAL seams.

RULES:
- Names lowercase, slug-style, one or two words hyphenated.
- Assign each label to at most one sub-entity. Leave a label out entirely if it
  does not clearly belong — unassigned labels simply stay at the region level,
  which is a perfectly good outcome.
- A sub-entity must be a real THEME, not a synonym of the region and not a
  restatement of one label.
- Do not propose a catch-all ("other", "misc", "general", "tools").
- If the region has no natural seams, return {"subs": []}. That is a valid and
  useful answer — do not invent structure to fill the shape.

OUTPUT: a single JSON object and NOTHING else:
{"subs": [{"name": "<slug>", "labels": ["<label>", ...]}, ...]}"""


def propose_regions_from_store(store: Store, apply_it: bool = False) -> list[dict]:
    """PASS A again, but reading the STORE instead of a stale cards.json.

    Deliberately NOT part of any other command. Regions are the map's continents
    and their names are yours — re-proposing reshuffles everything and throws
    those names away, which is exactly the sort of thing that should never happen
    as a side effect. It writes `regions.json.proposed` and stops; promoting it
    is a separate, manual act.

    Worth doing when the corpus has grown enough that the original 12 no longer
    describe it — not because it merely got bigger.
    """
    from taxonomy import propose_regions

    cards = [p["payload"] for p in store.all_points(with_vectors=False)
             if not p["payload"].get("pinned_origin")]
    counts = Counter(e for c in cards for e in c.get("entities", []) or []
                     if e and e != "unclassified")
    print(f"  {len(cards)} card(s), {len(counts)} distinct label(s)")

    current = load_json(REGIONS_PATH, {"regions": []})["regions"]
    print(f"  current regions ({len(current)}): "
          + ", ".join(r["name"] for r in current))
    print("\n  asking the model to re-propose from scratch ...", flush=True)

    regions = propose_regions(counts)
    out = REGIONS_PATH + ".proposed"
    json.dump({"regions": regions}, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    old = {r["name"] for r in current}
    new = {r["name"] for r in regions}
    print(f"\n  proposed {len(regions)} region(s) -> {out}\n")
    for r in regions:
        mark = "  " if r["name"] in old else "+ "
        print(f"    {mark}{r['name']:<24} {r['scope'][:52]}")
    for name in sorted(old - new):
        print(f"    - {name:<24} (would disappear)")

    print(f"""
NOTHING HAS CHANGED YET. {out} is a proposal.

To adopt it:
    mv {out} {REGIONS_PATH}
    python3 -m backend.deepen --relabel     # re-decide EVERY label
    python3 -m backend.refit

To keep what you have, delete the .proposed file. Renaming a region is often
better than accepting a whole new set: your names carry meaning the model has
no way to know.""")
    return regions


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    return json.load(open(path, encoding="utf-8"))


def region_of(card: dict) -> str:
    hp = card.get("home_path") or ""
    if hp:
        return hp.split("/", 1)[0]
    t = card.get("touches") or []
    return t[0].split("/", 1)[0] if t else "unplaced"


# ---------------------------------------------------------------------------
# propose
# ---------------------------------------------------------------------------

def propose(store: Store) -> dict:
    from taxonomy import slug, _chat, _json_object

    regions = {r["name"]: r.get("scope", "") for r in load_json(REGIONS_PATH)["regions"]}
    cards = [p["payload"] for p in store.all_points(with_vectors=False)
             if not p["payload"].get("pinned_origin")]

    per_region_labels: dict[str, Counter] = defaultdict(Counter)
    per_region_cards: Counter = Counter()
    for c in cards:
        reg = region_of(c)
        per_region_cards[reg] += 1
        for e in c.get("entities", []) or []:
            if e and e != "unclassified":
                per_region_labels[reg][e] += 1

    existing = load_json(SUBS_PATH, {}) or {}
    out: dict[str, list] = {k: v for k, v in existing.items()}   # keep hand edits

    for reg, n_cards in per_region_cards.most_common():
        if reg not in regions:
            continue
        if reg in existing:
            print(f"  {reg:<24} {n_cards:>4} cards — already in the file, left alone")
            continue
        if n_cards < MIN_REGION_CARDS:
            print(f"  {reg:<24} {n_cards:>4} cards — below {MIN_REGION_CARDS}, not split")
            continue

        labels = per_region_labels[reg]
        listing = "\n".join(f"- {l} ({n})" for l, n in labels.most_common(120))
        user = (f"Region: {reg}\nScope: {regions[reg]}\n"
                f"Cards in this region: {n_cards}\n\n"
                f"Labels inside it:\n{listing}\n\nReturn the JSON object now.")
        try:
            got = _json_object(_chat([{"role": "system", "content": SYSTEM_DEEPEN},
                                      {"role": "user", "content": user}], max_tokens=1600))
        except Exception as exc:                                  # noqa: BLE001
            print(f"  {reg:<24} proposal failed — {type(exc).__name__}")
            continue

        subs = []
        for sub in got.get("subs", []):
            name = slug(str(sub.get("name", "")))
            labs = [l for l in (sub.get("labels") or []) if l in labels]
            if not name or name in ("other", "misc", "general") or len(labs) < MIN_SUB_LABELS:
                continue
            subs.append({"name": name, "labels": labs})
        if subs:
            out[reg] = subs
            total = sum(len(s["labels"]) for s in subs)
            print(f"  {reg:<24} {n_cards:>4} cards -> {len(subs)} sub(s), {total} labels")
            for sslug in subs:
                print(f"        {sslug['name']:<20} {len(sslug['labels'])} labels")
        else:
            print(f"  {reg:<24} {n_cards:>4} cards — no natural seams proposed")

    json.dump(out, open(SUBS_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nwrote {SUBS_PATH} — edit it, then run --apply")
    return out


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------

def apply(store: Store, relabel: bool = False) -> int:
    """Recompute every card's paths from regions.json + subentities.json."""
    from taxonomy import slug, place_card, assign_labels

    subs = load_json(SUBS_PATH, {}) or {}
    tax = load_json(TAXONOMY_PATH, {"label_map": {}})
    label_map = tax["label_map"]
    regions = load_json(REGIONS_PATH)["regions"]
    valid = {r["name"] for r in regions}

    cards = [p["payload"] for p in store.all_points(with_vectors=False)
             if not p["payload"].get("pinned_origin")]

    if relabel:
        # regions.json changed, so every label must be re-decided against it
        counts = Counter(e for c in cards for e in c.get("entities", []) or []
                         if e and e != "unclassified")
        print(f"  re-assigning all {len(counts)} label(s) against {len(valid)} region(s)")
        assigned = assign_labels(counts, regions)
        label_map = {k: v for k, v in assigned.items() if not v.startswith("misc/")}
        tax["label_map"] = label_map
        json.dump(tax, open(TAXONOMY_PATH, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)

    # label -> "region/sub", and tag -> "region/sub"
    label_sub: dict[tuple[str, str], str] = {}
    tag_sub: dict[str, str] = {}
    for reg, entries in subs.items():
        reg = slug(reg)
        if reg not in valid:
            print(f"  ! '{reg}' is not a region in {REGIONS_PATH} — skipped")
            continue
        for e in entries or []:
            name = slug(str(e.get("name", "")))
            if not name:
                continue
            for l in e.get("labels") or []:
                label_sub[(reg, l)] = f"{reg}/{name}"
            for t in e.get("tags") or []:
                tag_sub[str(t).strip().lower()] = f"{reg}/{name}"

    print(f"  {len(label_sub)} label rule(s), {len(tag_sub)} tag rule(s)")

    changed = 0
    dist: Counter = Counter()
    updated_home: dict[str, str] = {}
    for c in cards:
        paths: list[str] = []
        for e in c.get("entities", []) or []:
            base = label_map.get(e)
            if not base:
                continue
            reg = base.split("/", 1)[0]
            if reg not in valid:
                continue
            paths.append(label_sub.get((reg, e), reg))

        # a PROJECT tag wins: "Kitchen Reno:" is something you wrote, not inferred
        deep = tag_sub.get(str(c.get("kind_raw", "")).strip().lower())
        if deep:
            paths = [deep] + [p for p in paths if p != deep]

        if not paths:
            continue
        placed = place_card(paths)
        fields = {"home_path": placed.get("home_path"),
                  "touches": placed.get("touches", []),
                  "entity_paths": placed.get("entity_paths", []),
                  "placement": placed["placement"],
                  "holding_bay": placed["placement"] == "orphan"}
        fields["status"] = derive_status_dict({**c, **fields})
        updated_home[c["id"]] = fields["home_path"] or ""
        if all(c.get(k) == v for k, v in fields.items()):
            dist[placed["placement"]] += 1
            continue
        store.set_payload_fields(c["id"], fields)
        changed += 1
        dist[placed["placement"]] += 1
        if changed % 200 == 0:
            print(f"    {changed} updated", flush=True)

    # count from the paths we just computed, not the stale payloads we read
    depth = Counter(len((updated_home.get(c["id"], c.get("home_path") or "")).split("/"))
                    for c in cards)
    print(f"\n  {changed} card(s) updated · " + " · ".join(f"{v} {k}" for k, v in dist.most_common()))
    print(f"  paths now: {depth.get(2,0)} with a sub-entity, {depth.get(1,0)} at region level")
    print("\npaths changed — run `python3 -m backend.refit` next, then reload the UI.")
    return changed


def main():
    ap = argparse.ArgumentParser(description="Propose and apply sub-entities")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--propose", action="store_true", help="ask the model, write subentities.json")
    g.add_argument("--apply", action="store_true", help="apply subentities.json to the store")
    g.add_argument("--relabel", action="store_true",
                   help="re-assign every label against regions.json, then apply")
    g.add_argument("--propose-regions", action="store_true",
                   help="re-propose the TOP-LEVEL regions from the store (writes a proposal only)")
    a = ap.parse_args()

    store = Store()
    if a.propose_regions:
        propose_regions_from_store(store)
    elif a.propose:
        propose(store)
    else:
        apply(store, relabel=a.relabel)


if __name__ == "__main__":
    main()
