"""
Mare Ingenii — taxonomy-discovery pass.

Turns the flat, sprawling per-card entities (the ~60 fine labels the extractor
coins) into a navigable, shallow, canonical TREE, then places every card onto it.

Two things happen here, and they map exactly to what we designed:

1) CONSOLIDATE (earned vs invented granularity).
   The extractor over-labels — one card unilaterally coining "planetary science"
   + "space exploration" + "engineering". A map where every idea invents its own
   region has no regions. So we build a `label_map`: every fine label -> a
   canonical `entity_path` like "science/space" or "ai". Synonyms merge
   ("artificial intelligence", "ai", "machine learning" -> "ai"); meaningful
   distinctions survive as sub-entities. Paths are slash-delimited and N-LAYER
   ready — deepening later just appends a segment, no schema change.

2) PLACE (home / bridge / orphan — multiplicity preserved).
   Each card maps its fine entities onto canonical paths, then gets placed:
     - homed  : a clear primary region (home_path) + cross-region `touches`
                (the tendrils = serendipity edges the UI draws across the map)
     - bridge : genuinely balanced across ≥2 regions -> no home, floats between
                them, every anchor is a touch
     - orphan : nothing confidently placeable -> the holding bay

MOCK vs LLMSTER: the mock uses an explicit hand-written consolidation map so you
can SEE the shape offline today; llmster mode has the model PROPOSE the map from
your actual label list (which is how it stays emergent as your data grows).

Human-in-the-loop: the proposed tree is written to taxonomy.json for you to
approve / merge / rename before it's authoritative. Re-running the pass on more
cards re-proposes — favouring stability — which is how regions later split into
sub-entities once they've earned the density.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.strip().lower()).strip("-")


# ---------------------------------------------------------------------------
# MOCK consolidation map: fine label -> canonical entity_path.
# This is the hand-specified stand-in for what the LLM proposes in llmster mode.
# A path with no "/" lives at a region root; "region/leaf" is a sub-entity.
# Anything absent here -> "misc" (a provenance/noise label); a card whose every
# label is misc/unclassified becomes an orphan.
# ---------------------------------------------------------------------------
MOCK_LABEL_MAP = {
    # ai
    "artificial intelligence": "ai", "ai": "ai", "machine learning": "ai",
    "research": "ai", "ai agents": "ai/agents", "news aggregation": "ai/agents",
    "data scraping": "ai/agents", "retrieval augmented generation": "ai/rag",
    "video generation": "ai/generative", "presentations": "ai/presentation",
    "speech recognition": "ai/speech",
    # fabrication
    "3d printing": "fabrication/3d-printing", "materials science": "fabrication/materials",
    "manufacturing": "fabrication/manufacturing", "construction": "fabrication/construction",
    "crafts": "fabrication/crafts", "design": "fabrication/design",
    "conceptual design": "fabrication/design",
    # hardware
    "diy hardware": "hardware/diy", "electronics": "hardware/electronics",
    "hardware modification": "hardware/mods", "human-computer interaction": "hardware/interfaces",
    "iot": "hardware/iot", "nfc": "hardware/iot", "mobile automation": "hardware/automation",
    # software / infra
    "developer tools": "software/dev-tools", "command line": "software/dev-tools",
    "system monitoring": "software/dev-tools", "docker": "software/self-hosting",
    "streaming": "software/self-hosting", "open source": "software/open-source",
    "software": "software", "maps": "software/maps", "networking": "software/networking",
    "vpn": "software/networking", "home security": "software/home-automation",
    "home automation": "software/home-automation",
    # science
    "space exploration": "science/space", "planetary science": "science/space",
    "engineering": "science/engineering", "biotechnology": "science/biotech",
    "lighting": "science/biotech", "sustainability": "science/sustainability",
    "mathematics": "science/mathematics",
    # finance
    "quantitative finance": "finance/markets", "behavioral analytics": "finance/markets",
    "market prediction": "finance/markets", "markets": "finance/markets",
    # culture
    "philosophy": "culture/philosophy", "psychology": "culture/philosophy",
    "quotes": "culture/philosophy", "food": "culture/food",
    "cooking techniques": "culture/food", "pastry": "culture/food",
    "housing": "culture/society", "history": "culture/society",
    "social class": "culture/society", "architecture": "culture/society",
    "music": "culture/music", "events": "culture/music",
    # meta
    "ingenii": "meta/ingenii", "creativity": "meta/ingenii",
    # mock-extractor label variants (its vocabulary is coarser than the model's)
    "space": "science/space", "biology": "science/biotech",
    "self-hosting": "software/self-hosting", "dev tools": "software/dev-tools",
    "presentation": "ai/presentation",
    # "spanish innovation" deliberately absent -> becomes misc (a provenance tag)
}


def gather_entities(cards: list[dict]) -> Counter:
    c = Counter()
    for card in cards:
        for e in card.get("entities", []):
            if e and e != "unclassified":
                c[e] += 1
    return c


# ---------------------------------------------------------------------------
# proposing the label_map
# ---------------------------------------------------------------------------
def propose_label_map_mock(entity_counts: Counter) -> dict:
    """Offline: use the hand-written map; unknown labels -> misc/<slug>."""
    label_map = {}
    for label in entity_counts:
        label_map[label] = MOCK_LABEL_MAP.get(label, f"misc/{slug(label)}")
    return label_map


# ---------------------------------------------------------------------------
# LLMSTER consolidation, in TWO passes.
#
# Why two. Asking one call to emit ~600 label->path mappings means an ~8k-token
# generation, and long generations mode-collapse: the model reasons carefully for
# the first hundred labels and then dumps the entire tail into whichever bucket
# it used last. That is exactly what happened on the first real run — 384 of 591
# labels landed in "science", including "acting", "amapiano" and "advertising",
# while every creative idea fell into "misc" and orphaned.
#
# PASS A proposes only the REGION SET. It sees every label (input is cheap) but
# emits a few hundred tokens, so there is no tail to collapse. Regions are
# written to regions.json for you to edit before anything is assigned.
#
# PASS B assigns labels into that FIXED region set in small batches. Each batch
# emits ~700 tokens — short enough to stay careful — and global consistency is
# preserved because every batch is choosing from the same approved regions.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_REGIONS = """You are the taxonomy architect for Mare Ingenii, one
person's personal idea-space. You will see every fine-grained entity label in
their collection, with card counts.

Propose the TOP-LEVEL REGIONS of their map. Nothing else.

This collection is NOT a technology archive. It mixes saved articles with the
person's own inventions, creative projects, jokes, home and family ideas,
business concepts and cultural interests. Regions must cover ALL of it. If you
only produce technology regions, everything human in the collection becomes
unclassifiable, which is a total failure of the task.

RULES:
- Produce 8 to 14 regions. Lowercase, slug-style, single word or hyphenated.
- Every region needs a one-line scope description.
- Regions must PARTITION the whole label list. Before answering, scan the list
  for labels about: making and fabrication, creative and performing arts, home
  and living, people and society, health and body, business and money, food,
  games and play. If such labels exist, they need regions of their own.
- Do NOT create a general "science" or "technology" region. Those attract
  everything and destroy the map. Be specific instead.
- Do NOT create "misc", "other", "general" or any catch-all.
- Prefer a region that will hold 20-80 labels. A region holding 300 is wrong.

OUTPUT: a single JSON object and NOTHING else:
{"regions": [{"name": "<slug>", "scope": "<one line>"}, ...]}"""


SYSTEM_PROMPT_ASSIGN = """You assign entity labels to regions of a fixed
taxonomy. The region list is authoritative: you may NOT invent a new region.

For each label you are given, return its canonical path:
- "<region>" for a plain fit, or "<region>/<sub>" when a meaningful sub-entity is
  warranted. Maximum two levels. Lowercase, slug-style.
- The region part MUST be copied exactly from the approved region list.
- Choose the region by what the label is ABOUT, not by which words look similar.
- Assign EVERY label given. Never skip one.
- Only if a label is pure provenance or meaningless noise, map it to "misc".
  Use "misc" sparingly — a label that fits any region is not misc.

OUTPUT: a single JSON object and NOTHING else:
{"label_map": {"<label>": "<path>", ...}}"""


def _chat(messages: list[dict], max_tokens: int) -> str:
    """One call to llmster. Returns the assistant text with any <think> stripped."""
    import requests
    endpoint = os.environ.get("INGENII_LLM_ENDPOINT", "http://localhost:1234/v1")
    model = os.environ.get("INGENII_MODEL", "model_x")
    payload = {
        "model": model,
        "messages": messages,
        "temperature": float(os.environ.get("INGENII_TEMP", "0.2")),
        "max_tokens": max_tokens,
        "ttl": int(os.environ.get("INGENII_TTL", "600")),
    }
    if os.environ.get("INGENII_NO_THINK") == "1":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    r = requests.post(f"{endpoint}/chat/completions", json=payload,
                      timeout=int(os.environ.get("INGENII_TIMEOUT", "600")))
    r.raise_for_status()
    text = r.json()["choices"][0]["message"].get("content") or ""
    return re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", text,
                  flags=re.DOTALL | re.IGNORECASE)


def _json_object(text: str) -> dict:
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        raise ValueError("no JSON object in model output")
    return json.loads(text[s:e + 1])


def propose_regions(entity_counts: Counter) -> list[dict]:
    """PASS A — the region set. Short output, so no mode collapse."""
    listing = "\n".join(f"- {lbl} ({n})" for lbl, n in entity_counts.most_common())
    text = _chat(
        [{"role": "system", "content": SYSTEM_PROMPT_REGIONS},
         {"role": "user", "content": f"All labels ({len(entity_counts)}):\n{listing}"
                                     "\n\nReturn the JSON object now."}],
        max_tokens=int(os.environ.get("INGENII_MAXTOK_REGIONS", "1200")),
    )
    regions = _json_object(text).get("regions", [])
    out = []
    for r in regions:
        name = slug(r.get("name", "")) if isinstance(r, dict) else slug(str(r))
        if not name or name in {"misc", "other", "general"}:
            continue
        out.append({"name": name,
                    "scope": (r.get("scope", "") if isinstance(r, dict) else "")})
    if not out:
        raise ValueError("model proposed no usable regions")
    return out


def assign_labels(entity_counts: Counter, regions: list[dict],
                  batch_size: int = 50) -> dict:
    """PASS B — assign every label into the fixed region set, in small batches."""
    valid = {r["name"] for r in regions}
    region_block = "\n".join(f'- {r["name"]}: {r["scope"]}' for r in regions)
    labels = [lbl for lbl, _ in entity_counts.most_common()]
    label_map: dict[str, str] = {}

    batches = [labels[i:i + batch_size] for i in range(0, len(labels), batch_size)]
    for n, batch in enumerate(batches, 1):
        listing = "\n".join(f"- {lbl}" for lbl in batch)
        user = (f"Approved regions:\n{region_block}\n\n"
                f"Assign these {len(batch)} labels:\n{listing}\n\n"
                "Return the JSON object now.")
        got: dict = {}
        for attempt in (1, 2):
            try:
                text = _chat([{"role": "system", "content": SYSTEM_PROMPT_ASSIGN},
                              {"role": "user", "content": user}],
                             max_tokens=int(os.environ.get("INGENII_MAXTOK", "2000")))
                got = _json_object(text).get("label_map", {})
                break
            except Exception as exc:                      # noqa: BLE001
                print(f"  [batch {n}: attempt {attempt} failed — {type(exc).__name__}]",
                      flush=True)
        kept = 0
        for lbl in batch:
            path = got.get(lbl)
            if not isinstance(path, str) or not path.strip():
                continue
            parts = [slug(p) for p in path.split("/") if slug(p)][:2]
            if not parts or parts[0] not in valid:        # invented region -> drop
                continue
            label_map[lbl] = "/".join(parts)
            kept += 1
        print(f"  [batch {n}/{len(batches)}] {kept}/{len(batch)} assigned "
              f"({len(label_map)} total)", flush=True)

    for lbl in entity_counts:                             # safety net
        label_map.setdefault(lbl, f"misc/{slug(lbl)}")
    return label_map


def propose_label_map_llmster(entity_counts: Counter) -> dict:
    """Two-pass consolidation. regions.json is written after pass A and REUSED on
    later runs — edit it to rename/merge regions, or delete it to re-propose."""
    path = os.environ.get("INGENII_REGIONS", "regions.json")
    if os.path.exists(path):
        regions = json.load(open(path, encoding="utf-8"))["regions"]
        print(f"  using {len(regions)} approved regions from {path}")
    else:
        print("  pass A: proposing regions ...", flush=True)
        regions = propose_regions(entity_counts)
        json.dump({"regions": regions}, open(path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print(f"  proposed {len(regions)} regions -> {path}")
        for r in regions:
            print(f"      {r['name']:<20} {r['scope'][:60]}")
    print(f"  pass B: assigning {len(entity_counts)} labels ...", flush=True)
    return assign_labels(entity_counts, regions)


# ---------------------------------------------------------------------------
# placing a card onto the tree
# ---------------------------------------------------------------------------
def _paths_for_card(card: dict, label_map: dict) -> list[str]:
    """Canonical paths for a card's entities, excluding misc/unclassified, with
    duplicates kept (they signal emphasis toward a region)."""
    out = []
    for e in card.get("entities", []):
        if not e or e == "unclassified":
            continue
        p = label_map.get(e, f"misc/{slug(e)}")
        if not p.startswith("misc/"):
            out.append(p)
    return out


def _top(path: str) -> str:
    return path.split("/", 1)[0]


def place_card(paths: list[str]) -> dict:
    """Decide placement + home_path + touches from a card's canonical paths.
      homed  : a primary region + cross-region paths kept as `touches` (tendrils)
      bridge : genuinely balanced across 3+ regions -> no home, floats between
      orphan : no placeable paths -> holding bay
    Homing NEVER drops an edge: a homed card's cross-region paths stay as touches,
    so the wormholes are still drawn. Bridges are reserved for truly balanced cards.
    """
    uniq = list(dict.fromkeys(paths))          # dedup, order-preserving
    if not uniq:
        return {"placement": "orphan", "home_path": "", "touches": [], "entity_paths": []}

    by_top = defaultdict(list)
    for p in paths:                             # use full list (dupes vote)
        by_top[_top(p)].append(p)
    counts = {t: len(v) for t, v in by_top.items()}
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    # BRIDGE only when the card genuinely spans 3+ regions with no dominant one
    # (all top regions equally weighted). A 2-way split is NOT a bridge — it homes
    # in the primary region and reaches to the other as a tendril.
    n_regions = len(ordered)
    all_tied = ordered[0][1] == ordered[-1][1]
    if n_regions >= 3 and all_tied:
        anchors = [sorted(set(by_top[t]), key=lambda p: (-p.count("/"), p))[0]
                   for t, _ in ordered]
        return {"placement": "bridge", "home_path": "",
                "touches": anchors, "entity_paths": uniq}

    # HOMED: dominant region by count; ties broken by first appearance in the
    # card's entity order (the extractor lists the most salient entity first).
    first_region_order = {}
    for p in paths:
        first_region_order.setdefault(_top(p), len(first_region_order))
    dominant = sorted(ordered, key=lambda kv: (-kv[1], first_region_order[kv[0]]))[0][0]
    cand = Counter(by_top[dominant])
    home = sorted(cand.items(),
                  key=lambda kv: (-kv[1], -kv[0].count("/"), kv[0]))[0][0]
    touches = [p for p in uniq if _top(p) != dominant]
    return {"placement": "homed", "home_path": home,
            "touches": touches, "entity_paths": uniq}


def remap_cards(cards: list[dict], label_map: dict) -> list[dict]:
    out = []
    for card in cards:
        if card.get("pinned_origin"):
            # card #0 is the fixed origin — never bridged, never misc'd.
            placed = {"placement": "homed", "home_path": "meta/ingenii",
                      "touches": [], "entity_paths": ["meta/ingenii"]}
        else:
            placed = place_card(_paths_for_card(card, label_map))
        merged = dict(card)
        merged.update(placed)
        if placed["placement"] == "orphan":
            merged["holding_bay"] = True
        out.append(merged)
    return out


def build_tree(label_map: dict) -> dict:
    """region -> sorted list of full paths under it (for display/approval)."""
    tree = defaultdict(set)
    for path in label_map.values():
        tree[_top(path)].add(path)
    return {r: sorted(ps) for r, ps in sorted(tree.items())}


def build_taxonomy(cards: list[dict], mode: str = "mock"):
    counts = gather_entities(cards)
    if mode == "llmster":
        label_map = propose_label_map_llmster(counts)
    else:
        label_map = propose_label_map_mock(counts)
    mapped = remap_cards(cards, label_map)
    tree = build_tree(label_map)
    canonical_paths = sorted({p for p in label_map.values()})
    taxonomy = {"tree": tree, "label_map": label_map,
                "canonical_paths": canonical_paths}
    return taxonomy, mapped
