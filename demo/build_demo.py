#!/usr/bin/env python3
"""
Build the static demo (docs/index.html) from the fictional ideas in demo_ideas.py.

The real app embeds cards with a language model and an embedding model. The demo
has neither, so it stands in with TF-IDF vectors plus a region signal, then uses the
same UMAP projection and k-nearest-neighbour edges the app uses. Good enough to
show the map; not how real placement works.

    pip install umap-learn scikit-learn
    python3 demo/build_demo.py
"""
import json
import os
import sys
from urllib.parse import quote

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import umap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from demo_ideas import IDEAS, STATUS_OVERRIDES  # noqa: E402

SCALE, KNN, REGION_PULL = 62.0, 4, 1.1


def main():
    regions = sorted({i[0] for i in IDEAS})
    texts = [f"{t} {s} {' '.join(e)} {' '.join(e)}" for _, _, _, t, s, e, _ in IDEAS]
    tf = normalize(TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(texts).toarray())
    # region signal: a card leans toward its home region and, more weakly, the one it touches
    reg = np.zeros((len(IDEAS), len(regions)))
    for k, (r, *_rest, touch) in enumerate(IDEAS):
        reg[k, regions.index(r)] = 1.0
        if touch:
            reg[k, regions.index(touch)] = 0.45
    feats = np.hstack([tf, REGION_PULL * normalize(reg)])

    # Regions sit evenly on a sphere; each card lands near its region's centre, pulled part of
    # the way toward the region it also touches (a "bridge"), then spread a little. Within a
    # region, UMAP on the text vectors decides who sits next to whom.
    n = len(regions)
    gold = np.pi * (3 - np.sqrt(5))
    centres = {}
    for i, r in enumerate(regions):
        yv = 1 - 2 * (i + 0.5) / n
        rad = np.sqrt(1 - yv * yv)
        centres[r] = SCALE * np.array([np.cos(gold * i) * rad, yv * 0.75, np.sin(gold * i) * rad])
    local = umap.UMAP(n_components=3, n_neighbors=8, min_dist=0.5, metric="cosine",
                      random_state=7).fit_transform(tf)
    local = (local - local.mean(0)) / local.std(0)
    rng = np.random.default_rng(7)
    xyz = np.zeros((len(IDEAS), 3))
    for k, (r, *_rest, touch) in enumerate(IDEAS):
        c = centres[r] if not touch else centres[r] + 0.32 * (centres[touch] - centres[r])
        xyz[k] = c + 7.0 * local[k] * 0.6 + rng.normal(0, 5.5, 3)
    xyz = xyz - np.median(xyz, axis=0)                       # centre on the median, like the app

    cards = [{"id": "card_000000000000", "title": "Manufactured serendipity", "region": "meta",
              "placement": "homed", "status": "blue", "x": 0, "y": 0, "z": 0, "pinned_origin": True,
              "kind": "idea", "date": "2020-01-01", "date_precision": "year",
              "summary": "The point of the map: keep the weak, weird links between distant ideas, because "
                         "a card bridging two far-apart regions is where new ideas come from.",
              "entities": ["serendipity"], "entity_paths": ["meta"], "home_path": "meta", "touches": []}]
    for k, (r, kind, date, title, summary, ents, touch) in enumerate(IDEAS):
        x, y, z = (round(float(v), 3) for v in xyz[k])
        c = {"id": f"card_demo_{k:03d}", "title": title, "region": r,
             "placement": "bridge" if touch else "homed",
             "status": STATUS_OVERRIDES.get(title, "blue"), "x": x, "y": y, "z": z,
             "kind": kind, "date": f"{date}-01", "date_precision": "month",
             "summary": summary, "entities": ents,
             "entity_paths": [r] + ([touch] if touch else []), "home_path": r,
             "touches": [touch] if touch else []}
        if kind == "article":
            c["urls"] = ["https://en.wikipedia.org/wiki/Special:Search?search=" + quote(ents[0])]
        else:
            c["body_text"] = summary
        cards.append(c)

    # edges: k nearest neighbours by content similarity; cross-region ones are wormholes
    f = normalize(np.hstack([tf, 0.5 * normalize(reg)]))   # weaker region pull for edges, so wormholes survive
    sim = f @ f.T
    np.fill_diagonal(sim, -1)
    edges, seen = [], set()
    for a in range(len(IDEAS)):
        for b in np.argsort(-sim[a])[:KNN]:
            key = tuple(sorted((a, int(b))))
            if key in seen or sim[a, b] <= 0.02:
                continue
            seen.add(key)
            edges.append({"a": f"card_demo_{key[0]:03d}", "b": f"card_demo_{key[1]:03d}",
                          "w": round(float(sim[a, b]), 3),
                          "cross_region": IDEAS[key[0]][0] != IDEAS[key[1]][0]})

    template = open(os.path.join(ROOT, "app", "viewer_template.html"), encoding="utf-8").read()
    data = "window.INGENII_DATA = " + json.dumps({"cards": cards, "edges": edges}, ensure_ascii=False) + ";"
    html = template.replace("/*__DATA__*/", data).replace("<title>Mare Ingenii</title>", "<title>Mare Ingenii · demo</title>")
    html = html.replace('<div class="sub">the sea of cleverness</div>',
                        '<div class="sub">the sea of cleverness · demo</div>')
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    open(os.path.join(ROOT, "docs", "index.html"), "w", encoding="utf-8").write(html)

    # the same ideas as an import file, so the real app can be tried with no mailbox
    ideas = [{"title": f"{'Article' if kind == 'article' else 'Idea'}: {title}", "origDate": f"{date}-01",
              "contents": summary + ("\n" + "https://en.wikipedia.org/wiki/Special:Search?search=" + quote(ents[0])
                                     if kind == "article" else "")}
             for _, kind, date, title, summary, ents, _ in IDEAS]
    os.makedirs(os.path.join(ROOT, "examples"), exist_ok=True)
    json.dump(ideas, open(os.path.join(ROOT, "examples", "ideas.example.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    worm = sum(e["cross_region"] for e in edges)
    print(f"demo: {len(cards)} cards, {len(edges)} edges ({worm} wormholes) -> docs/index.html")


if __name__ == "__main__":
    main()
