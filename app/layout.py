"""
Mare Ingenii — stage 3: layout (positions + edges).

Turns placed cards into what the 3D UI consumes:
  - a 3D coordinate per card, so related cards sit near each other
  - edges between cards, with the CROSS-REGION ones flagged — those are the
    serendipity wormholes (a line between two cards that live in different regions)

Positions come from a vector per card, reduced to 3D:
  - mock  : an offline feature vector (entity_paths multi-hot + title/summary token
            hashing) -> PCA to 3D. Zero model, meaningful clustering. Needs numpy.
  - ollama: real embeddings (mxbai) -> UMAP if installed, else PCA. (hook below)

Card #0 is translated to the exact origin (0,0,0) after projection — the fixed
landmark you always fly home to.

Edges are k nearest neighbours in vector space (semantic proximity). An edge whose
two cards have DIFFERENT home regions is a cross-region wormhole (highlighted).

Output: layout.json  { cards:[{id,title,region,placement,status,x,y,z}],
                       edges:[{a,b,weight,cross_region}] }
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

K_NEIGHBOURS = int(os.environ.get("INGENII_KNN", "4"))
HASH_DIM = 256          # token-hashing dimensions for the mock vector


def _top(path: str) -> str:
    return (path or "").split("/", 1)[0]


def card_region(card: dict) -> str:
    """The card's home region (top level), or first anchor for a bridge."""
    if card.get("home_path"):
        return _top(card["home_path"])
    if card.get("touches"):
        return _top(card["touches"][0])
    return "unplaced"


# ---------------------------------------------------------------------------
# vectors
# ---------------------------------------------------------------------------
def _hash_tokens(text: str, dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=float)
    for tok in text.lower().split():
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        v[h % dim] += 1.0
    return v


def mock_vectors(cards: list[dict]) -> np.ndarray:
    """Offline feature vectors: entity_paths (strong signal) + token hashing."""
    all_paths = sorted({p for c in cards for p in c.get("entity_paths", [])})
    idx = {p: i for i, p in enumerate(all_paths)}
    rows = []
    for c in cards:
        path_vec = np.zeros(len(all_paths), dtype=float)
        for p in c.get("entity_paths", []):
            path_vec[idx[p]] = 1.0
        # weight paths heavily (topic identity) over loose token overlap
        tok_vec = _hash_tokens(f"{c.get('title','')} {c.get('summary','')}", HASH_DIM)
        rows.append(np.concatenate([path_vec * 3.0, tok_vec]))
    return np.vstack(rows)


def ollama_vectors(cards: list[dict]) -> np.ndarray:
    """Real embeddings via ollama mxbai on the compact card. (hook)"""
    import requests
    base = os.environ.get("INGENII_OLLAMA", "http://localhost:11434")
    model = os.environ.get("INGENII_EMBED_MODEL", "mxbai-embed-large")
    out = []
    for c in cards:
        text = f"{c.get('title','')}. {c.get('summary','')}. {' '.join(c.get('entities',[]))}"
        r = requests.post(f"{base}/api/embeddings", json={"model": model, "prompt": text}, timeout=60)
        r.raise_for_status()
        out.append(r.json()["embedding"])
    return np.array(out, dtype=float)


# ---------------------------------------------------------------------------
# projection to 3D
# ---------------------------------------------------------------------------
def _pca3(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    # SVD-based PCA (numpy only) — stable for our tiny N
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = min(3, Vt.shape[0])
    coords = Xc @ Vt[:comps].T
    if coords.shape[1] < 3:                       # pad if <3 components
        coords = np.hstack([coords, np.zeros((coords.shape[0], 3 - coords.shape[1]))])
    return coords


def project_3d(X: np.ndarray) -> np.ndarray:
    """UMAP if available (better neighbourhoods), else PCA."""
    try:
        import umap                                # optional
        return umap.UMAP(n_components=3, n_neighbors=min(8, len(X) - 1),
                         random_state=42).fit_transform(X)
    except Exception:
        return _pca3(X)


def _normalise(coords: np.ndarray, scale: float | None = None) -> np.ndarray:
    """Spread the cloud across `scale` units per axis, centred on its own MASS.

    Scaling to the bounding box puts the box's corner-to-corner midpoint at the
    origin, which is not where the cards actually are: UMAP clouds are lopsided,
    so a few outliers drag the box one way and the bulk of the corpus sits off to
    one side. Card #0 is pinned at (0,0,0), so it ended up at the edge of the
    cloud rather than in the middle of it.

    Centring on the MEDIAN puts the origin where the mass is, and the median
    (not the mean) so a handful of far-flung cards cannot pull it around.

    INGENII_SCALE sets the spread. Relative positions never change.
    """
    if scale is None:
        scale = float(os.environ.get("INGENII_SCALE", "100"))
    span = np.ptp(coords, axis=0)
    span[span == 0] = 1.0
    unit = (coords - coords.min(axis=0)) / span          # 0..1 per axis
    return (unit - np.median(unit, axis=0)) * scale


# ---------------------------------------------------------------------------
# edges: kNN, cross-region flagged
# ---------------------------------------------------------------------------
def knn_edges(X: np.ndarray, cards: list[dict], k: int) -> list[dict]:
    # cosine similarity
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    S = (X / norm) @ (X / norm).T
    np.fill_diagonal(S, -1.0)
    edges, seen = [], set()
    regions = [card_region(c) for c in cards]
    for i in range(len(cards)):
        for j in np.argsort(-S[i])[:k]:
            a, b = sorted((i, int(j)))
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            edges.append({"a": cards[a]["id"], "b": cards[b]["id"],
                          "weight": round(float(S[i][j]), 3),
                          "cross_region": regions[a] != regions[b]})
    return edges


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def build_layout(cards: list[dict], mode: str = "mock") -> dict:
    X = ollama_vectors(cards) if mode == "ollama" else mock_vectors(cards)
    coords = _normalise(project_3d(X))

    # pin card #0 to the exact origin: translate everything by its position
    for i, c in enumerate(cards):
        if c.get("pinned_origin"):
            coords = coords - coords[i]
            break

    laid = []
    for c, (x, y, z) in zip(cards, coords):
        laid.append({"id": c["id"], "title": c.get("title", ""),
                     "region": card_region(c), "placement": c.get("placement", ""),
                     "status": c.get("status", "blue"),
                     "x": round(float(x), 2), "y": round(float(y), 2), "z": round(float(z), 2)})
    edges = knn_edges(X, cards, K_NEIGHBOURS)
    return {"cards": laid, "edges": edges}
