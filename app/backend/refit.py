#!/usr/bin/env python3
"""
Mare Ingenii — Re-Fit.

    python3 -m backend.refit

Recomputes the 3D layout across the WHOLE corpus and writes the new coordinates
back to Qdrant. Every card may move; that is the point. Refresh keeps the map
stable, Re-Fit reconsiders the ensemble.

Cheap, because the vectors are already in the store: this reads them, runs the
same UMAP projection the original layout used, and writes only x/y/z back with
set_payload. Nothing is re-embedded and no model is called.

Run it after anything that changes the corpus in bulk — a big Refresh, or a
re-extraction pass once URL fetching lands.
"""

from __future__ import annotations

import numpy as np

import config  # noqa: F401  (loads .env)

from backend.store import Store
from layout import _normalise, project_3d


def refit() -> dict:
    store = Store()
    points = store.all_points(with_vectors=True)
    if not points:
        print("no cards in the store — nothing to fit.")
        return {"moved": 0}

    ids, vecs = [], []
    for p in points:
        vec = p.get("vector")
        cid = (p.get("payload") or {}).get("id")
        if cid and vec:
            ids.append(cid)
            vecs.append(vec)
    print(f"  {len(ids)} card(s) with vectors")

    print("  projecting to 3D ...", flush=True)
    coords = _normalise(project_3d(np.array(vecs, dtype=float)))

    print("  writing coordinates ...", flush=True)
    moved = 0
    for n, (cid, xyz) in enumerate(zip(ids, coords), 1):
        x, y, z = (round(float(v), 3) for v in xyz)
        if cid == "card_000000000000":          # card #0 stays pinned at origin
            x = y = z = 0.0
        store.set_payload_fields(cid, {"x": x, "y": y, "z": z})
        moved += 1
        if n % 100 == 0:
            print(f"    {n}/{len(ids)}", flush=True)

    print(f"\nre-fitted {moved} card(s). Card #0 pinned at (0, 0, 0).")
    return {"moved": moved}


if __name__ == "__main__":
    refit()
