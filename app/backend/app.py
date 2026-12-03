"""
Mare Ingenii — backend API (FastAPI over the Qdrant store).

Endpoints the live viewer uses:
  GET    /layout          -> {cards:[...x/y/z...], edges:[...]}   (positions from
                             payload; edges = kNN over stored vectors)
  PATCH  /cards/{id}       -> {title?, summary?}  edit, persisted to Qdrant
  DELETE /cards/{id}       -> remove the card
  GET    /                 -> serves ingenii.html in LIVE mode (fetches the API)
  GET    /health           -> ok

Run locally:  uvicorn backend.app:app --reload    (from the project folder)
"""

from __future__ import annotations

import os
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from backend import jobs
from backend.store import Store

app = FastAPI(title="Mare Ingenii")
_store: Store | None = None


def store() -> Store:
    global _store
    if _store is None:
        _store = Store()
        _store.ensure()
    return _store


def _region(card: dict) -> str:
    hp = card.get("home_path") or ""
    if hp:
        return hp.split("/", 1)[0]
    t = card.get("touches") or []
    return (t[0].split("/", 1)[0]) if t else "unplaced"


def compute_layout(points: list[dict], k: int = 4) -> dict:
    cards, vecs = [], []
    for p in points:
        pl = p["payload"]
        cards.append({"id": pl["id"], "title": pl.get("title", ""),
                      "region": _region(pl), "placement": pl.get("placement", ""),
                      "status": pl.get("status", "blue"),
                      "x": pl.get("x", 0.0), "y": pl.get("y", 0.0), "z": pl.get("z", 0.0),
                      # content for the panel
                      "summary": pl.get("summary", ""), "body_text": pl.get("body_text", ""),
                      "used": bool(pl.get("used")), "edited_at": pl.get("edited_at", ""),
                      "title_original": pl.get("title_original", ""),
                      "entities": pl.get("entities", []),
                      "entity_paths": pl.get("entity_paths", []), "urls": pl.get("urls", []),
                      "home_path": pl.get("home_path", ""), "touches": pl.get("touches", []),
                      "kind": pl.get("kind", ""), "date": pl.get("date", ""),
                      "date_precision": pl.get("date_precision", "day"),
                      "pinned_origin": pl.get("pinned_origin", False)})
        vecs.append(p["vector"])
    edges = []
    if len(vecs) > 1:
        X = np.array(vecs, dtype=float)
        n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1.0
        S = (X / n) @ (X / n).T
        np.fill_diagonal(S, -1.0)
        regions = [c["region"] for c in cards]
        seen = set()
        kk = min(k, len(cards) - 1)
        for i in range(len(cards)):
            for j in np.argsort(-S[i])[:kk]:
                a, b = sorted((i, int(j)))
                if a == b or (a, b) in seen:
                    continue
                seen.add((a, b))
                edges.append({"a": cards[a]["id"], "b": cards[b]["id"],
                              "weight": round(float(S[i][j]), 3),
                              "cross_region": regions[a] != regions[b]})
    return {"cards": cards, "edges": edges}


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/layout")
def layout():
    return JSONResponse(compute_layout(store().all_points(with_vectors=True)))


class Resolve(BaseModel):
    """You fixed a flagged card by hand: pasted the content, corrected the link."""
    body_text: str | None = None
    urls: list[str] | None = None


class Patch(BaseModel):
    title: str | None = None
    summary: str | None = None
    used: bool | None = None


@app.patch("/cards/{card_id}")
def patch(card_id: str, body: Patch):
    card = store().patch_card(card_id, body.model_dump())
    if not card:
        raise HTTPException(404, "card not found")
    return card


@app.post("/cards/{card_id}/resolve")
def resolve(card_id: str, body: Resolve):
    """Close the loop on a flagged card.

    Editing title/summary alone can never clear red/orange/purple: those come
    from `fetch_status` and `placement`, not from the prose. This takes the text
    YOU supplied, marks the content as present, re-derives entities and a region
    from it, and re-embeds. The card keeps its position — you found it there.
    """
    from backend.repair import resolve_card
    card = resolve_card(store(), card_id,
                        body_text=body.body_text, urls=body.urls)
    if not card:
        raise HTTPException(404, "no such card")
    # `region` is derived at serve time by compute_layout, not stored — without
    # it here the UI keeps showing the card's OLD region after a successful fix.
    return {**card, "region": _region(card)}


@app.delete("/cards/{card_id}")
def delete(card_id: str):
    if not store().delete_card(card_id):
        raise HTTPException(404, "card not found")
    return {"deleted": card_id}


# ---- background jobs -------------------------------------------------------
# Refresh takes minutes and Re-Fit a couple more, so neither can be a plain
# request. Start returns a job id; the UI polls /jobs/{id} for state + log lines.

@app.post("/refresh")
def start_refresh():
    from backend.refresh import run_refresh
    return jobs.start("refresh", run_refresh)


@app.post("/refit")
def start_refit():
    from backend.refit import refit
    return jobs.start("refit", refit)


@app.post("/repair")
def start_repair():
    from backend.repair import run_repair
    return jobs.start("repair", run_repair)


@app.post("/re-extract")
def start_re_extract():
    """Long: fetches and re-extracts every card that never had its source."""
    import sys
    from backend import re_extract as rx

    def run():
        argv = sys.argv
        sys.argv = ["re_extract"]
        try:
            rx.main()
        finally:
            sys.argv = argv
    return jobs.start("re-extract", run)


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    return job or {"error": "unknown job"}


@app.get("/jobs")
def job_current():
    return jobs.current() or {"state": "idle"}


@app.get("/", response_class=HTMLResponse)
def viewer():
    # serve the viewer template in LIVE mode (it fetches /layout and writes edits)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(here, "viewer_template.html")
    if not os.path.exists(path):
        return HTMLResponse("<h1>viewer_template.html not found</h1>", status_code=404)
    html = open(path, encoding="utf-8").read()
    # inject live-mode flag instead of baked data
    html = html.replace("/*__DATA__*/", "window.INGENII_API = '';")
    return HTMLResponse(html)
