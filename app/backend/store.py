"""
Mare Ingenii — Qdrant store.

The living source of truth. Cards live as points in the `ingenii_cards`
collection: vector = embedding of title+summary+entities, payload = the whole
card (including x/y/z from the layout stage). Edit/delete write here directly —
this is what retires the `ingenii_edits.json` patch file.

Qdrant point ids must be int/UUID, so each card's string id (e.g. "card_ab12")
maps to a deterministic UUID (uuid5); the original id is kept in the payload.

The embedder is pluggable: real = ollama mxbai; tests inject a fake so the store
can be verified with an in-memory Qdrant and no model.
"""

from __future__ import annotations

import os
import uuid
from typing import Callable

from datetime import datetime

from qdrant_client import QdrantClient, models

from schema import Card, derive_status

COLLECTION = os.environ.get("INGENII_COLLECTION", "ingenii_cards")
EMBED_DIM = int(os.environ.get("INGENII_EMBED_DIM", "1024"))  # mxbai-embed-large
_NS = uuid.UUID("b4a1c10d-0000-4000-8000-000000000000")          # id namespace


def point_id(card_id: str) -> str:
    return str(uuid.uuid5(_NS, card_id))


def derive_status_dict(card: dict) -> str:
    """derive_status for a payload dict — one source of truth for the colours.

    `holding_bay` has TWO independent sources: the extractor sets it for low
    confidence (< 0.4) or an 'unclassified' label, and the taxonomy sets it for
    anything that ended up placement='orphan'. Those are not the same problem —
    a low-confidence card that the taxonomy still placed HAS a home, so calling
    it "no home yet" would be a lie. Once a card has been through the taxonomy,
    `placement` is the authoritative signal and we use it.
    """
    placement = card.get("placement")
    if placement and placement != "orphan":
        card = {**card, "holding_bay": False}      # it was placed; it has a home
    stub = Card(msg_id=card.get("msg_id", ""), id=card.get("id", ""),
                title=card.get("title", ""), kind=card.get("kind", "idea"),
                summary=card.get("summary", ""), entities=card.get("entities", []),
                entity_confidence=card.get("entity_confidence", 0.0),
                fetch_status=card.get("fetch_status", "title_only"),
                holding_bay=bool(card.get("holding_bay")),
                used=bool(card.get("used")))
    return derive_status(stub)


def card_text(card: dict) -> str:
    return f"{card.get('title','')}. {card.get('summary','')}. " \
           f"{' '.join(card.get('entities', []))}"


# ---- embedder (swappable) --------------------------------------------------
def ollama_embed(text: str) -> list[float]:
    import requests
    base = os.environ.get("INGENII_OLLAMA", "http://localhost:11434")
    model = os.environ.get("INGENII_EMBED_MODEL", "mxbai-embed-large")
    r = requests.post(f"{base}/api/embeddings", json={"model": model, "prompt": text}, timeout=60)
    r.raise_for_status()
    return r.json()["embedding"]


class Store:
    def __init__(self, client: QdrantClient | None = None,
                 embedder: Callable[[str], list[float]] = ollama_embed,
                 dim: int = EMBED_DIM):
        self.client = client or QdrantClient(
            url=os.environ.get("INGENII_QDRANT", "http://localhost:6333"))
        self.embed = embedder
        self.dim = dim

    def ensure(self):
        names = {c.name for c in self.client.get_collections().collections}
        if COLLECTION not in names:
            self.client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE))

    def upsert_cards(self, cards: list[dict]):
        pts = []
        for c in cards:
            pts.append(models.PointStruct(
                id=point_id(c["id"]), vector=self.embed(card_text(c)), payload=c))
        if pts:
            self.client.upsert(COLLECTION, points=pts)

    def all_points(self, with_vectors: bool = True) -> list[dict]:
        out, offset = [], None
        while True:
            pts, offset = self.client.scroll(
                COLLECTION, limit=256, offset=offset,
                with_payload=True, with_vectors=with_vectors)
            for p in pts:
                out.append({"payload": p.payload, "vector": p.vector})
            if offset is None:
                break
        return out

    def known_msg_ids(self) -> set[str]:
        """Every source email already ingested. This is what makes ingestion
        incremental: the store, not a local checkpoint file, is the memory of
        what Mare Ingenii has seen. Payload-only scroll, so it stays cheap."""
        seen, offset = set(), None
        while True:
            pts, offset = self.client.scroll(
                COLLECTION, limit=256, offset=offset,
                with_payload=True, with_vectors=False)
            for p in pts:
                mid = (p.payload or {}).get("msg_id")
                if mid:
                    seen.add(mid)
            if offset is None:
                return seen

    def neighbours(self, vector: list[float], k: int = 6) -> list[dict]:
        """Nearest existing cards to a vector — used to place a NEW card inside
        the existing space without disturbing anything already positioned."""
        # qdrant-client dropped .search() in favour of .query_points() (1.12+).
        # Support both so this works against whichever version is installed.
        if hasattr(self.client, "query_points"):
            res = self.client.query_points(
                COLLECTION, query=vector, limit=k,
                with_payload=True, with_vectors=False).points
        else:                                        # older client
            res = self.client.search(COLLECTION, query_vector=vector, limit=k,
                                     with_payload=True, with_vectors=False)
        return [{"score": float(r.score), "payload": r.payload or {}} for r in res]

    def get_card(self, card_id: str) -> dict | None:
        res = self.client.retrieve(COLLECTION, ids=[point_id(card_id)], with_payload=True)
        return res[0].payload if res else None

    def patch_card(self, card_id: str, fields: dict) -> dict | None:
        card = self.get_card(card_id)
        if not card:
            return None
        touched = False
        for k in ("title", "summary", "used"):        # editable fields
            if k in fields and fields[k] is not None:
                card[k] = fields[k]
                touched = touched or k in ("title", "summary")
        if touched:
            # A re-extraction rewrites cards from their source email. Without a
            # marker it would silently destroy anything you had rewritten by hand.
            card["edited_at"] = datetime.now().isoformat()
        card["status"] = derive_status_dict(card)
        # re-embed so the vector reflects the edit; keep stored x/y/z (no teleport)
        self.client.upsert(COLLECTION, points=[models.PointStruct(
            id=point_id(card_id), vector=self.embed(card_text(card)), payload=card)])
        return card

    def set_payload_fields(self, card_id: str, fields: dict) -> None:
        """Write payload fields WITHOUT re-embedding. Display-only data (like
        title_original) must not change a card's vector — that would shift its
        neighbours and its position for no reason."""
        self.client.set_payload(COLLECTION, payload=fields,
                                points=[point_id(card_id)])

    def delete_card(self, card_id: str) -> bool:
        if not self.get_card(card_id):
            return False
        self.client.delete(COLLECTION, points_selector=models.PointIdsList(
            points=[point_id(card_id)]))
        return True
