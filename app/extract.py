"""
Mare Ingenii — extraction: raw email -> Card(s).

Two backends, same output (list[Card]):
  - MOCK  : pure-Python heuristics, zero deps, runs offline. Proves the plumbing
            and gives us realistic cards to look at TODAY.
  - LLMSTER: calls any OpenAI-compatible server (LM Studio, llama.cpp, Ollama's /v1...)
            with the real extraction prompt. Flip on via INGENII_MODE=llmster.

The LLMSTER call includes a per-request `ttl` so the extractor model auto-unloads
after idle, giving its VRAM back to anything else you run on the same GPU.
"""

from __future__ import annotations

import json
import os
import re

from schema import Card, make_card_id, derive_status, KINDS
from fetch import pick_source_type, decide_fetch, fetch_source
from dates import resolve_dates


# ---------------------------------------------------------------------------
# kind normalization — a BINARY bucket: resource vs pure idea.
#   "article" = a resource: it points outward (carries a URL / external content)
#   "idea"    = your own thought: no external content
# Other prefixes (3d, docker, diy, book, quote...) were really
# sub-entity HINTS, not kinds — that signal belongs to the map (entities), so here
# they collapse to article/idea. The verbatim prefix is preserved as `kind_raw`,
# so nothing is lost and you can always regroup later.
# ---------------------------------------------------------------------------
def normalize_kind(kind_raw: str, has_url: bool) -> str:
    k = kind_raw.strip().lower()
    if has_url:
        return "article"          # points outward -> a resource
    if k in ("article", "articles"):
        return "article"          # explicitly a resource even when the URL is absent
    return "idea"                 # your own thought, no external content


# ---------------------------------------------------------------------------
# THE EXTRACTION PROMPT (used by the real llmster backend)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are the card-builder for Mare Ingenii, a personal idea-space.
You turn ONE email (subject + body + any fetched source text) into ONE OR MORE
"cards". Follow every rule exactly.

OUTPUT: a single JSON object of the form {"cards": [ ... ]} and NOTHING else. No
prose, no markdown, no code fences. Each element of "cards" has exactly these keys:
  "title"            : a concise, SPECIFIC title that YOU write by distilling the
                       content. Do NOT copy the email subject verbatim. Do NOT reuse
                       the same title for two cards — each title must be different.
  "summary"          : 1-3 sentences, ALWAYS in English, specific to THIS card's
                       idea. Two cards must NEVER share a summary.
  "entities"         : array of 1-4 lowercase topic domains, read from the CONTENT
                       (e.g. "3d printing", "ai", "food"). They EMERGE from meaning —
                       never use the email's prefix. Several is good: it bridges
                       regions. If too vague to place, use ["unclassified"].
  "entity_confidence": number 0..1. Below 0.4 when the idea is too vague/terse.
  "lang"             : ISO code of the ORIGINAL content language ("en","es","fr"...).

SPLITTING: If the body holds MULTIPLE DISTINCT, UNRELATED ideas, output one card
PER idea, each with its OWN distinct title and summary. If they are facets of one
thing, keep them as a single card.

DISTILLING: The subject may be the full pasted article/tweet text. Do not echo it —
write a real, short title and put the substance in the summary.

Never invent facts. If there's almost nothing to go on, still emit one card, marked
low-confidence with entities ["unclassified"].

EXAMPLE
SUBJECT: Ideas:
BODY: ModPodge machine: a framed box of upside-down nails to suspend a design and
pour Mod Podge over it, with a drain to catch and reuse the excess. Also: flying
routers — moving mesh VPNs?
OUTPUT:
{"cards": [
  {"title": "Mod Podge drip-coating jig", "summary": "A framed bed of upside-down
   nails suspends a design so Mod Podge can be poured over it, with a drain that
   catches and recycles the excess.", "entities": ["diy hardware", "crafts"],
   "entity_confidence": 0.6, "lang": "en"},
  {"title": "Airborne moving-mesh VPN", "summary": "Concept for flying routers that
   form a moving mesh network acting as a mobile VPN.", "entities":
   ["home automation", "networking"], "entity_confidence": 0.45, "lang": "en"}
]}"""


# JSON schema that the LM Studio decoder is forced to satisfy (structured output).
# Kept deliberately simple (types + required only) for maximum llama.cpp-grammar
# compatibility across LM Studio versions.
CARD_SCHEMA = {
    "type": "object",
    "properties": {
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "entity_confidence": {"type": "number"},
                    "lang": {"type": "string"},
                },
                "required": ["title", "summary", "entities", "entity_confidence", "lang"],
            },
        }
    },
    "required": ["cards"],
}


def build_user_prompt(subject, body, source_text, urls):
    parts = [f"SUBJECT: {subject}"]
    if body.strip():
        parts.append(f"BODY (the user's own note):\n{body.strip()}")
    if source_text:
        parts.append(f"FETCHED SOURCE TEXT (may be truncated):\n{source_text[:6000]}")
    if urls:
        parts.append("URLS: " + ", ".join(urls))
    parts.append('\nReturn the JSON object {"cards": [...]} now.')
    return "\n\n".join(parts)


def call_llmster(subject, body, source_text, urls):
    """Call the LM Studio OpenAI-compatible endpoint. Lazy-imports requests so
    MOCK mode needs no dependencies."""
    import requests  # noqa: local import on purpose

    endpoint = os.environ.get("INGENII_LLM_ENDPOINT", "http://localhost:1234/v1")
    # A general INSTRUCT model, not a coder: coders echo instead of distilling, which
    # is what made every card share a title/summary. This one is non-thinking (no
    # <think> preamble) and ~3.3B active -> fast on the iGPU.
    model = os.environ.get("INGENII_MODEL", "model_x")
    ttl = int(os.environ.get("INGENII_TTL", "600"))       # idle auto-unload (seconds)
    temperature = float(os.environ.get("INGENII_TEMP", "0.3"))
    timeout = int(os.environ.get("INGENII_TIMEOUT", "300"))  # client read timeout (s)
    max_tokens = int(os.environ.get("INGENII_MAXTOK", "800"))  # cap so a rambly model can't run to the timeout
    use_schema = os.environ.get("INGENII_SCHEMA", "1") == "1"  # toggle grammar to A/B its cost

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(subject, body, source_text, urls)},
        ],
        "temperature": temperature,      # low for extraction; nudge to 0.5 if titles feel templated
        "max_tokens": max_tokens,        # bounded generation
        "ttl": ttl,                      # LM Studio: JIT-unload after idle -> frees VRAM
    }
    if use_schema:
        # Constrain the DECODER, don't just ask nicely: LM Studio forces output to
        # match this schema, so malformed/echoed JSON becomes mechanically impossible.
        # (Grammar-constrained decoding can be slower on some builds — set
        # INGENII_SCHEMA=0 to test whether it's the bottleneck.)
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "ingenii_cards", "strict": True,
                            "schema": CARD_SCHEMA},
        }

    if os.environ.get("INGENII_NO_THINK") == "1":
        # Qwen3-style hybrids: tell the chat template to skip the reasoning phase.
        # (No effect on thinking-ONLY models — those can't be turned off; switch model.)
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    import time as _time
    _t0 = _time.time()
    r = requests.post(f"{endpoint}/chat/completions", json=payload, timeout=timeout)
    r.raise_for_status()
    choice = r.json()["choices"][0]
    msg = choice.get("message", {})
    content = (msg.get("content") or "").strip()
    if os.environ.get("INGENII_DEBUG") == "1":
        print(f"  [llmster {model}: {_time.time() - _t0:.1f}s, finish={choice.get('finish_reason')}]")
    if not content:
        # A thinking model can burn the whole token budget on hidden reasoning and
        # emit no answer -> empty content. Surface a useful hint in the fallback log.
        if msg.get("reasoning_content"):
            raise ValueError("only reasoning, no content — raise INGENII_MAXTOK, set "
                             "INGENII_NO_THINK=1, or use a non-thinking/instruct model")
        raise ValueError("empty content from model")
    return content


def _strip_fences(text: str) -> str:
    return re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()


def parse_card_json(text: str) -> list[dict]:
    """Defensively parse the model's cards. Accepts the schema's {"cards": [...]}
    object, a bare [...] array (legacy), or a single card object."""
    cleaned = _strip_fences(text)
    # belt-and-suspenders: strip any <think>...</think> even though the instruct
    # model shouldn't emit it (a thinking model would).
    cleaned = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", cleaned,
                     flags=re.DOTALL | re.IGNORECASE).strip()

    data = None
    # prefer the object form {"cards": [...]}
    o_start, o_end = cleaned.find("{"), cleaned.rfind("}")
    if o_start != -1 and o_end != -1:
        try:
            data = json.loads(cleaned[o_start:o_end + 1])
        except json.JSONDecodeError:
            data = None
    # else fall back to a bare array [...]
    if data is None:
        a_start, a_end = cleaned.find("["), cleaned.rfind("]")
        if a_start != -1 and a_end != -1:
            data = json.loads(cleaned[a_start:a_end + 1])
    if data is None:
        data = json.loads(cleaned)

    if isinstance(data, dict):
        cards = data.get("cards")
        if cards is None:
            cards = [data]                 # a single bare card object
        return cards if isinstance(cards, list) else [cards]
    return data if isinstance(data, list) else [data]


# ---------------------------------------------------------------------------
# MOCK backend — offline heuristics (no model, no network)
# ---------------------------------------------------------------------------
# keyword -> entity. Multiple may match (multi-entity cards = bridges).
_ENTITY_KEYWORDS = {
    "3d printing": ["3d print", "3dprint", "resin", "filament", "spool", "xform",
                    "printable concrete", "printing"],
    "materials science": ["resin", "concrete", "recyclable", "material"],
    "ai": ["llm", " ai ", "a.i", "metacognition", " rag", "semantic", "agent",
           "neural", "gpt", "model", "listenner", "slides ai"],
    "diy hardware": ["nfc", "esp32", "thermal camera", "bracelet", "arduino",
                     "solder", "spacer", "modpodge"],
    "home automation": ["automation", "vpn", "ssh", "frigate", "mesh"],
    "self-hosting": ["docker", "navidrome", "self-host", "server", "dj requests"],
    "dev tools": ["cli", "terminal", "htop", "starship", "eza", "btm", "wizard"],
    "biology": ["mushroom", "mycel", "plant", "biolumin", "bioo", "species",
                "forest", "fungal"],
    "sustainability": ["energy", "energía", "solar", "sustainab", "recycl", "recicl",
                       "ahorrar"],
    "food": ["recipe", "pastry", "fettucc", "chicken", "ramsay", "cook", "food",
             "fried", "puff"],
    "architecture": ["house", "casa", "vivienda", "luxur", "torrijos",
                     "dream house", "building", "lujosas"],
    "space": ["mars", "perseverance", "martian", "nasa", "rover", "galactic",
              " space "],
    "mathematics": ["mathematics", "hardy", "pure math", "calculus", "theorem"],
    "philosophy": ["feynman", "fallacy", "responsibility", "mindset"],
    "maps": ["open source map", "osm", "openstreetmap", "maps"],
    "presentation": ["slides", "presentation", "prez", "animation"],
    "video generation": ["video generation", "long video", "longlive"],
    "markets": ["market", "stock", "financ", "reuters", "yahoo finance"],
}


def _match_entities(text: str) -> tuple[list[str], float]:
    low = f" {text.lower()} "
    hits = []
    for entity, kws in _ENTITY_KEYWORDS.items():
        if any(kw in low for kw in kws):
            hits.append(entity)
    if not hits:
        return ["unclassified"], 0.2
    # confidence rises with corroborating matches, capped
    conf = min(0.55 + 0.12 * len(hits), 0.95)
    return hits[:4], conf


# ordinal cues that mark separate ideas inside one "Ideas:" email
_SPLIT_CUES = re.compile(
    r"(?:^|\s)(?:first idea|second idea|third idea|2nd idea|3rd idea|then\s+\d\w{0,2}\s+idea)\b",
    re.IGNORECASE)


def _mock_split(kind: str, body: str) -> list[str]:
    """Best-effort multi-idea split for the MOCK backend. The real LLM does this
    far better; here we handle the obvious cases so the mechanic is visible."""
    if kind != "idea" or not body.strip():
        return [body]
    # split on blank-line-separated chunks first
    chunks = [c.strip() for c in re.split(r"\n\s*\n", body) if c.strip()]
    if len(chunks) > 1:
        return chunks
    # else split on ordinal cues ("first idea ... second idea ...")
    if _SPLIT_CUES.search(body):
        pieces = _SPLIT_CUES.split(body)
        pieces = [p.strip(" .") for p in pieces if p and len(p.strip()) > 15]
        if len(pieces) > 1:
            return pieces
    return [body]


def mock_extract(subject, kind, title, body, source_text, urls) -> list[dict]:
    stubs = []
    for chunk in _mock_split(kind, body):
        basis = " ".join(x for x in [title, chunk, source_text or ""] if x)
        entities, conf = _match_entities(basis)
        # a title for a split chunk: first ~8 words of the chunk, else the subject title
        if chunk and chunk != body.strip():
            ttl = " ".join(chunk.split()[:9])
        else:
            ttl = title or (subject[:70])
        summary = (chunk or title or subject)[:240]
        stubs.append({
            "title": ttl.strip(" .?!"),
            "summary": summary.strip(),
            "entities": entities,
            "entity_confidence": conf,
            "lang": "es" if re.search(r"[áéíóúñ¿¡]", basis) else "en",
        })
    return stubs or [{
        "title": title or subject[:70], "summary": (title or subject)[:240],
        "entities": ["unclassified"], "entity_confidence": 0.2, "lang": "en",
    }]


# ---------------------------------------------------------------------------
# unified entry point
# ---------------------------------------------------------------------------
def extract_cards(pe, now_iso: str) -> list[Card]:
    kind = normalize_kind(pe.kind_raw, bool(pe.urls))
    source_type = pick_source_type(pe.urls)
    fetch_status = decide_fetch(pe.body, source_type)

    # fetch only if needed & fetchable. On failure the card is marked `failed`
    # (red) — never substituted with some other article.
    source_text = None
    if fetch_status == "pending":
        source_text = fetch_source(pe.urls[0], source_type)
        # A real attempt that came back empty is NOT still "pending" — it failed,
        # and the card must say so (red) rather than look merely un-tried.
        fetch_status = "fetched" if source_text else "failed"

    mode = os.environ.get("INGENII_MODE", "mock").lower()
    if mode == "llmster":
        try:
            raw = call_llmster(pe.subject, pe.body, source_text, pe.urls)
            stubs = parse_card_json(raw)
            if not stubs:
                raise ValueError("model returned no cards")
        except Exception as e:
            # transient model/parse/network failure: degrade to heuristics for THIS
            # email so a long backfill never crashes or silently drops a card.
            print(f"  [llmster -> mock fallback for {pe.msg_id}: {e}]")
            stubs = mock_extract(pe.subject, kind, pe.title, pe.body, source_text, pe.urls)
    else:
        stubs = mock_extract(pe.subject, kind, pe.title, pe.body, source_text, pe.urls)

    date, precision, date_raw, date_source, ingested = resolve_dates(
        email_iso=pe.email_date, origdate_raw=pe.origdate_raw, now_iso=now_iso)

    cards = []
    for i, s in enumerate(stubs):
        entities = s.get("entities") or ["unclassified"]
        holding = entities == ["unclassified"] or s.get("entity_confidence", 0) < 0.4
        card = Card(
            id=make_card_id(pe.msg_id, i),
            msg_id=pe.msg_id,
            kind=kind,
            kind_raw=pe.kind_raw,
            title=s.get("title", pe.title) or pe.subject[:70],
            title_original=pe.title,          # never overwritten by the model
            summary=s.get("summary", ""),
            entities=entities,
            entity_confidence=float(s.get("entity_confidence", 0.0)),
            urls=list(pe.urls),
            source_type=source_type,
            body_text=pe.body,
            lang=s.get("lang", "en"),
            fetch_status=fetch_status,
            date=date, date_precision=precision, date_raw=date_raw,
            date_source=date_source, ingested_at=ingested,
            holding_bay=holding,
        )
        card.status = derive_status(card)
        cards.append(card)
    return cards
