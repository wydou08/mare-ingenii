# Mare Ingenii — one container: the API, the UI, and every job it runs.
#
# One, not two. Refresh, re-fit, repair and deepen are modules the SAME process
# imports and runs as background jobs; splitting them would mean two images of
# the same code with a queue in between, for no gain.
#
# It talks to three things, none of which live in here:
#   qdrant   — its own service in docker-compose.yaml
#   ollama   — embeddings, on the HOST by default (host.docker.internal)
#   model    — any OpenAI-compatible server, on the HOST by default

FROM python:3.12-slim

# curl for healthcheck; build deps for llvmlite/numba (umap-learn) on non-wheel arches
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl build-essential \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# deps first so code edits don't reinstall the world
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install -r /app/backend/requirements.txt

# the application. State (.env, regions.json, subentities.json, taxonomy.json,
# ideas.json) is MOUNTED, not baked — see docker-compose.yaml.
COPY config.py schema.py parse.py extract.py fetch.py dates.py \
     taxonomy.py layout.py viewer_template.html /app/
COPY ingest/ /app/ingest/
COPY backend/ /app/backend/

# `python3 -m` needs /app importable; matches how everything is run on the host
ENV PYTHONPATH=/app

EXPOSE 8077

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8077/health || exit 1

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8077"]
