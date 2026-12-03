# Mare Ingenii

A 3D map of everything you have ever saved: articles, ideas, quotes, links. A local language model turns each
one into a **card**, groups cards into regions by topic, and draws the links between them.

Most knowledge tools keep the strongest links and drop the weak ones as noise. Mare Ingenii does the opposite on
purpose: it **keeps the weird, weak, cross-topic links**. A card that bridges two distant regions (a "wormhole",
drawn in amber) is often where a new idea comes from. The design goal is *manufactured serendipity*.

The name comes from Mare Ingenii, the "Sea of Cleverness", one of the few seas on the far side of the Moon: a
place full of ideas that you only see once you go looking.

**[Open the live demo](https://wydou08.github.io/mare-ingenii/)**: 84 fictional ideas, runs in any browser.

![Mare Ingenii: ideas as glowing nodes, coloured by region, with amber wormholes between regions](docs/screenshot.png)

## Getting around

| | Mouse | Trackpad | Touch screen |
|---|---|---|---|
| **Rotate** | left-drag | click-drag | one-finger drag |
| **Zoom** | scroll wheel | two-finger scroll | pinch |
| **Pan** | right-drag, or Shift + left-drag | Shift + click-drag | two-finger drag |
| **Open a card** | click a glowing node, or a name in the results list | tap | tap |

- **Search** (top left) filters the map as you type; **✕** or **Esc** clears it.
- **☰ filters** shows one region at a time; **+** opens its sub-regions. **Esc** closes the drawer.
- **The timeline** (top centre) hides everything after the year you drag it to; **reset** brings it back.
- Search, filters and timeline combine, so a card must pass all three to show.
- **Legend toggles** (bottom left): **edges**, **spin** (the slow auto-rotation, which stops as soon as you drag),
  **axes**, and **status** to colour nodes by what needs attention instead of by region.

## What it does

- **Ingests ideas** from a JSON file, or from a dedicated email inbox: send yourself `Idea: ...` or
  `Article: ...` emails and each becomes one or more cards. Links are fetched (web pages, PDFs, arXiv, Wikipedia,
  YouTube transcripts) unless your own note already says enough.
- **Extracts cards with a local model**: a specific title, a short English summary, and topic labels. Your own
  words are always kept verbatim beside the model's version, never replaced.
- **Organises topics in two passes**: first a small set of regions, then every label assigned into them in
  batches. (One giant request made the model dump hundreds of labels into a single bucket; splitting the request
  fixed it.) Dense regions can be split into sub-regions, and anything you edit by hand wins.
- **Places cards in 3D** with UMAP on their embeddings, centred so the first card sits at the origin, with
  k-nearest-neighbour edges.
- **Stays stable**: *refresh* adds new cards next to their neighbours without moving the rest of the map;
  *re-fit* recomputes the whole layout only when you ask.
- **Tells you what needs attention**: dead links, unfetchable pages and unplaced cards get their own colours
  (switch the legend to **status**), and one *Fix this* action repairs a card.
- **Timeline, search and region filters** that all combine.

## Run it

You need Docker, [Ollama](https://ollama.com) for embeddings, and any OpenAI-compatible model server
([LM Studio](https://lmstudio.ai), llama.cpp, or Ollama itself). Everything runs on your machine; nothing about
your cards is sent anywhere except the links you saved, to the sites they point at.

```bash
cd app
cp .env.example .env                        # then edit the model name and source
cp regions.example.json regions.json        # the 12 starting regions; rename freely
cp subentities.example.json subentities.json
echo '{"label_map": {}}' > taxonomy.json
cp ../examples/ideas.example.json ideas.json   # 84 sample ideas, or your own

ollama pull mxbai-embed-large
docker compose up -d --build
```

The container reaches Ollama and your model server on the host, so both must listen beyond `localhost`: start
Ollama with `OLLAMA_HOST=0.0.0.0`, and in LM Studio turn on *Serve on local network*.

Open `http://127.0.0.1:8077/`, then click **refresh** in the filters panel to import the ideas and **re-fit** to
lay out the map.

### Your own ideas

Put them in `app/ideas.json`:

```json
[
  { "title": "Idea: Board game about lighthouse keepers",
    "origDate": "2023-04-22",
    "contents": "Co-op game where each player keeps a light burning through a storm." }
]
```

The part before the colon is a free-form tag (`Idea`, `Article`, `Recipe`, anything). `origDate` is when you had
the idea, so old notes land in the right year on the timeline. Re-running *refresh* only adds new entries.

### Or an inbox

Set `INGENII_SOURCE=imap` and the `INGENII_IMAP_*` values in `.env` (for Gmail, an
[app password](https://myaccount.google.com/apppasswords)). Only emails whose subject looks like `Tag: title`
are read, and they are never marked as read.

## Regions, labels and sub-regions

Nothing from anyone else's map ships with this repo. You start from three files, and they fill in from **your**
ideas:

| File | What it holds | Who writes it |
|---|---|---|
| `regions.json` | The top-level regions ("continents"), each with a one-line scope. Copied from `regions.example.json`: 12 broad starting regions. | You. Rename, add or merge freely. |
| `taxonomy.json` | Which region every topic label belongs to. Starts empty. | The model, one batch of new labels per refresh. |
| `subentities.json` | Optional sub-regions inside a region. Starts empty. | The model proposes, you edit. Your edits always win. |

**Labels** (e.g. "3d printing", "fermentation") are never predefined: the model reads each card and writes 1 to 4
of them. A card's region comes from its labels. A card whose labels land in two regions becomes a **bridge**.

**Change the regions** by editing `regions.json` (names are lowercase-with-hyphens), then re-decide every label
and redraw:

```bash
docker compose exec ingenii python3 -m backend.deepen --relabel
docker compose exec ingenii python3 -m backend.refit
```

Don't delete a region to slim the list: its cards would lose their home. Merge it instead, by renaming two
regions to the same name. To have the model suggest a whole new set, run `deepen --propose-regions`; it writes
`regions.json.proposed` and changes nothing until you rename that file yourself.

**Add sub-regions** once a region is crowded (by default the model only proposes splits for regions with 60+
cards; set `INGENII_DEEPEN_MIN_REGION` to change that):

```bash
docker compose exec ingenii python3 -m backend.deepen --propose   # writes subentities.json
# edit subentities.json: rename, delete, merge, or add your own
docker compose exec ingenii python3 -m backend.deepen --apply
docker compose exec ingenii python3 -m backend.refit
```

```json
{
  "home-and-living": [
    { "name": "kitchen-reno", "labels": ["cabinetry", "tiling"], "tags": ["Kitchen Reno"] }
  ]
}
```

`labels` pull in cards with those labels. `tags` pull in cards by the tag before the colon in their title
(`Kitchen Reno: new backsplash`), which is how a personal project gets its own home. Anything you write by hand
is applied as written, at any size.

## How it runs

| Piece | Where | Notes |
|---|---|---|
| `ingenii` container | `127.0.0.1:8077` | The web UI, the API and every job (refresh, re-fit, repair) in one process. |
| `qdrant` container | internal only | Stores every card and its embedding. Data lives in the `qdrant_data` Docker volume, so it survives rebuilds. |
| Model server | your machine | Any OpenAI-compatible server. Extracts cards and assigns labels. |
| Ollama | your machine | Embeddings (`mxbai-embed-large`, 1024 dimensions). |

- **After changing code**: `docker compose up -d --build`.
- **After editing `.env`**: `docker compose up -d --force-recreate ingenii`. A plain `restart` keeps the old
  settings, because `.env` is only read when the container is created.
- **Logs**: `docker compose logs -f ingenii`.
- **Backup**: Qdrant can snapshot itself: `curl -X POST http://127.0.0.1:6333/collections/ingenii_cards/snapshots`
  after adding `ports: ["127.0.0.1:6333:6333"]` to the `qdrant` service. Your three JSON files and `.env` are plain
  files next to the compose file.
- **Settings**: the main options are in `.env.example`; every `INGENII_*` variable is read in the module that uses it.

## Command line

Everything the buttons do also runs inside the container:

```bash
docker compose exec ingenii python3 -m backend.refresh --dry-run   # what would be imported
docker compose exec ingenii python3 -m backend.refit               # recompute the layout
docker compose exec ingenii python3 -m backend.deepen --propose    # suggest sub-regions to edit
docker compose exec ingenii python3 -m backend.deepen --apply
docker compose exec ingenii python3 -m backend.repair --dry-run    # colours, unplaced cards, orphans
docker compose exec ingenii python3 -m backend.undo_recent --dry-run --emails 5
```

## Rebuild the demo

```bash
pip install umap-learn scikit-learn
python3 demo/build_demo.py      # writes docs/index.html and examples/ideas.example.json
```

The demo has no model, so it stands in with TF-IDF vectors and a simpler placement. Real placement uses the
model's labels and embeddings.

## Stack

Python · FastAPI · Qdrant · Ollama embeddings (`mxbai-embed-large`) · any OpenAI-compatible LLM · UMAP ·
trafilatura · three.js

## License

[MIT](LICENSE)
