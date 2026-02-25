# Semantic Map — Second Brain

Local semantic graph + 3D viewer for the Obsidian vault **Second Brain**.

## What this project does

- Recursively scans markdown notes from the configured vault path (read-only)
- Cleans note text (frontmatter/code/URL cleanup) and caps content length for embedding
- Builds embeddings (OpenAI by default, local fallback when API key is missing)
- Caches embeddings + edge labels to avoid recomputation/cost
- Clusters notes with KMeans and labels clusters via TF-IDF keywords
- Builds semantic edges with cosine similarity + k-nearest neighbors
- Builds optional MST backbone (if `networkx` is installed)
- Outputs `data/map.json` for an offline Three.js viewer
- Viewer supports search, topology modes, MST-only, edge labels, and open-in-Obsidian

---

## Directory layout

```text
tools/semantic-map/
├─ build_map.py
├─ config.json
├─ server.sh
├─ viewer.html
├─ README.md
├─ assets/
│  ├─ app.js
│  ├─ styles.css
│  └─ vendor/
│     ├─ three.min.js
│     ├─ OrbitControls.js
│     └─ CSS2DRenderer.js
└─ data/
   ├─ map.json
   ├─ embeddings_cache.jsonl
   ├─ labels_cache.jsonl
   └─ index.log
```

---

## Current config

`config.json` currently points to the iCloud Obsidian vault path:

```json
{
  "vault_path": "/Users/elsid/Library/Mobile Documents/iCloud~md~obsidian/Documents/Second Brain",
  "vault_name": "Second Brain",
  "use_openai_embeddings": true,
  "use_openai_edge_labels": true,
  "embedding_model": "text-embedding-3-large",
  "label_model": "gpt-4.1-mini",
  "max_chars_per_note_for_embedding": 6000,
  "similarity_threshold": 0.28,
  "max_edges_per_node": 8,
  "label_only_top_edges_per_node": 2,
  "label_min_similarity": 0.40,
  "edge_label_budget_usd": 5.0
}
```

---

## Setup

From this directory:

```bash
cd ~/Second\ Brain/tools/semantic-map
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy scikit-learn openai networkx
```

Optional extras:

```bash
pip install umap-learn
# sentence-transformers is optional, may fail on some Python builds if torch wheels are unavailable
pip install sentence-transformers
```

### OpenAI key (optional but recommended)

```bash
export OPENAI_API_KEY="<your_key>"
```

If missing:
- Embeddings fall back to local method
- OpenAI edge labeling is automatically disabled

---

## Build + run

```bash
cd ~/Second\ Brain/tools/semantic-map
source .venv/bin/activate
python build_map.py
./server.sh
```

Open:

- http://localhost:8088/viewer.html

---

## Viewer controls

### Mouse
- Drag: orbit
- Scroll: zoom
- Click node: inspect in right panel
- Double-click node: open note in Obsidian

### UI controls
- **Layouts:** Centralized / Decentralized / Distributed
- **Edges:** on/off
- **MST only:** show backbone only
- **Labels:** edge label text on/off
- **Similarity slider:** filter weak edges
- **Search bar:** title/excerpt/path matching with highlight + match count

### Keyboard shortcuts
- `M` = toggle MST-only
- `E` = toggle edges
- `/` = focus search
- `1` = Centralized
- `2` = Decentralized
- `3` = Distributed

---

## Output schema (`data/map.json`)

- `meta`
- `clusters[]`
- `nodes[]`
  - `id, path, title, excerpt, cluster, core_score, xyz_pca, xyz_umap`
- `edges[]`
  - `source, target, sim, type`
  - optional: `label_short, label`

---

## Caching behavior

### Embeddings cache
Stored in `data/embeddings_cache.jsonl`.

Cache key includes:
- note path
- note mtime
- embedding model

If note file changes or model changes, embedding recomputes for that note only.

### Edge label cache
Stored in `data/labels_cache.jsonl`.

Cache key includes:
- note A path
- note B path
- label model

---

## Safety & data limits

- Vault notes are read-only for indexing
- Embedding input is cleaned and capped to `max_chars_per_note_for_embedding` (default 6000)
- Edge label prompts use only:
  - title + excerpt (300 chars each max)
- Results and caches are local files under `tools/semantic-map/data`

---

## Troubleshooting

### 1) `Address already in use` on port 8088

```bash
lsof -nP -iTCP:8088 -sTCP:LISTEN
kill <PID>
# or use another port
python3 -m http.server 8090
```

### 2) No notes found
- Verify `config.json` -> `vault_path`
- Ensure `.md` files exist under that path
- Excluded directories are skipped:
  - `.obsidian/`, `.git/`, `node_modules/`, `tools/semantic-map/`

### 3) sentence-transformers install issues
- Common on newer Python builds when torch wheels are unavailable
- Project still runs using local TF-IDF+SVD fallback embedding

### 4) MST-only shows nothing
- Install `networkx` and rebuild:

```bash
pip install networkx
python build_map.py
```

---

## Rebuild workflow (daily use)

```bash
cd ~/Second\ Brain/tools/semantic-map
source .venv/bin/activate
python build_map.py
# if needed
./server.sh
```

---

## Notes

- Three.js is vendored locally (no CDN dependency)
- Viewer is offline/local once files are generated
- Obsidian deep links use:
  - `obsidian://open?vault=Second%20Brain&file=<relative-path>`
