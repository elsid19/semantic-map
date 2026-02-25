#!/usr/bin/env python3
import os
import re
import json
import math
import time
from pathlib import Path
from urllib.parse import quote
from collections import Counter, defaultdict

import numpy as np

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path.home() / "Second Brain" / "tools" / "semantic-map"
DATA = ROOT / "data"
CONFIG_PATH = ROOT / "config.json"
EMBED_CACHE = DATA / "embeddings_cache.jsonl"
LABEL_CACHE = DATA / "labels_cache.jsonl"
MAP_PATH = DATA / "map.json"
LOG_PATH = DATA / "index.log"

EXCLUDE_DIRS = {".obsidian", ".git", "node_modules", "tools/semantic-map"}


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    DATA.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    vp = Path(cfg.get("vault_path", ""))
    if not vp.exists():
        alt = Path.home() / "Second Brain"
        if alt.exists():
            vp = alt
    cfg["vault_path"] = str(vp)
    return cfg


def should_exclude(path: Path, vault: Path):
    rel = path.relative_to(vault).as_posix()
    if rel.startswith("tools/semantic-map/"):
        return True
    parts = set(path.parts)
    return any(x in parts for x in [".obsidian", ".git", "node_modules"])


def discover_notes(vault: Path):
    notes = []
    for p in vault.rglob("*.md"):
        if should_exclude(p, vault):
            continue
        notes.append(p)
    return sorted(notes)


def strip_frontmatter(text: str) -> str:
    return re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)


def strip_code_blocks(text: str) -> str:
    return re.sub(r"```.*?```", " ", text, flags=re.S)


def simplify_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"[#>*`~\-]{1,}", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text(text: str, cap: int):
    text = strip_frontmatter(text)
    text = strip_code_blocks(text)
    text = simplify_markdown(text)
    return text[:cap]


def title_from_text(path: Path, raw: str):
    m = re.search(r"^#\s+(.+)$", raw, flags=re.M)
    if m:
        return m.group(1).strip()
    return path.stem


def excerpt(text: str, n=300):
    return text[:n].strip()


def load_jsonl_cache(path: Path):
    cache = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cache[obj["key"]] = obj
    return cache


def append_jsonl(path: Path, row: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def embed_openai(texts, model):
    from openai import OpenAI
    client = OpenAI()
    out = []
    batch = 64
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        r = client.embeddings.create(model=model, input=chunk)
        out.extend([d.embedding for d in r.data])
    return out


def embed_local_sentence_transformers(texts):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        em = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        return em.tolist()
    except Exception:
        # Fallback for environments where torch/sentence-transformers wheels are unavailable
        vec = TfidfVectorizer(stop_words="english", max_features=2048)
        X = vec.fit_transform(texts)
        n_comp = max(8, min(384, X.shape[1] - 1 if X.shape[1] > 1 else 1))
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        Z = svd.fit_transform(X)
        Z = Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12, None)
        return Z.tolist()


def compute_layouts(X):
    pca = PCA(n_components=3, random_state=42)
    xyz_pca = pca.fit_transform(X)

    xyz_umap = xyz_pca.copy()
    try:
        import umap
        reducer = umap.UMAP(n_components=3, random_state=42, metric="cosine")
        xyz_umap = reducer.fit_transform(X)
    except Exception:
        pass

    return xyz_pca, xyz_umap


def normalized(arr):
    arr = np.asarray(arr, dtype=float)
    mn = arr.min(axis=0)
    mx = arr.max(axis=0)
    den = np.where((mx - mn) == 0, 1, (mx - mn))
    return (arr - mn) / den


def cluster_labels(texts, clusters):
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
    X = tfidf.fit_transform(texts)
    terms = np.array(tfidf.get_feature_names_out())

    labels = {}
    for c in sorted(set(clusters)):
        idx = np.where(clusters == c)[0]
        if len(idx) == 0:
            labels[int(c)] = f"Cluster {c}"
            continue
        scores = np.asarray(X[idx].mean(axis=0)).ravel()
        top = terms[np.argsort(scores)[::-1][:4]]
        labels[int(c)] = ", ".join([t for t in top if t.strip()]) or f"Cluster {c}"
    return labels


def build_edges(X, threshold=0.28, k=8):
    sims = cosine_similarity(X)
    n = sims.shape[0]
    edges = {}
    directed_top = defaultdict(list)
    for i in range(n):
        idx = np.argsort(sims[i])[::-1]
        count = 0
        for j in idx:
            if i == j:
                continue
            if sims[i, j] < threshold:
                continue
            a, b = sorted((i, j))
            key = (a, b)
            edges[key] = max(edges.get(key, -1), float(sims[i, j]))
            directed_top[i].append((j, float(sims[i, j])))
            count += 1
            if count >= k:
                break
    return edges, directed_top


def mst_backbone(edges, n):
    try:
        import networkx as nx
    except Exception:
        return []
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for (a, b), sim in edges.items():
        g.add_edge(a, b, weight=1.0 - sim)
    if g.number_of_edges() == 0:
        return []
    mst = nx.minimum_spanning_tree(g, weight="weight")
    return [tuple(sorted(e)) for e in mst.edges()]


def edge_key(a_path, b_path, model):
    return f"{a_path}::{b_path}::{model}"


def label_edges_openai(cfg, notes, edges, directed_top, label_cache):
    from openai import OpenAI
    client = OpenAI()

    max_per_node = int(cfg["label_only_top_edges_per_node"])
    min_sim = float(cfg["label_min_similarity"])
    budget = float(cfg["edge_label_budget_usd"])
    est_cost = 0.0

    candidates = set()
    for i, lst in directed_top.items():
        taken = 0
        for j, sim in sorted(lst, key=lambda x: x[1], reverse=True):
            if sim < min_sim:
                continue
            a, b = sorted((i, j))
            candidates.add((a, b))
            taken += 1
            if taken >= max_per_node:
                break

    labeled = {}
    for a, b in sorted(candidates):
        if (a, b) not in edges:
            continue
        na, nb = notes[a], notes[b]
        key = edge_key(na["path"], nb["path"], cfg["label_model"])
        if key in label_cache:
            labeled[(a, b)] = label_cache[key]
            continue

        prompt = (
            "Given two note snippets, produce concise relation metadata.\n"
            "Return JSON with keys short_label (3-7 words) and description (max 80 chars).\n"
            f"Note A title: {na['title'][:300]}\n"
            f"Note A excerpt: {na['excerpt'][:300]}\n"
            f"Note B title: {nb['title'][:300]}\n"
            f"Note B excerpt: {nb['excerpt'][:300]}\n"
        )

        est_cost += 0.00005
        if est_cost > budget:
            break

        try:
            r = client.responses.create(
                model=cfg["label_model"],
                input=prompt,
                temperature=0,
                max_output_tokens=120,
            )
            txt = r.output_text.strip()
            m = re.search(r"\{.*\}", txt, flags=re.S)
            obj = json.loads(m.group(0) if m else txt)
            row = {
                "key": key,
                "short_label": str(obj.get("short_label", "related notes"))[:60],
                "description": str(obj.get("description", "semantic relation"))[:80],
                "model": cfg["label_model"],
                "ts": int(time.time()),
            }
            labeled[(a, b)] = row
            append_jsonl(LABEL_CACHE, row)
            label_cache[key] = row
        except Exception:
            continue

    return labeled, est_cost


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    vault = Path(cfg["vault_path"]).expanduser().resolve()

    log(f"Vault: {vault}")
    notes_paths = discover_notes(vault)
    log(f"Discovered {len(notes_paths)} notes")

    notes = []
    for p in notes_paths:
        raw = p.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_text(raw, int(cfg["max_chars_per_note_for_embedding"]))
        notes.append({
            "path": p.relative_to(vault).as_posix(),
            "abs": str(p),
            "title": title_from_text(p, raw),
            "text": cleaned,
            "excerpt": excerpt(cleaned, 300),
            "mtime": int(p.stat().st_mtime),
        })

    if not notes:
        out = {
            "meta": {
                "vault_name": cfg.get("vault_name", "Second Brain"),
                "vault_path": str(vault),
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "note_count": 0,
                "cluster_count": 0,
                "edge_count": 0,
                "embedding_model": cfg.get("embedding_model", "text-embedding-3-large"),
                "openai_embeddings_used": False,
                "openai_edge_labels_used": False,
                "estimated_openai_label_cost_usd": 0.0,
            },
            "clusters": [],
            "nodes": [],
            "edges": [],
        }
        with MAP_PATH.open("w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        print("\nFINAL REPORT")
        print("notes_indexed: 0")
        print("clusters: 0")
        print("edges: 0")
        print("openai_embeddings_used: False")
        print("edge_labels_generated: False")
        print("estimated_openai_cost_usd: 0.0")
        print("files_created:")
        print(f"- {CONFIG_PATH}")
        print(f"- {MAP_PATH}")
        print(f"- {EMBED_CACHE}")
        print(f"- {LABEL_CACHE}")
        print(f"- {LOG_PATH}")
        return

    embed_cache = load_jsonl_cache(EMBED_CACHE)
    label_cache = load_jsonl_cache(LABEL_CACHE)

    use_openai = bool(os.getenv("OPENAI_API_KEY")) and cfg.get("use_openai_embeddings", True)
    use_edge_labels = bool(os.getenv("OPENAI_API_KEY")) and cfg.get("use_openai_edge_labels", True)

    if not os.getenv("OPENAI_API_KEY"):
        use_openai = False
        use_edge_labels = False
        log("OPENAI_API_KEY missing -> local sentence-transformers fallback + edge labels disabled")

    model_name = cfg["embedding_model"] if use_openai else "all-MiniLM-L6-v2"

    missing_idx = []
    missing_texts = []
    vectors = [None] * len(notes)

    for i, n in enumerate(notes):
        key = f"{n['path']}::{n['mtime']}::{model_name}"
        if key in embed_cache:
            vectors[i] = embed_cache[key]["embedding"]
        else:
            missing_idx.append((i, key))
            missing_texts.append(n["text"])

    if missing_texts:
        log(f"Embedding {len(missing_texts)} uncached notes with {model_name}")
        if use_openai:
            new_vecs = embed_openai(missing_texts, cfg["embedding_model"])
        else:
            new_vecs = embed_local_sentence_transformers(missing_texts)

        for (i, key), vec in zip(missing_idx, new_vecs):
            vectors[i] = vec
            row = {
                "key": key,
                "path": notes[i]["path"],
                "mtime": notes[i]["mtime"],
                "model": model_name,
                "embedding": vec,
                "ts": int(time.time()),
            }
            append_jsonl(EMBED_CACHE, row)
            embed_cache[key] = row
    else:
        log("All embeddings loaded from cache")

    X = np.asarray(vectors, dtype=float)
    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)

    xyz_pca, xyz_umap = compute_layouts(Xn)
    xyz_pca_n = normalized(xyz_pca)
    xyz_umap_n = normalized(xyz_umap)

    N = len(notes)
    K = max(6, min(40, round(math.sqrt(max(N, 1)))))
    if N < 60:
        K = min(K, 16)
    K = min(K, max(1, N))

    km = KMeans(n_clusters=K, random_state=42, n_init=10)
    clusters = km.fit_predict(Xn)
    c_labels = cluster_labels([n["text"] for n in notes], clusters)

    centroid = Xn.mean(axis=0)
    d = np.linalg.norm(Xn - centroid, axis=1)
    core_score = 1.0 - ((d - d.min()) / (d.max() - d.min() + 1e-9))

    edges_map, directed_top = build_edges(
        Xn,
        threshold=float(cfg["similarity_threshold"]),
        k=int(cfg["max_edges_per_node"]),
    )
    mst = set(mst_backbone(edges_map, N))

    labeled_edges = {}
    label_cost = 0.0
    if use_edge_labels:
        log("Generating OpenAI edge labels for strongest edges")
        labeled_edges, label_cost = label_edges_openai(cfg, notes, edges_map, directed_top, label_cache)

    nodes_out = []
    for i, n in enumerate(notes):
        nodes_out.append({
            "id": i,
            "path": n["path"],
            "title": n["title"],
            "excerpt": n["excerpt"],
            "cluster": int(clusters[i]),
            "core_score": float(core_score[i]),
            "xyz_pca": xyz_pca_n[i].round(6).tolist(),
            "xyz_umap": xyz_umap_n[i].round(6).tolist(),
        })

    edges_out = []
    for (a, b), sim in sorted(edges_map.items(), key=lambda x: x[1], reverse=True):
        e = {
            "source": int(a),
            "target": int(b),
            "sim": float(sim),
            "type": "mst" if (a, b) in mst else "semantic",
        }
        if (a, b) in labeled_edges:
            e["label_short"] = labeled_edges[(a, b)].get("short_label")
            e["label"] = labeled_edges[(a, b)].get("description")
        edges_out.append(e)

    out = {
        "meta": {
            "vault_name": cfg.get("vault_name", "Second Brain"),
            "vault_path": str(vault),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note_count": N,
            "cluster_count": K,
            "edge_count": len(edges_out),
            "embedding_model": model_name,
            "openai_embeddings_used": use_openai,
            "openai_edge_labels_used": use_edge_labels,
            "estimated_openai_label_cost_usd": round(label_cost, 4),
        },
        "clusters": [{"id": int(k), "label": v} for k, v in c_labels.items()],
        "nodes": nodes_out,
        "edges": edges_out,
    }

    with MAP_PATH.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    print("\nFINAL REPORT")
    print(f"notes_indexed: {N}")
    print(f"clusters: {K}")
    print(f"edges: {len(edges_out)}")
    print(f"openai_embeddings_used: {use_openai}")
    print(f"edge_labels_generated: {use_edge_labels and len(labeled_edges) > 0}")
    print(f"estimated_openai_cost_usd: {round(label_cost,4)}")
    print("files_created:")
    print(f"- {CONFIG_PATH}")
    print(f"- {MAP_PATH}")
    print(f"- {EMBED_CACHE}")
    print(f"- {LABEL_CACHE}")
    print(f"- {LOG_PATH}")


if __name__ == "__main__":
    main()
