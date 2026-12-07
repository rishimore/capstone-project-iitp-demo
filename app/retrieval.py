"""Help-centre retrieval (Part D tasks 2-3): cosine Chroma index, dense, BM25, hybrid (RRF) and re-ranked.

Every document is indexed as the string "<doc_id>: <text>" because customers quote policy identifiers.
"""
import functools
import json
import re

import numpy as np

CORPUS_PATH = "data/help_center.json"
CHROMA_DIR = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RRF_K = 60
TOP_K = 10


@functools.lru_cache(maxsize=1)
def load_corpus():
    with open(CORPUS_PATH, encoding="utf-8") as f:
        docs = json.load(f)
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"
        d["category"] = d["doc_id"].split("-")[1]        # the two letters after ZPOL-
    return docs


@functools.lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts):
    """Normalised embeddings; the same model is used for documents and queries."""
    return np.asarray(embedder().encode(list(texts), normalize_embeddings=True), dtype=np.float64)


def _client():
    import chromadb
    return chromadb.PersistentClient(path=CHROMA_DIR)


def build_index():
    """(Re)create the persisted cosine collection. Returns (collection, embedding matrix)."""
    docs = load_corpus()
    vectors = embed(d["indexed"] for d in docs)
    assert vectors.shape == (len(docs), EMBED_DIM), vectors.shape
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6), "embeddings are not unit length"
    client = _client()
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=[d["doc_id"] for d in docs], documents=[d["indexed"] for d in docs],
            embeddings=vectors.tolist(), metadatas=[{"category": d["category"]} for d in docs])
    _collection.cache_clear()
    return col, vectors


@functools.lru_cache(maxsize=1)
def _collection():
    client = _client()
    if COLLECTION not in [c.name for c in client.list_collections()]:
        return build_index()[0]
    return client.get_collection(COLLECTION)


def collection():
    return _collection()


# ------------------------------------------------------------------ (a) dense
def dense_search(query, k=TOP_K, where=None):
    """[(doc_id, cosine similarity)] best first; similarity = 1 - cosine distance."""
    res = collection().query(query_embeddings=embed([query]).tolist(), n_results=k, where=where)
    return [(i, 1.0 - float(dist)) for i, dist in zip(res["ids"][0], res["distances"][0])]


def top_similarity(query):
    return dense_search(query, k=1)[0][1]


# ------------------------------------------------------------------ (b) BM25
def tokenize(text):
    """Split on anything that is not a letter or digit: 'ZPOL-GC-04' -> ['zpol', 'gc', '04']."""
    return re.findall(r"[a-z0-9]+", text.lower())


@functools.lru_cache(maxsize=1)
def _bm25():
    from rank_bm25 import BM25Okapi
    return BM25Okapi([tokenize(d["indexed"]) for d in load_corpus()])


def bm25_search(query, k=TOP_K):
    """[(doc_id, BM25 score)] for documents with a positive score, best first (ties: corpus order)."""
    scores = _bm25().get_scores(tokenize(query))
    docs = load_corpus()
    order = sorted(range(len(docs)), key=lambda j: (-scores[j], j))
    return [(docs[j]["doc_id"], float(scores[j])) for j in order if scores[j] > 0][:k]


# ------------------------------------------------------------------ (c) hybrid with reciprocal rank fusion
def hybrid_search(query, k=TOP_K):
    """score = 1/(60 + dense rank) + 1/(60 + BM25 rank), over the top 10 of each (ranks start at 1)."""
    fused = {}
    for ranking in (dense_search(query, TOP_K), bm25_search(query, TOP_K)):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    order = {d["doc_id"]: j for j, d in enumerate(load_corpus())}
    return sorted(fused.items(), key=lambda kv: (-kv[1], order[kv[0]]))[:k]


# ------------------------------------------------------------------ (d) hybrid re-ranked by a cross-encoder
@functools.lru_cache(maxsize=1)
def cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(CROSS_ENCODER, device="cpu")


def rerank_search(query, k=TOP_K):
    cands = [doc_id for doc_id, _ in hybrid_search(query, TOP_K)]
    text = {d["doc_id"]: d["indexed"] for d in load_corpus()}
    scores = cross_encoder().predict([(query, text[c]) for c in cands])
    return sorted(zip(cands, map(float, scores)), key=lambda kv: -kv[1])[:k]


RETRIEVERS = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search, "hybrid+rerank": rerank_search}


def doc_text(doc_id):
    return next(d["indexed"] for d in load_corpus() if d["doc_id"] == doc_id)
