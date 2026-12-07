"""Rebuild the persisted Chroma collection of the help-centre corpus (chroma_store/ is git-ignored).

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
"""
import numpy as np

from app.retrieval import (CHROMA_DIR, COLLECTION, EMBED_DIM, EMBED_MODEL, build_index, dense_search,
                           load_corpus)

col, vectors = build_index()
norms = np.linalg.norm(vectors, axis=1)
print(f"[D-index] model {EMBED_MODEL}: {vectors.shape[0]} vectors x {vectors.shape[1]} dims "
      f"(asserted {EMBED_DIM}); |v| min {norms.min():.8f} max {norms.max():.8f} (asserted 1 +/- 1e-6)")
print(f"[D-index] collection '{COLLECTION}' in {CHROMA_DIR}/: count={col.count()}, "
      f"space={col.configuration['hnsw']['space']}")
q = "How long does a refund take?"
hits = dense_search(q, k=3, where={"category": "RF"})
print(f"[D-index] metadata-filtered query (where category == 'RF'): {q!r}")
for doc_id, sim in hits:
    print(f"[D-index]   {doc_id}  similarity={sim:.4f}")
print(f"[D-index] DONE - {col.count()} documents indexed ({len(load_corpus())} in the corpus)")
