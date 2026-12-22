"""Semantic embeddings retrieval path (optional, Python-only).

Model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384-dim,
multilingual incl. Hebrew). Uses sentence-transformers if installed, else
fastembed (ONNX runtime of the same model). Neither is required for the
default TF-IDF/BM25 path or the static site.
"""
from __future__ import annotations
import numpy as np
from .rag import Chunk, load_corpus

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def embed_texts(texts: list[str]) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
        vecs = SentenceTransformer(MODEL).encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float64)
    except ImportError:
        from fastembed import TextEmbedding
        vecs = np.array(list(TextEmbedding(MODEL).embed(texts)), dtype=np.float64)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

class SemanticRetriever:
    """Cosine search over multilingual sentence embeddings."""
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks = chunks or load_corpus()
        docs = [f"{c.topic} {c.title} {c.keywords} {c.text}" for c in self.chunks]
        self.index = embed_texts(docs)
    def retrieve(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = embed_texts([query])[0]
        scores = self.index @ q
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]
