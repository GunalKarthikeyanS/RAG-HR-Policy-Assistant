"""Hybrid search: keyword (BM25) + meaning (embeddings in ChromaDB), fused, then reranked."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import chromadb
import numpy as np
import ollama
from sentence_transformers import CrossEncoder

from . import config
from .ingest import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by can do for from has have how i if in is it its me my "
            "of on or so that the their them there this to was we what when where which who "
            "will with you your".split())


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    """Classic keyword ranking: rewards rare words that appear in both query and passage."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(_tokens(d)) for d in docs]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int) -> list[int]:
        q = _tokens(query)
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                if t in d:
                    tf = d[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            scores.append(s)
        return [i for i in np.argsort(scores)[::-1][:k] if scores[i] > 0]


def _embed(texts: list[str], kind: str) -> np.ndarray:
    # nomic-embed-text expects these task prefixes
    prefix = "search_query: " if kind == "query" else "search_document: "
    vecs = []
    for i in range(0, len(texts), 32):
        out = ollama.embed(model=config.EMBED_MODEL, input=[prefix + t for t in texts[i:i + 32]],
                           options={"num_gpu": config.NUM_GPU})
        vecs.extend(out["embeddings"])
    v = np.array(vecs, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)   # unit length: L2 distance ranks like cosine


class HybridIndex:
    def __init__(self, chunks: list[Chunk], source_bytes: bytes):
        self.chunks = chunks
        self.bm25 = BM25([f"{c.section} {c.text}" for c in chunks])

        # keyed by the file AND its passages, so any change to the parser rebuilds the index
        key = hashlib.sha1(source_bytes + "".join(c.text for c in chunks).encode()).hexdigest()[:16]
        client = chromadb.PersistentClient(path=config.INDEX_DIR)
        self.collection = client.get_or_create_collection(f"handbook_{key}")
        if self.collection.count() != len(chunks):
            if self.collection.count():
                client.delete_collection(self.collection.name)
                self.collection = client.get_or_create_collection(f"handbook_{key}")
            vectors = _embed([f"{c.section}\n{c.text}" for c in chunks], "document")
            self.collection.add(
                ids=[c.id for c in chunks],
                embeddings=vectors.tolist(),
                documents=[c.text for c in chunks],
                metadatas=[{"section": c.section, "page": c.page} for c in chunks],
            )
        self._by_id = {c.id: i for i, c in enumerate(chunks)}
        self._rerankers = {}

    def keyword_search(self, query: str, k: int) -> list[int]:
        return self.bm25.search(query, k)

    def vector_search(self, query: str, k: int) -> list[int]:
        q = _embed([query], "query")[0]
        res = self.collection.query(query_embeddings=[q.tolist()], n_results=min(k, len(self.chunks)))
        return [self._by_id[i] for i in res["ids"][0]]

    def hybrid_search(self, query: str, k: int) -> list[int]:
        """Reciprocal Rank Fusion: a passage ranked high by either method rises to the top."""
        fused = Counter()
        for ranking in (self.keyword_search(query, k), self.vector_search(query, k)):
            for rank, idx in enumerate(ranking):
                fused[idx] += 1 / (60 + rank)
        return [idx for idx, _ in fused.most_common(k)]

    def rerank(self, query: str, candidates: list[int], k: int,
               model: str = config.RERANK_MODEL) -> list[tuple[int, float]]:
        """A cross-encoder reads the question and each passage together: slower but sharper."""
        if model not in self._rerankers:
            self._rerankers[model] = CrossEncoder(model, device="cpu")
        pairs = [(query, f"{self.chunks[i].section}\n{self.chunks[i].text}") for i in candidates]
        scores = self._rerankers[model].predict(pairs)
        order = np.argsort(scores)[::-1][:k]
        return [(candidates[i], float(scores[i])) for i in order]

    def retrieve(self, query: str, mode: str = "hybrid+rerank", k: int = config.TOP_K) -> list[int]:
        """mode: 'keyword', 'vector', 'hybrid', 'hybrid+rerank' or 'hybrid+rerank-mini'."""
        if mode == "vector":
            return self.vector_search(query, k)
        if mode == "keyword":
            return self.keyword_search(query, k)
        candidates = self.hybrid_search(query, config.CANDIDATES)
        if mode == "hybrid":
            return candidates[:k]
        model = config.FAST_RERANK_MODEL if mode == "hybrid+rerank-mini" else config.RERANK_MODEL
        return [i for i, _ in self.rerank(query, candidates, k, model)]    
