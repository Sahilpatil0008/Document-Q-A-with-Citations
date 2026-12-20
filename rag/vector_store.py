"""Step 3: embed chunks and store them in Chroma; hybrid (embedding + BM25) search.

Embeddings use Chroma's built-in all-MiniLM-L6-v2 ONNX model: free, runs on CPU,
no API key. It reads at most ~256 word-pieces per chunk, so very large chunks
are partly ignored when embedding (the eval shows the effect).
"""
from dataclasses import dataclass

import chromadb
import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from .bm25 import BM25
from .chunker import Chunk

class FastMiniLM(ONNXMiniLM_L6_V2):
    """Chroma's MiniLM, but each batch is padded to its longest text instead of always 256 tokens.

    Mean pooling uses the attention mask, so vectors are the same; short sentences embed much faster.
    """

    def _forward(self, documents: list[str], batch_size: int = 32) -> np.ndarray:
        tok = self.tokenizer
        tok.enable_truncation(max_length=256)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")  # pad to longest in batch
        out = []
        for i in range(0, len(documents), batch_size):
            enc = tok.encode_batch(documents[i : i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            hidden = self.model.run(None, {"input_ids": ids, "attention_mask": mask,
                                           "token_type_ids": np.zeros_like(ids)})[0]
            m = mask[..., None].astype(np.float32)
            emb = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out.append((emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32))
        return np.concatenate(out)


_EMBEDDER = None
_CACHE: dict[str, np.ndarray] = {}
_CACHE_MAX = 50_000


def embedder() -> FastMiniLM:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = FastMiniLM(preferred_providers=["CPUExecutionProvider"])
    return _EMBEDDER


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length embeddings (dot product = cosine similarity), cached per text."""
    missing = list(dict.fromkeys(t for t in texts if t not in _CACHE))
    if missing:
        if len(_CACHE) > _CACHE_MAX:
            _CACHE.clear()
        vecs = np.asarray(embedder()(missing), dtype=np.float32)
        vecs /= np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9, None)
        _CACHE.update(zip(missing, vecs))
    return np.stack([_CACHE[t] for t in texts])


@dataclass
class Retrieved:
    text: str
    source: str
    page: int
    score: float  # cosine similarity between question and chunk (max 1.0)
    keyword_score: float = 0.0  # BM25


class VectorStore:
    def __init__(self, persist_dir: str | None = "chroma_db", collection: str = "docs"):
        self.client = chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
        self.name = collection
        self.collection = self._open()
        self._cache_key, self._cache = None, None

    def _open(self):
        return self.client.get_or_create_collection(
            name=self.name, metadata={"hnsw:space": "cosine"}, embedding_function=embedder()
        )

    # ---------- write ----------
    def add(self, chunks: list[Chunk], batch_size: int = 256) -> int:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[{"source": c.source, "page": c.page, "chunk_index": c.chunk_index} for c in batch],
            )
        self._cache_key = None
        return len(chunks)

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})
        self._cache_key = None

    def reset(self) -> None:
        self.client.delete_collection(self.name)
        self.collection = self._open()
        self._cache_key = None

    # ---------- read ----------
    def count(self) -> int:
        return self.collection.count()

    def sources(self) -> list[str]:
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted({m["source"] for m in metas})

    def _all(self):
        """All chunks + a BM25 index, cached until the collection changes."""
        key = self.count()
        if self._cache_key != key:
            data = self.collection.get(include=["documents", "metadatas", "embeddings"])
            emb = np.asarray(data["embeddings"], dtype=np.float32)
            emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)
            self._cache = {"docs": data["documents"], "metas": data["metadatas"], "emb": emb,
                           "bm25": BM25(data["documents"])}
            self._cache_key = key
        return self._cache

    def bm25(self) -> BM25:
        return self._all()["bm25"]

    def search(self, query: str, k: int = 4, candidates: int = 20) -> list[Retrieved]:
        """Hybrid search: rank by embeddings and by BM25, merge with reciprocal rank fusion."""
        if self.count() == 0:
            return []
        c = self._all()
        dense = c["emb"] @ embed([query])[0]
        keyword = np.asarray(c["bm25"].scores(query))
        n = min(candidates, len(dense))
        rrf = np.zeros(len(dense))
        for scores in (dense, keyword):
            order = np.argsort(-scores)[:n]
            for rank, idx in enumerate(order):
                rrf[idx] += 1 / (60 + rank)
        top = np.argsort(-rrf)[:k]
        return [
            Retrieved(text=c["docs"][i], source=c["metas"][i]["source"], page=int(c["metas"][i]["page"]),
                      score=float(dense[i]), keyword_score=float(keyword[i]))
            for i in top
        ]
