"""Step 3: embed chunks and store them in Chroma; hybrid (embedding + BM25) search.

Embeddings use Chroma's built-in all-MiniLM-L6-v2 ONNX model: free, runs on CPU,
no API key. It reads at most ~256 word-pieces per chunk, so very large chunks
are partly ignored when embedding (the eval shows the effect).
"""
import re
import threading
from dataclasses import dataclass

import chromadb
import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from .bm25 import BM25
from .chunker import Chunk
from collections import Counter

from .text import correct_spelling, term_in, tokenize

# Words that say how to ask, not what to find; heading numbering like "chapter 6"
_GENERIC = {stem for w in "project report document paper section chapter detail details list main give brief summary "
            "summarize summarise summarization overview explain describe elaborate write short key point points "
            "mention mentioned used use tell".split() for stem in tokenize(w)}
_NUMBERING = {"chapter", "section", "part", "unit"}


def _toc_like(text: str) -> bool:
    """Table of contents / list of figures: mostly short lines and no running prose."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 6:
        return False
    if any(len(l.split()) >= 14 for l in lines):
        return False
    short = sum(len(l.split()) <= 10 for l in lines)
    return short / len(lines) > 0.8


# The tokenizer and ONNX session are shared; web servers call them from several threads at once
_EMBED_LOCK = threading.RLock()


class FastMiniLM(ONNXMiniLM_L6_V2):
    """Chroma's MiniLM, but each batch is padded to its longest text instead of always 256 tokens.

    Mean pooling uses the attention mask, so vectors are the same; short sentences embed much faster.
    """

    def _forward(self, documents: list[str], batch_size: int = 32) -> np.ndarray:
        with _EMBED_LOCK:
            return self._forward_unlocked(documents, batch_size)

    def _forward_unlocked(self, documents: list[str], batch_size: int) -> np.ndarray:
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
_ENGLISH: frozenset | None = None


def english_words() -> frozenset:
    """~22k common English words: the whole-word entries of MiniLM's tokenizer vocabulary."""
    global _ENGLISH
    if _ENGLISH is None:
        _ENGLISH = frozenset(w for w in embedder().tokenizer.get_vocab() if w.isalpha() and w.islower())
    return _ENGLISH
_CACHE: dict[str, np.ndarray] = {}
_CACHE_MAX = 50_000


def embedder() -> FastMiniLM:
    global _EMBEDDER
    with _EMBED_LOCK:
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
            vocab = Counter(w for d in data["documents"] for w in re.findall(r"[a-z]{3,}", d.lower()))
            self._cache = {"docs": data["documents"], "metas": data["metadatas"], "emb": emb,
                           "bm25": BM25(data["documents"]), "vocab": vocab}
            self._cache_key = key
        return self._cache

    def bm25(self) -> BM25:
        return self._all()["bm25"]

    def correct(self, question: str) -> str:
        """The question with typos fixed against the indexed documents' vocabulary."""
        if self.count() == 0:
            return question
        return correct_spelling(question, self._all()["vocab"], english_words())

    def opening(self, source: str, n: int = 2) -> list[Retrieved]:
        """The first `n` chunks of a document, in reading order."""
        c = self._all()
        idx = [i for i, m in enumerate(c["metas"]) if m["source"] == source]
        idx.sort(key=lambda i: (int(c["metas"][i]["page"]), int(c["metas"][i].get("chunk_index", 0))))
        return [Retrieved(text=c["docs"][i], source=source, page=int(c["metas"][i]["page"]), score=0.0)
                for i in idx[:n]]

    def first_chunk(self, source: str) -> Retrieved | None:
        """The first chunk of a document's first page with text: title, authors, organisation."""
        c = self._all()
        best = None
        for i, m in enumerate(c["metas"]):
            if m["source"] == source:
                key = (int(m["page"]), int(m.get("chunk_index", 0)))
                if best is None or key < best[0]:
                    best = (key, i)
        if best is None:
            return None
        i = best[1]
        return Retrieved(text=c["docs"][i], source=source, page=int(c["metas"][i]["page"]), score=0.0)

    def section(self, query: str, sources: list[str] | None = None, max_sections: int = 2,
                follow: int = 1) -> list[Retrieved]:
        """Chunks under a heading that names what the question asks for ("future scope", "abstract").

        Similarity search often prefers the table of contents for such questions, because it repeats
        the heading words without the content, so TOC-like chunks are skipped here.
        Returns the chunk holding each matching heading plus `follow` chunks after it.
        """
        q = {t for t in tokenize(query) if t not in _GENERIC}
        if not q:
            return []
        c = self._all()
        order = sorted(range(len(c["docs"])), key=lambda i: (c["metas"][i]["source"], int(c["metas"][i]["page"]),
                                                             int(c["metas"][i].get("chunk_index", 0))))
        hits = []  # (extra heading words, position in order)
        for pos, i in enumerate(order):
            m = c["metas"][i]
            if sources and m["source"] not in sources:
                continue
            text = c["docs"][i]
            if _toc_like(text):
                continue
            for line in text.splitlines():
                line = line.strip()
                words = line.split()
                if not words or len(words) > 8 or line.endswith((".", ",", ";")):
                    continue
                terms = set(tokenize(line)) - _NUMBERING
                if terms and all(term_in(t, terms) for t in q):
                    hits.append((len(terms) - len(q), pos))
                    break
        out, taken = [], set()
        for _, pos in sorted(hits)[:max_sections]:
            first = c["metas"][order[pos]]
            for j in order[pos : pos + 1 + follow]:
                m = c["metas"][j]
                if m["source"] != first["source"] or j in taken:
                    continue
                taken.add(j)
                out.append(Retrieved(text=c["docs"][j], source=m["source"], page=int(m["page"]), score=0.0))
        return out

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
