"""Step 3: embed chunks and store them in Chroma (local, persistent).

Embeddings use Chroma's built-in all-MiniLM-L6-v2 ONNX model: free, runs on
CPU, no extra API key. Note it reads at most ~256 word-pieces per chunk, so
very large chunks are partly ignored when embedding (the eval shows the effect).
"""
from dataclasses import dataclass

import chromadb

from .chunker import Chunk


@dataclass
class Retrieved:
    text: str
    source: str
    page: int
    score: float  # cosine similarity, higher is better (max 1.0)


class VectorStore:
    def __init__(self, persist_dir: str | None = "chroma_db", collection: str = "docs"):
        self.client = (
            chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
        )
        self.name = collection
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], batch_size: int = 256) -> int:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[{"source": c.source, "page": c.page, "chunk_index": c.chunk_index} for c in batch],
            )
        return len(chunks)

    def search(self, query: str, k: int = 4) -> list[Retrieved]:
        if self.count() == 0:
            return []
        res = self.collection.query(query_texts=[query], n_results=min(k, self.count()))
        out = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append(Retrieved(text=text, source=meta["source"], page=int(meta["page"]), score=1 - dist))
        return out

    def sources(self) -> list[str]:
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted({m["source"] for m in metas})

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(self.name)
        self.collection = self.client.get_or_create_collection(
            name=self.name, metadata={"hnsw:space": "cosine"}
        )
