"""Ties the steps together: ingest PDFs, retrieve, answer with citations, refuse, log.

Everything runs locally: no API key, no per-query cost.
"""
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .answerer import IDK, Evidence, ExtractiveAnswerer
from .chunker import chunk_pages
from .config import Settings
from .pdf_loader import Page, load_pdf, load_pdf_bytes
from .vector_store import Retrieved, VectorStore


@dataclass
class Citation:
    n: int  # citation number shown in the answer, e.g. [1]
    source: str
    page: int
    quote: str  # the exact sentence(s) taken from that page


@dataclass
class Answer:
    question: str
    answer: str
    refused: bool
    confidence: float
    citations: list[Citation]
    retrieved: list[Retrieved]
    retrieval_ms: float
    answer_ms: float
    total_ms: float
    cost_usd: float = 0.0  # always 0: no paid API


class DocQA:
    def __init__(self, settings: Settings | None = None, store: VectorStore | None = None,
                 log_path: str | None = "logs/queries.jsonl"):
        self.s = settings or Settings()
        self.store = store or VectorStore(self.s.persist_dir)
        self.log_path = Path(log_path) if log_path else None

    # ---------- ingestion ----------
    def ingest_pages(self, pages: list[Page]) -> int:
        return self.store.add(chunk_pages(pages, self.s.chunk_tokens, self.s.overlap_tokens))

    def ingest_file(self, path: str | Path) -> int:
        return self.ingest_pages(load_pdf(path))

    def ingest_bytes(self, data: bytes, name: str) -> int:
        self.store.delete_source(name)  # re-uploading a file replaces it
        return self.ingest_pages(load_pdf_bytes(data, name))

    # ---------- querying ----------
    def retrieve(self, question: str, k: int | None = None) -> list[Retrieved]:
        return self.store.search(question, k or self.s.top_k)

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        chunks = self.retrieve(question)
        t1 = time.perf_counter()

        evidence: list[Evidence] = []
        confidence = 0.0
        if chunks:
            answerer = ExtractiveAnswerer(self.s.min_confidence, self.s.max_sentences)
            evidence, confidence = answerer.answer(question, chunks, self.store.bm25())
        t2 = time.perf_counter()

        citations, parts = [], []
        for e in evidence:
            c = chunks[e.chunk - 1]
            # One citation number per (file, page)
            n = next((x.n for x in citations if (x.source, x.page) == (c.source, c.page)), None)
            if n is None:
                n = len(citations) + 1
                citations.append(Citation(n, c.source, c.page, e.text))
            else:
                cit = citations[n - 1]
                cit.quote = f"{cit.quote} {e.text}"
            parts.append(f"{e.text} [{n}]")

        ans = Answer(
            question=question,
            answer=" ".join(parts) if parts else IDK,
            refused=not parts,
            confidence=confidence,
            citations=citations,
            retrieved=chunks,
            retrieval_ms=(t1 - t0) * 1000,
            answer_ms=(t2 - t1) * 1000,
            total_ms=(t2 - t0) * 1000,
        )
        self._log(ans)
        return ans

    def _log(self, ans: Answer) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {k: v for k, v in asdict(ans).items() if k != "retrieved"}
        row["top_scores"] = [round(c.score, 3) for c in ans.retrieved]
        row["ts"] = time.time()
        with self.log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
