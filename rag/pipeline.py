"""Ties the steps together: ingest PDFs, retrieve, answer with citations, refuse, log."""
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .chunker import chunk_pages
from .config import Settings
from .llm import IDK, SYSTEM_PROMPT, ClaudeClient
from .pdf_loader import Page, load_pdf, load_pdf_bytes
from .vector_store import Retrieved, VectorStore


@dataclass
class Citation:
    n: int
    source: str
    page: int


@dataclass
class Answer:
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None
    citations: list[Citation]
    retrieved: list[Retrieved]
    retrieval_ms: float
    llm_ms: float
    total_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str | None = None
    extra: dict = field(default_factory=dict)


def build_context(chunks: list[Retrieved]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {c.source}, page {c.page})\n{c.text}" for i, c in enumerate(chunks, start=1)
    )


def parse_citations(text: str, chunks: list[Retrieved]) -> list[Citation]:
    seen, out = set(), []
    for m in re.finditer(r"\[(\d+)\]", text):
        n = int(m.group(1))
        if 1 <= n <= len(chunks) and n not in seen:
            seen.add(n)
            out.append(Citation(n=n, source=chunks[n - 1].source, page=chunks[n - 1].page))
    return out


class DocQA:
    def __init__(self, settings: Settings | None = None, store: VectorStore | None = None,
                 llm: ClaudeClient | None = None, log_path: str | None = "logs/queries.jsonl"):
        self.s = settings or Settings()
        self.store = store or VectorStore(self.s.persist_dir)
        self._llm = llm
        self.log_path = Path(log_path) if log_path else None

    @property
    def llm(self) -> ClaudeClient:
        if self._llm is None:  # created lazily so retrieval-only use needs no API key
            self._llm = ClaudeClient(self.s.model, self.s.effort, self.s.max_tokens)
        return self._llm

    # ---------- ingestion ----------
    def ingest_pages(self, pages: list[Page]) -> int:
        chunks = chunk_pages(pages, self.s.chunk_tokens, self.s.overlap_tokens)
        return self.store.add(chunks)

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
        retrieval_ms = (t1 - t0) * 1000

        best = max((c.score for c in chunks), default=0.0)
        if not chunks or best < self.s.min_score:
            # Refusal rule: weak evidence -> don't call the LLM at all (zero cost).
            reason = "no documents indexed" if not chunks else f"best retrieval score {best:.2f} < {self.s.min_score}"
            ans = Answer(question, IDK, True, reason, [], chunks, retrieval_ms, 0.0, retrieval_ms)
            self._log(ans)
            return ans

        user = f"Context passages:\n\n{build_context(chunks)}\n\nQuestion: {question}"
        result = self.llm.complete(SYSTEM_PROMPT, user)
        t2 = time.perf_counter()

        refused = result.text.lower().startswith("i don't know")
        ans = Answer(
            question=question,
            answer=IDK if refused else result.text,
            refused=refused,
            refusal_reason="model found no supporting evidence" if refused else None,
            citations=[] if refused else parse_citations(result.text, chunks),
            retrieved=chunks,
            retrieval_ms=retrieval_ms,
            llm_ms=(t2 - t1) * 1000,
            total_ms=(t2 - t0) * 1000,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=result.cost_usd,
            model=result.model,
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
