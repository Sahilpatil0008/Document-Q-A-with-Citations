"""Ties the steps together: ingest PDFs, retrieve, answer with citations, refuse, log.

Everything runs locally: no API key, no per-query cost.
"""
import json
import re
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .answerer import IDK, Evidence, ExtractiveAnswerer
from .chunker import chunk_pages
from .config import Settings
from .generator import build_messages, fix_names, parse
from .pdf_loader import Page, load_pdf, load_pdf_bytes
from .text import split_sentences
from .vector_store import Retrieved, VectorStore, embed

# messages -> generated text. Any local or hosted chat model fits; the Space uses Qwen2.5 on ZeroGPU.
Generate = Callable[[list[dict]], str]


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
    mode: str = "extractive"  # "generative" when an LLM wrote the answer


class DocQA:
    def __init__(self, settings: Settings | None = None, store: VectorStore | None = None,
                 log_path: str | None = "logs/queries.jsonl", generate: Generate | None = None):
        self.s = settings or Settings()
        self.generate = generate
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
        if self.generate is not None:
            try:
                return self.ask_generative(question)
            except Exception as e:  # GPU busy / quota used up: answer by quoting instead of failing
                traceback.print_exc()
                ans = self.ask_extractive(question)
                ans.mode = f"extractive (model unavailable: {type(e).__name__})"
                return ans
        return self.ask_extractive(question)

    def ask_extractive(self, question: str) -> Answer:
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

    # ---------- generative mode ----------
    def context(self, question: str) -> list[Retrieved]:
        """Retrieved chunks plus the opening chunk of each document they come from.

        The first page holds the title, authors and organisation, which questions like
        "what is the title?" need but rarely match by similarity.
        """
        chunks = self.retrieve(question, self.s.llm_top_k)
        sections = self.store.section(question)
        ids = {(s.source, s.page, s.text) for s in sections}
        chunks = sections + [c for c in chunks if (c.source, c.page, c.text) not in ids]
        chunks = chunks[: self.s.llm_top_k + 2]
        seen = {(c.source, c.page) for c in chunks}
        headers = []
        for src in dict.fromkeys(c.source for c in chunks):
            h = self.store.first_chunk(src)
            if h and (h.source, h.page) not in seen:
                headers.append(h)
                seen.add((h.source, h.page))
        return headers[:3] + chunks

    def ask_generative(self, question: str) -> Answer:
        t0 = time.perf_counter()
        passages = self.context(question)
        t1 = time.perf_counter()
        gen = parse(self.generate(build_messages(question, passages)), len(passages)) if passages else None
        t2 = time.perf_counter()

        citations: list[Citation] = []
        text, confidence = IDK, 0.0
        if gen and not gen.refused:
            gen.text = fix_names(gen.text, passages)
            used = gen.used or [self._closest_passage(gen.text, passages)]
            renumber = {}
            for i in used:
                p = passages[i - 1]
                cit = next((c for c in citations if (c.source, c.page) == (p.source, p.page)), None)
                if cit is None:
                    cit = Citation(len(citations) + 1, p.source, p.page, "")
                    citations.append(cit)
                renumber[i] = cit.n
            text = re.sub(r"\[(\d+)\]", lambda m: f"[{renumber.get(int(m.group(1)), '')}]", gen.text)
            text = re.sub(r"\[\]", "", text)
            text = re.sub(r"(\[\d+\])(?:\1)+", r"\1", text)  # [1][1] -> [1]
            if not gen.used:
                text = f"{text} [1]"
            # Quote = the sentence on each cited page closest to the answer (used for highlighting)
            sims = []
            for cit in citations:
                pages = [p for i, p in enumerate(passages, 1) if i in renumber and renumber[i] == cit.n]
                cit.quote, sim = self._best_quote(gen.text, pages)
                sims.append(sim)
            confidence = float(max(sims)) if sims else 0.0

        ans = Answer(
            question=question,
            answer=text,
            refused=not citations,
            confidence=confidence,
            citations=citations,
            retrieved=passages,
            retrieval_ms=(t1 - t0) * 1000,
            answer_ms=(t2 - t1) * 1000,
            total_ms=(t2 - t0) * 1000,
            mode="generative",
        )
        self._log(ans)
        return ans

    @staticmethod
    def _closest_passage(answer: str, passages: list[Retrieved]) -> int:
        v = embed([answer] + [p.text for p in passages])
        return int(np.argmax(v[1:] @ v[0])) + 1

    @staticmethod
    def _best_quote(answer: str, passages: list[Retrieved]) -> tuple[str, float]:
        answer = re.sub(r"\s*\[\d+\]", "", answer)
        sents = [s for p in passages for s in split_sentences(p.text) if len(s.split()) >= 2]
        if not sents:
            return passages[0].text[:200], 0.0
        v = embed([answer] + sents)
        sims = v[1:] @ v[0]
        best = int(np.argmax(sims))
        return sents[best], float(sims[best])

    def _log(self, ans: Answer) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {k: v for k, v in asdict(ans).items() if k != "retrieved"}
        row["top_scores"] = [round(c.score, 3) for c in ans.retrieved]
        row["ts"] = time.time()
        with self.log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
