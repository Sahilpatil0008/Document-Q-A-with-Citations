"""Steps 4-6 without an LLM: extractive answering.

The answer is made of the best-matching sentences from the retrieved chunks,
copied word for word, so it can only contain what the documents say. Each
sentence is cited with its file and page.

Sentence score = 0.5 * embedding similarity to the question (sentence + its section heading)
               + 0.5 * share of the question's keywords (IDF-weighted, so rare words count more)
                       found in the sentence, its heading or the file name
               + a small bonus when a "how many / when / how long" question meets a sentence with a number,
                 and a bigger one for "how many members" -> "412,000 members" (number next to the focus word).
Refusal: confidence combines the best sentence score with how well its chunk covers the question;
below the threshold the answer is "I don't know".
"""
import re
from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .text import split_sentences, term_in, tokenize
from .vector_store import Retrieved, embed

IDK = "I don't know — the uploaded documents don't contain this information."

_NUMERIC_Q = re.compile(r"^\s*(how (many|much|long|often|far|old|quickly|soon)|when|what (year|date|time|percent))", re.I)
_HAS_NUMBER = re.compile(r"\d")
_BULLET = re.compile(r"^\s*([-•*]|\d+[.)])\s+")


@dataclass
class Evidence:
    text: str  # sentence(s) copied from the document
    chunk: int  # 1-based index into the retrieved chunks
    score: float


@dataclass
class _Candidate:
    chunk: int
    text: str  # what is shown in the answer
    context: str  # what is embedded: the section heading + the shown text
    keywords: str  # what keyword coverage is checked against: file name + context


def coverage(question_terms: list[str], text: str, bm25: BM25, focus: str | None = None) -> float:
    """IDF-weighted share of question keywords present in text (0..1). The focus word counts triple."""
    if not question_terms:
        return 0.0
    present = set(tokenize(text))

    def w(t):
        return bm25.idf_of(t) * (3 if t == focus else 1)

    return sum(w(t) for t in question_terms if term_in(t, present)) / sum(w(t) for t in question_terms)


def focus_term(question: str) -> str | None:
    """The thing asked about in 'how many members ...' / 'how much money ...'."""
    m = re.search(r"how (many|much) ([a-z][a-z-]*)", question.lower())
    if m:
        terms = tokenize(m.group(2))
        return terms[0] if terms else None
    return None


def number_next_to(term: str, text: str) -> bool:
    """'412,000 members', '27 days' -> a number directly followed by the focus term."""
    words = tokenize(re.sub(r"[^\w\s.,]", " ", text))
    return any(w[0].isdigit() and any(term_in(term, {x}) for x in words[i + 1 : i + 2])
               for i, w in enumerate(words))


def _is_heading(sent: str) -> bool:
    """'Leave and time off', 'Technical specifications:' or an inline label like 'Hotels.'"""
    words = sent.split()
    if _BULLET.match(sent):
        return False
    if not sent.endswith((".", "!", "?", ")", ":")) and len(words) <= 8:
        return True
    return len(words) <= 3 and sent.endswith((".", ":")) and not any(ch.isdigit() for ch in sent)


def _candidates(chunk_no: int, text: str, source: str) -> list[_Candidate]:
    # The file name says what every sentence is about ("greenfield annual report 2025").
    doc_words = re.sub(r"\.pdf$|[_\-]+", " ", source, flags=re.I)
    sents = split_sentences(text)
    out, heading = [], ""
    for i, sent in enumerate(sents):
        if _is_heading(sent):
            heading = sent  # context for the sentences below it, never an answer on its own
            continue
        shown = sent
        # "E2 - Leak detected." or "Filter replacement schedule:" -> also show the next sentence
        if (sent.endswith(":") or (len(sent.split()) < 6 and not _BULLET.match(sent))) and i + 1 < len(sents) and not _is_heading(sents[i + 1]):
            shown = f"{sent} {sents[i + 1]}"
        context = f"{heading} {shown}".strip()
        out.append(_Candidate(chunk_no, shown, context, f"{doc_words} {context}"))
    return out


class ExtractiveAnswerer:
    def __init__(self, min_confidence: float = 0.40, max_sentences: int = 2, keep_ratio: float = 0.95):
        self.min_confidence = min_confidence
        self.max_sentences = max_sentences
        self.keep_ratio = keep_ratio

    def answer(self, question: str, chunks: list[Retrieved], bm25: BM25) -> tuple[list[Evidence], float]:
        """Returns (evidence sentences, confidence). Empty evidence means "I don't know"."""
        q_terms = list(dict.fromkeys(tokenize(question)))
        cands = [c for i, ch in enumerate(chunks, start=1) for c in _candidates(i, ch.text, ch.source)]
        if not cands:
            return [], 0.0

        vecs = embed([question] + [c.context for c in cands])
        sims = vecs[1:] @ vecs[0]
        wants_number = bool(_NUMERIC_Q.search(question))
        focus = focus_term(question)
        scored = []
        for c, sim in zip(cands, sims):
            s = 0.5 * float(sim) + 0.5 * coverage(q_terms, c.keywords, bm25, focus)
            if wants_number and _HAS_NUMBER.search(c.text):
                s += 0.05
            if focus and number_next_to(focus, c.text):
                s += 0.15
            scored.append(Evidence(c.text, c.chunk, s))
        scored.sort(key=lambda e: -e.score)
        best = scored[0]

        chunk = chunks[best.chunk - 1]
        confidence = min(1.0, 0.5 * best.score + 0.5 * coverage(q_terms, chunk.text, bm25, focus))
        if confidence < self.min_confidence:
            return [], confidence

        picked = [best]
        for e in scored[1:]:
            if len(picked) >= self.max_sentences or e.score < self.keep_ratio * best.score:
                break
            if e.text not in best.text and best.text not in e.text:
                picked.append(e)
        return picked, confidence


def relevance(question: str, answer: str) -> float:
    """Cosine similarity between question and answer embeddings (used by the eval)."""
    q, a = embed([question, answer])
    return float(np.dot(q, a))
