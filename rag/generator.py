"""Generative answers from an open model, grounded in numbered passages.

The model itself is passed in as a callable (messages -> text), so this module has no heavy imports.
The app plugs in Qwen2.5-Instruct running on the CPU with llama.cpp (rag/llm_cpu.py): no API key,
no GPU. Without a model the pipeline falls back to extractive answers.
"""
import re
from dataclasses import dataclass

from .text import _ABBREV, term_in, tokenize
from .vector_store import Retrieved

SYSTEM = (
    "You are a helpful assistant that answers questions about the user's documents. "
    "You are given numbered passages from those documents.\n"
    "Rules:\n"
    "1. Use ONLY facts written in the passages. Never add outside knowledge.\n"
    "2. Put the passage number in square brackets after each sentence or bullet, like [1] or [2][3].\n"
    "3. Answer any kind of question the passages support: facts, names, numbers, dates, lists, definitions, "
    "explanations, comparisons, step-by-step instructions or a summary. Use a short bullet list for lists.\n"
    "4. The question may contain spelling mistakes: work out what the user means.\n"
    "5. Copy names, titles and numbers exactly as written.\n"
    "6. Be clear and concise. Start with the answer itself, not with 'According to the passages'.\n"
    "7. If the passages do not contain the answer, reply with exactly: I don't know."
)

OVERVIEW_TASK = ("Give a short overview of the document(s) in 3-5 sentences: what kind of document it is, "
                 "its title, what it is about (the main idea, problem or purpose) and its key points.")

_CITE = re.compile(r"\[(\d+)\]")


@dataclass
class Generated:
    text: str  # answer with [n] markers referring to passage numbers
    used: list[int]  # passage numbers cited, in order of first use
    refused: bool


def build_messages(question: str, passages: list[Retrieved], corrected: str | None = None,
                   overview: bool = False) -> list[dict]:
    blocks = []
    for i, p in enumerate(passages, start=1):
        text = re.sub(r"[ \t]+", " ", p.text).strip()
        blocks.append(f"[{i}] ({p.source}, page {p.page})\n{text}")
    q = f"Question: {question}"
    if corrected and corrected.lower() != question.lower():
        q += f"\n(Spelling corrected: {corrected})"
    if overview:
        q += f"\nTask: {OVERVIEW_TASK}"
    user = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\n{q}\nAnswer:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


_REFUSAL = re.compile(
    r"i don'?t know|i do not know|(passages?|documents?|context|text) (do(es)? not|don'?t) "
    r"(contain|mention|provide|include|say|specify)|no (information|mention|details?) (about|on|regarding)|"
    r"not (mentioned|provided|specified|stated|available) in the")


def is_refusal(text: str) -> bool:
    """Small models refuse in many ways; treat a short answer that says so as "I don't know"."""
    t = text.strip().lower().replace("’", "'")
    if not t:
        return True
    return t.startswith(("i don't know", "i do not know")) or (len(t.split()) <= 40 and bool(_REFUSAL.search(t)))


def support(answer: str, passages: list[Retrieved]) -> float:
    """Share of the answer's content words that appear in the passages (catches outside knowledge)."""
    words = [w for w in tokenize(re.sub(r"\[\d+\]", " ", answer)) if not w.isdigit() or len(w) > 2]
    if not words:
        return 1.0
    vocab = set(tokenize(" ".join(p.text + " " + p.source for p in passages)))
    return sum(term_in(w, vocab) for w in words) / len(words)


def parse(text: str, n_passages: int) -> Generated:
    text = text.strip()
    if is_refusal(text):
        return Generated(text="", used=[], refused=True)
    used: list[int] = []
    for m in _CITE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_passages and n not in used:
            used.append(n)
    # Drop citation markers that point at passages that don't exist
    text = _CITE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_passages else "", text)
    return Generated(text=text, used=used, refused=False)


def _one_edit(a: str, b: str) -> bool:
    """True if a and b differ by exactly one substitution, insertion or deletion."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def fix_names(text: str, passages: list[Retrieved]) -> str:
    """Snap capitalised words the model misspelled back to the passage's spelling.

    Small models sometimes change a letter when they re-case a name ("KUTAL" -> "Kotal").
    Only words missing from the passages, 4+ letters long and one edit away from exactly one
    passage word are changed, keeping the answer's capitalisation style.
    """
    vocab: dict[str, str] = {}
    for p in passages:
        for w in re.findall(r"[A-Za-z]{4,}", p.text):
            vocab.setdefault(w.lower(), w)

    def repl(m: re.Match) -> str:
        w = m.group(0)
        low = w.lower()
        if low in vocab or not w[0].isupper():
            return w
        near = {v for v in vocab if v[0] == low[0] and _one_edit(low, v)}
        if len(near) != 1:
            return w
        fixed = near.pop()
        return fixed.upper() if w.isupper() else fixed.capitalize()

    return re.sub(r"\b[A-Za-z]{4,}\b", repl, text)


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*-])")


def attribute(text: str, passages: list[Retrieved]) -> tuple[str, list[int]]:
    """Cite each sentence with the passage that really contains its words.

    Small models often put the wrong number in brackets. For every sentence (or bullet), the passage
    covering most of its content words wins; the model's own number is kept when it is about as good.
    Returns the text with [n] passage numbers and the passage numbers used, in order.
    """
    vocabs = [set(tokenize(p.text + " " + p.source)) for p in passages]
    used: list[int] = []
    out_lines = []
    for line in text.splitlines():
        if not line.strip():
            out_lines.append(line)
            continue
        parts = []
        sents: list[str] = []
        for piece in _SENT.split(line):  # don't split after "Mr.", "Prof.", "Dr.", initials
            if sents and _ABBREV.search(_CITE.sub("", sents[-1]).rstrip()):
                sents[-1] += " " + piece
            else:
                sents.append(piece)
        for sent in sents:
            claimed = [int(n) for n in _CITE.findall(sent) if 1 <= int(n) <= len(passages)]
            body = _CITE.sub("", sent).rstrip()
            words = tokenize(body)
            if len(words) < 2 or body.endswith(":"):  # headings like "Key points:" need no citation
                parts.append(body)
                continue
            cover = [sum(term_in(w, v) for w in words) / len(words) for v in vocabs]
            best = max(range(len(passages)), key=lambda i: cover[i])
            keep = [n for n in claimed if cover[n - 1] >= 0.85 * cover[best]]
            nums = keep or [best + 1]
            for n in nums:
                if n not in used:
                    used.append(n)
            marks = "".join(f" [{n}]" for n in nums)
            end = re.search(r"[.!?]+[\"')]*$", body)
            parts.append(body[: end.start()] + marks + end.group(0) if end else body + marks)
        out_lines.append(" ".join(parts))
    return "\n".join(out_lines), used
