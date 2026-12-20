"""Generative answers from an open model, grounded in numbered passages.

The model itself is passed in as a callable (messages -> text), so this module has no heavy imports:
on Hugging Face ZeroGPU the app plugs in a local Qwen2.5 model, and without a GPU the pipeline falls
back to extractive answers. No API key either way.
"""
import re
from dataclasses import dataclass

from .vector_store import Retrieved

SYSTEM = (
    "You answer questions using ONLY the numbered passages from the user's documents. "
    "Rules:\n"
    "1. Use only facts stated in the passages. Never use outside knowledge.\n"
    "2. After every sentence, cite the passage(s) it comes from, like [1] or [2][3].\n"
    "3. Be direct and concise: answer in 1-4 sentences, or a short bullet list when the answer is a list.\n"
    "4. Copy names, titles and numbers exactly as written in the passages.\n"
    "5. If the passages do not contain the answer, reply with exactly: I don't know."
)

_CITE = re.compile(r"\[(\d+)\]")


@dataclass
class Generated:
    text: str  # answer with [n] markers referring to passage numbers
    used: list[int]  # passage numbers cited, in order of first use
    refused: bool


def build_messages(question: str, passages: list[Retrieved]) -> list[dict]:
    blocks = []
    for i, p in enumerate(passages, start=1):
        text = re.sub(r"[ \t]+", " ", p.text).strip()
        blocks.append(f"[{i}] ({p.source}, page {p.page})\n{text}")
    user = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def is_refusal(text: str) -> bool:
    t = text.strip().lower().replace("’", "'")
    return not t or t.startswith("i don't know") or t.startswith("i do not know")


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
