"""Small text helpers: tokenizing, stemming, stop words and sentence splitting."""
import re

STOPWORDS = set("""
a an the and or but if then else of to in on at by for with from into onto about as is are was were be been being
do does did done doing have has had having can could should would may might must shall will
i me my we our you your he she it its they them their this that these those there here
what which who whom whose when where why how much many any some all each every no not
up down out over under again further once than too very so just also only own same such
per via within without between during before after above below
tell please give show explain describe
""".split())


def stem(word: str) -> str:
    """Light suffix stripping so word forms match: replace/replaced/replacing -> replac."""
    if word[0].isdigit():
        return word
    for suffix in ("ments", "ment", "ings", "ing", "ies", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def term_in(term: str, tokens: set[str]) -> bool:
    """Exact match, or prefix match for longer words (member ~ membership)."""
    if term in tokens:
        return True
    return len(term) >= 5 and any(t.startswith(term) or (len(t) >= 5 and term.startswith(t)) for t in tokens)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens (keeps numbers like 4.5 and 412,000), stemmed, no stop words."""
    words = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_BULLET = re.compile(r"^\s*([-•*]|\d+[.)])\s+")


def _paragraphs(text: str) -> list[str]:
    """Rebuild paragraphs from PDF lines. Bullets and short headings stand alone."""
    paras, current = [], []
    for raw in text.splitlines():
        line = raw.strip()
        standalone = bool(_BULLET.match(line)) or (0 < len(line) < 60 and not line.endswith((".", ",", ";")))
        if not line or standalone:
            if current:
                paras.append(" ".join(current))
                current = []
            if line:
                paras.append(line)
            continue
        current.append(line)
        if line.endswith((".", "!", "?")) and len(line) < 60:  # short final line ends the paragraph
            paras.append(" ".join(current))
            current = []
    if current:
        paras.append(" ".join(current))
    return paras


_ABBREV = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|No|Nos|Fig|Figs|Eq|Vol|pp|al|approx|Dept|Univ|Inc|Ltd|Co|Corp)"
    r"|\b(?:e\.g|i\.e)|\b[A-Z])\.$"
)


def split_sentences(text: str) -> list[str]:
    """Sentences; does not break after abbreviations like 'Prof.', 'Dr.', 'e.g.' or initials ('S. L. Lahudkar')."""
    out = []
    for para in _paragraphs(text):
        pieces = _SENT_END.split(re.sub(r"\s+", " ", para))
        merged: list[str] = []
        for piece in pieces:
            if merged and _ABBREV.search(merged[-1]):
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        out.extend(m.strip() for m in merged if len(m.strip()) > 2)
    return out
