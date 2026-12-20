import uuid
from pathlib import Path

import pytest

from rag.answerer import IDK, focus_term, number_next_to
from rag.chunker import approx_tokens, chunk_pages
from rag.config import Settings
from rag.pdf_loader import Page, load_pdf
from rag.pipeline import DocQA
from rag.text import split_sentences, stem, tokenize
from rag.vector_store import VectorStore

SAMPLE = Path(__file__).parent.parent / "eval" / "sample_docs"


@pytest.fixture(scope="module")
def qa() -> DocQA:
    qa = DocQA(Settings(), store=VectorStore(None, f"t_{uuid.uuid4().hex[:8]}"), log_path=None)
    for pdf in SAMPLE.glob("*.pdf"):
        qa.ingest_file(pdf)
    return qa


def test_chunks_keep_metadata_and_overlap():
    words = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_pages([Page("a.pdf", 3, words)], chunk_tokens=100, overlap_tokens=20)
    assert len(chunks) > 1
    assert all(c.source == "a.pdf" and c.page == 3 for c in chunks)
    assert chunks[0].text.split()[-15:] == chunks[1].text.split()[:15]  # ~15 words of overlap
    assert all(approx_tokens(c.text) <= 100 for c in chunks)
    assert chunks[-1].text.split()[-1] == "w999"


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_pages([Page("a.pdf", 1, "x y z")], chunk_tokens=10, overlap_tokens=10)


def test_pdf_loader_reads_pages():
    pages = load_pdf(SAMPLE / "aquaflow_x200_manual.pdf")
    assert [p.page for p in pages] == [1, 2, 3, 4, 5]
    assert "E2" in pages[3].text


def test_text_helpers():
    assert stem("replaced") == stem("replace") == stem("replacing")
    assert "412,000" in tokenize("We have 412,000 members")
    sents = split_sentences("Specs:\n- Tank: 4.5 liters\n- Weight: 9 kg\nIt is small. It is quiet.")
    assert "- Tank: 4.5 liters" in sents and "It is quiet." in sents
    assert focus_term("How many members did we have?") == "member"
    assert number_next_to("member", "Membership grew to 412,000 members.")
    assert not number_next_to("member", "a dividend of 4.5 percent on member shares")


def test_answer_quotes_document_and_cites_page(qa):
    ans = qa.ask("How many days of paid annual leave do full-time employees get?")
    assert not ans.refused
    assert "27 days" in ans.answer and "[1]" in ans.answer
    c = ans.citations[0]
    assert (c.source, c.page) == ("nimbus_employee_handbook.pdf", 2)
    page_text = " ".join(load_pdf(SAMPLE / c.source)[c.page - 1].text.split())
    assert c.quote in page_text  # the answer is copied word for word from the cited page
    assert ans.cost_usd == 0


@pytest.mark.parametrize("q", [
    "Who won the 2022 FIFA World Cup?",
    "What is Nimbus Robotics' stock ticker symbol?",
    "Does the AquaFlow X200 support Wi-Fi or a smartphone app?",
])
def test_unanswerable_says_i_dont_know(qa, q):
    ans = qa.ask(q)
    assert ans.refused and ans.answer == IDK and ans.citations == []


def test_empty_index_refuses():
    qa = DocQA(Settings(), store=VectorStore(None, f"e_{uuid.uuid4().hex[:6]}"), log_path=None)
    assert qa.ask("anything").refused


def test_query_is_fast(qa):
    qa.ask("warm up")
    ans = qa.ask("What does error code E2 mean?")
    assert ans.total_ms < 1000


def test_sentence_split_keeps_abbreviations():
    s = split_sentences("Guided by Prof. Dr. A. Mir, e.g. weekly. Next sentence here.")
    assert s == ["Guided by Prof. Dr. A. Mir, e.g. weekly.", "Next sentence here."]


def test_generative_mode_cites_pages_and_refuses():
    from rag.generator import parse

    pages = [
        Page("r.pdf", 1, "SMART CAMPUS PORTAL\nA Project Report\nSubmitted by Asha Rao"),
        Page("r.pdf", 2, "CONTENTS\n1 Introduction\n2 Design\n3 Results\n4 Future Scope\n5 References"),
        Page("r.pdf", 9, "4. Future Scope\nThe portal will add a mobile app and offline attendance in the next phase."),
    ]
    import re

    def fake(messages):  # stands in for the LLM: cites the passage that mentions the mobile app
        blocks = re.split(r"\n\n(?=\[\d+\] \()", messages[-1]["content"])
        n = next(re.match(r"\W*\[(\d+)\]", b).group(1) for b in blocks if "mobile app" in b)
        return f"The portal will add a mobile app [{n}]."

    qa = DocQA(Settings(), store=VectorStore(None, f"g_{uuid.uuid4().hex[:8]}"), log_path=None, generate=fake)
    qa.ingest_pages(pages)
    ctx = qa.context("What is the future scope?")
    assert 1 in [c.page for c in ctx]  # the title page is always included
    assert 9 in [c.page for c in ctx]  # the section itself, not only the table of contents
    ans = qa.ask("What is the future scope?")
    assert not ans.refused and ans.mode == "generative"
    cited = {c.page for c in ans.citations}
    assert cited and cited <= {c.page for c in ctx}
    assert ans.answer.endswith("[1].") and "mobile app" in ans.citations[0].quote

    qa.generate = lambda m: "I don't know."
    assert qa.ask("Who won the World Cup?").answer == IDK
    assert parse("Fact [1][9].", 2).used == [1]


def test_fix_names_restores_passage_spelling():
    from rag.generator import fix_names
    from rag.vector_store import Retrieved

    p = [Retrieved("Submitted by YASH PRADIP KUTAL at JSPM University", "r.pdf", 1, 0.0)]
    assert fix_names("Yash Pradip Kotal, JSPM University, using Java", p) == "Yash Pradip Kutal, JSPM University, using Java"


def test_attribute_fixes_wrong_citation_numbers():
    from rag.generator import attribute
    from rag.vector_store import Retrieved

    p = [Retrieved("CONTENTS 1 Objectives 2 Scope", "r.pdf", 7, 0.0),
         Retrieved("A report on SMART CAMPUS PORTAL submitted by Asha Rao", "r.pdf", 1, 0.0)]
    text, used = attribute("Key points:\nThe title is SMART CAMPUS PORTAL. [1]", p)
    assert text == "Key points:\nThe title is SMART CAMPUS PORTAL [2]." and used == [2]


def test_spelling_correction_uses_document_words():
    from rag.text import correct_spelling

    vocab = {"title": 3, "project": 9, "guide": 2, "objectives": 4}
    assert correct_spelling("wat is titel of projct", vocab) == "what is title of project"
    assert correct_spelling("who won the world cup", vocab) == "who won the world cup"


def test_attribute_keeps_titles_with_names():
    from rag.generator import attribute
    from rag.vector_store import Retrieved

    p = [Retrieved("Guided by Prof. Dr. Waseem Mir", "r.pdf", 1, 0.0)]
    assert attribute("The guide is Prof. Dr. Waseem Mir. [1]", p)[0] == "The guide is Prof. Dr. Waseem Mir [1]."


def test_spelling_correction_keeps_real_words():
    from rag.text import correct_spelling
    from rag.vector_store import english_words

    vocab = {"manual": 12, "title": 3, "project": 9}
    q = correct_spelling("how many days of annual leave? titel of projct", vocab, english_words())
    assert q == "how many days of annual leave? title of project"
