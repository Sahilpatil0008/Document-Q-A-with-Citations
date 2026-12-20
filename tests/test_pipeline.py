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
