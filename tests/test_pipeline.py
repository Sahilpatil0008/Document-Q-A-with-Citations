from pathlib import Path

import pytest

from rag.chunker import approx_tokens, chunk_pages
from rag.config import Settings
from rag.llm import IDK, LLMResult, cost_of
from rag.pdf_loader import Page, load_pdf
from rag.pipeline import DocQA, parse_citations
from rag.vector_store import Retrieved, VectorStore

SAMPLE = Path(__file__).parent.parent / "eval" / "sample_docs"


class FakeLLM:
    """Stands in for Claude: returns a canned reply and records the prompt."""

    def __init__(self, reply: str):
        self.reply, self.prompts = reply, []

    def complete(self, system, user):
        self.prompts.append(user)
        return LLMResult(self.reply, 1000, 50, cost_of("claude-opus-5-5", 1000, 50), "claude-opus-5-5", "end_turn")


def make_qa(reply: str, min_score: float = 0.25) -> DocQA:
    s = Settings()
    s.min_score, s.chunk_tokens = min_score, 300
    import uuid
    qa = DocQA(s, store=VectorStore(None, f"t_{uuid.uuid4().hex[:8]}"), llm=FakeLLM(reply), log_path=None)
    for pdf in SAMPLE.glob("*.pdf"):
        qa.ingest_file(pdf)
    return qa


def test_chunks_keep_metadata_and_overlap():
    words = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_pages([Page("a.pdf", 3, words)], chunk_tokens=100, overlap_tokens=20)
    assert len(chunks) > 1
    assert all(c.source == "a.pdf" and c.page == 3 for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-15:] == second[:15]  # 20 tokens ~ 15 words of overlap
    assert all(approx_tokens(c.text) <= 100 for c in chunks)
    assert chunks[-1].text.split()[-1] == "w999"  # nothing dropped at the end


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_pages([Page("a.pdf", 1, "x y z")], chunk_tokens=10, overlap_tokens=10)


def test_pdf_loader_reads_pages():
    pages = load_pdf(SAMPLE / "aquaflow_x200_manual.pdf")
    assert [p.page for p in pages] == [1, 2, 3, 4, 5]
    assert "E2" in pages[3].text


def test_parse_citations_maps_to_file_and_page_and_ignores_bad_numbers():
    chunks = [Retrieved("t", "a.pdf", 2, 0.9), Retrieved("t", "b.pdf", 5, 0.8)]
    cites = parse_citations("X is 3 [2]. Y is 4 [1][2]. Z [7].", chunks)
    assert [(c.n, c.source, c.page) for c in cites] == [(2, "b.pdf", 5), (1, "a.pdf", 2)]


def test_answer_has_citations_and_cost():
    qa = make_qa("Full-time employees get 27 days of annual leave [1].")
    ans = qa.ask("How many days of paid annual leave do full-time employees get?")
    assert not ans.refused
    assert ans.citations[0].source == "nimbus_employee_handbook.pdf"
    assert ans.citations[0].page == 2
    assert ans.cost_usd == pytest.approx((1000 * 4 + 50 * 20) / 1e6)
    assert "(source: nimbus_employee_handbook.pdf, page 2)" in qa.llm.prompts[0]


def test_low_score_refuses_without_calling_llm():
    qa = make_qa("should not be used", min_score=0.99)
    ans = qa.ask("Who won the 2022 FIFA World Cup?")
    assert ans.refused and ans.answer == IDK and ans.cost_usd == 0
    assert qa.llm.prompts == []


def test_model_saying_idk_is_a_refusal():
    qa = make_qa(IDK)
    ans = qa.ask("Does the AquaFlow X200 support Wi-Fi?")
    assert ans.refused and ans.citations == []


def test_empty_index_refuses():
    qa = DocQA(Settings(), store=VectorStore(None, "empty_t"), llm=FakeLLM("x"), log_path=None)
    assert qa.ask("anything").refused
