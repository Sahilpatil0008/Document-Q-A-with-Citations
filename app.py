"""Streamlit app: upload PDFs, ask questions, get answers quoted from the documents with file + page citations.

Runs fully locally: no API key, no cost per question.
"""
import html
import re
import uuid
from pathlib import Path

import pymupdf
import streamlit as st

from rag.config import Settings
from rag.pipeline import Answer, DocQA
from rag.vector_store import VectorStore

SAMPLE_DIR = Path(__file__).parent / "eval" / "sample_docs"
SAMPLE_QUESTIONS = [
    "How many days of paid annual leave do employees get?",
    "What does error code E2 mean?",
    "What was Greenfield's net profit in 2025?",
    "Who won the 2022 FIFA World Cup?",
]

st.set_page_config(page_title="Document Q&A with Citations", page_icon="📄", layout="wide",
                   initial_sidebar_state="auto")

st.markdown("""
<style>
.block-container {max-width: 980px; padding-top: 2rem; padding-bottom: 6rem;}
.hero h1 {font-size: clamp(1.6rem, 4vw, 2.4rem); margin-bottom: .2rem;}
.hero p {color: var(--text-color); opacity: .75; font-size: clamp(.9rem, 2.2vw, 1.05rem);}
.answer-card {border: 1px solid rgba(128,128,128,.25); border-left: 4px solid #2e7d32; border-radius: 10px;
              padding: .9rem 1.1rem; margin: .2rem 0 .6rem; line-height: 1.6; font-size: 1.02rem;}
.answer-card.idk {border-left-color: #ef6c00;}
.cite {display: inline-block; min-width: 1.35em; padding: 0 .35em; margin-left: .15em; border-radius: 6px;
       background: #e3f2fd; color: #0d47a1; font-size: .78em; font-weight: 600; text-align: center;
       vertical-align: super; line-height: 1.4;}
.chips {display: flex; flex-wrap: wrap; gap: .4rem; margin: .2rem 0 .4rem;}
.chip {border: 1px solid rgba(128,128,128,.3); border-radius: 999px; padding: .15rem .65rem; font-size: .85rem;}
.meta {font-size: .8rem; opacity: .7;}
.doc-name {font-size: .85rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.conf {height: 6px; border-radius: 3px; background: rgba(128,128,128,.2); overflow: hidden; margin: .25rem 0 .1rem;}
.conf > div {height: 100%; background: linear-gradient(90deg, #ef6c00, #fbc02d, #2e7d32);}
@media (max-width: 640px) {
  .block-container {padding-left: .8rem; padding-right: .8rem; padding-top: 1rem;}
  .answer-card {font-size: .97rem; padding: .75rem .85rem;}
}
</style>
""", unsafe_allow_html=True)


# ---------------- state ----------------
def init_state() -> None:
    if "qa" in st.session_state:
        return
    # Each browser session gets its own in-memory index, so visitors never see each other's files.
    store = VectorStore(persist_dir=None, collection=f"s_{uuid.uuid4().hex[:12]}")
    st.session_state.qa = DocQA(Settings(), store=store)
    st.session_state.pdfs = {}  # file name -> bytes (for page previews)
    st.session_state.messages = []
    st.session_state.pending = None


init_state()
qa: DocQA = st.session_state.qa


def add_pdf(name: str, data: bytes) -> int:
    n = qa.ingest_bytes(data, name)
    st.session_state.pdfs[name] = data
    return n


@st.cache_data(show_spinner=False, max_entries=64)
def render_page(data: bytes, page_no: int, quote: str) -> bytes:
    """PNG of the cited page with the quoted sentence(s) highlighted."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        page = doc[page_no - 1]
        hits = page.search_for(quote)
        if not hits:  # quotes can wrap across lines: search sentence by sentence, then by word windows
            for sent in re.split(r"(?<=[.!?])\s+", quote):
                found = page.search_for(sent)
                if not found:
                    words = sent.split()
                    for i in range(0, max(1, len(words) - 4), 4):
                        found += page.search_for(" ".join(words[i : i + 5]))
                hits += found
        for rect in hits:
            page.add_highlight_annot(rect)
        # Crop to the area that has text so the preview isn't mostly blank paper.
        clip = pymupdf.Rect()
        for block in page.get_text("blocks"):
            clip |= pymupdf.Rect(block[:4])
        clip = (clip + (-20, -20, 20, 20)) & page.rect if not clip.is_empty else page.rect
        return page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), clip=clip, annots=True).tobytes("png")


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("📚 Your documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True,
                               help="Text-based PDFs. Scanned images without a text layer can't be searched.")
    for f in uploads or []:
        if f.name not in st.session_state.pdfs:
            with st.spinner(f"Indexing {f.name}…"):
                n = add_pdf(f.name, f.getvalue())
            if n == 0:
                st.warning(f"{f.name}: no text found (scanned PDF?)")
            else:
                st.toast(f"Indexed {f.name} ({n} chunks)", icon="✅")

    if st.button("✨ Load 3 sample documents", use_container_width=True,
                 help="A fictional employee handbook, product manual and annual report"):
        with st.spinner("Indexing sample documents…"):
            for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
                add_pdf(pdf.name, pdf.read_bytes())
        st.rerun()

    docs = qa.store.sources()
    if docs:
        st.caption(f"{len(docs)} file(s) · {qa.store.count()} chunks indexed")
        for name in docs:
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.markdown(f'<div class="doc-name" title="{html.escape(name)}">📄 {html.escape(name)}</div>',
                        unsafe_allow_html=True)
            if c2.button("🗑️", key=f"rm_{name}", help=f"Remove {name}"):
                qa.store.delete_source(name)
                st.session_state.pdfs.pop(name, None)
                st.rerun()
        if st.button("Clear everything", use_container_width=True):
            qa.store.reset()
            st.session_state.pdfs = {}
            st.session_state.messages = []
            st.rerun()

    with st.expander("⚙️ Settings"):
        qa.s.top_k = st.slider("Chunks to search", 1, 10, qa.s.top_k)
        qa.s.min_confidence = st.slider(
            "\"I don't know\" threshold", 0.0, 1.0, qa.s.min_confidence, 0.05,
            help="Below this confidence the app refuses instead of guessing.")
        qa.s.max_sentences = st.slider("Max sentences per answer", 1, 4, qa.s.max_sentences)
        st.caption(f"Chunks ≈{qa.s.chunk_tokens} tokens, {qa.s.overlap_tokens} overlap · "
                   "hybrid search (MiniLM embeddings + BM25) · runs locally, no API key")


# ---------------- answer rendering ----------------
def answer_html(ans: Answer) -> str:
    text = html.escape(ans.answer)
    text = re.sub(r"\s*\[(\d+)\]", r'<span class="cite">\1</span>', text)
    cls = "answer-card idk" if ans.refused else "answer-card"
    return f'<div class="{cls}">{text}</div>'


def render_answer(ans: Answer, key: str) -> None:
    st.markdown(answer_html(ans), unsafe_allow_html=True)
    pct = max(0, min(100, round(ans.confidence * 100)))
    st.markdown(
        f'<div class="conf" title="confidence"><div style="width:{pct}%"></div></div>'
        f'<div class="meta">Confidence {pct}% · {ans.total_ms:.0f} ms · $0.00</div>',
        unsafe_allow_html=True)

    if ans.citations:
        chips = "".join(f'<span class="chip"><b>{c.n}</b> · {html.escape(c.source)} · p.{c.page}</span>'
                        for c in ans.citations)
        st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
        for c in ans.citations:
            with st.expander(f"[{c.n}] {c.source} — page {c.page}"):
                st.markdown(f"> {html.escape(c.quote)}")
                data = st.session_state.pdfs.get(c.source)
                if data:
                    st.image(render_page(data, c.page, c.quote), use_container_width=True,
                             caption="Quoted text highlighted on the page")
    elif ans.refused and ans.retrieved:
        st.caption("The closest passages didn't answer the question, so the app didn't guess.")

    with st.expander(f"🔎 Retrieved chunks ({len(ans.retrieved)})"):
        for i, c in enumerate(ans.retrieved, start=1):
            st.markdown(f"**{i}. {c.source} — page {c.page}** · similarity `{c.score:.2f}` · keyword `{c.keyword_score:.1f}`")
            st.text(c.text[:1200])


# ---------------- main ----------------
st.markdown('<div class="hero"><h1>📄 Document Q&A with Citations</h1>'
            '<p>Ask questions about your PDFs. Answers are quoted from the documents with file + page, '
            'and the app says “I don\'t know” when the documents don\'t say.</p></div>', unsafe_allow_html=True)

if qa.store.count() == 0:
    st.info("👈 Upload PDFs in the sidebar, or click **Load 3 sample documents** to try it right away. "
            "On a phone, open the sidebar with the **›** arrow at the top left.")
    if st.button("✨ Try with sample documents", type="primary"):
        with st.spinner("Indexing sample documents…"):
            for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
                add_pdf(pdf.name, pdf.read_bytes())
        st.rerun()
elif not st.session_state.messages and set(st.session_state.pdfs) >= {p.name for p in SAMPLE_DIR.glob("*.pdf")}:
    st.caption("Try one of these:")
    cols = st.columns(2)
    for i, q in enumerate(SAMPLE_QUESTIONS):
        if cols[i % 2].button(q, key=f"ex_{i}", use_container_width=True):
            st.session_state.pending = q

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["content"], key=f"m{i}")

typed = st.chat_input("Ask a question about your documents", disabled=qa.store.count() == 0)
question = typed or st.session_state.pending
st.session_state.pending = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents…"):
            ans = qa.ask(question)
        render_answer(ans, key=f"m{len(st.session_state.messages)}")
    st.session_state.messages.append({"role": "assistant", "content": ans})
