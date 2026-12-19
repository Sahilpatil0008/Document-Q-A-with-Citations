"""Streamlit chat UI: upload PDFs, ask questions, get cited answers."""
import os
import uuid

import anthropic
import streamlit as st

from rag.config import Settings
from rag.pipeline import DocQA
from rag.vector_store import VectorStore

st.set_page_config(page_title="Document Q&A with Citations", page_icon="📄", layout="wide")

# On Streamlit Cloud / HF Spaces the key comes from secrets; locally from .env.
try:
    if "ANTHROPIC_API_KEY" in st.secrets and not os.getenv("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = st.secrets["ANTHROPIC_API_KEY"]
except FileNotFoundError:
    pass

# Each browser session gets its own in-memory collection, so visitors never see each other's files.
if "qa" not in st.session_state:
    settings = Settings()
    store = VectorStore(persist_dir=None, collection=f"s_{uuid.uuid4().hex[:12]}")
    st.session_state.qa = DocQA(settings, store=store)
    st.session_state.messages = []
    st.session_state.ingested = set()
qa: DocQA = st.session_state.qa

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("📚 Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    for f in files or []:
        key = (f.name, f.size)
        if key not in st.session_state.ingested:
            with st.spinner(f"Indexing {f.name}…"):
                n = qa.ingest_bytes(f.getvalue(), f.name)
            st.session_state.ingested.add(key)
            st.success(f"{f.name}: {n} chunks")

    indexed = qa.store.sources()
    st.caption(f"Indexed: {', '.join(indexed) if indexed else 'nothing yet'} · {qa.store.count()} chunks")
    if st.button("Clear documents and chat"):
        qa.store.reset()
        st.session_state.ingested = set()
        st.session_state.messages = []
        st.rerun()

    st.header("⚙️ Retrieval")
    qa.s.top_k = st.slider("Top-k chunks", 1, 10, qa.s.top_k)
    qa.s.min_score = st.slider("Refusal threshold (min similarity)", 0.0, 1.0, qa.s.min_score, 0.05,
                               help="If the best chunk scores below this, the app answers \"I don't know\" without calling the LLM.")
    st.caption(f"Model: `{qa.s.model}` · effort `{qa.s.effort}` · chunk ≈{qa.s.chunk_tokens} tokens, overlap {qa.s.overlap_tokens}")


def render_answer(ans) -> None:
    st.markdown(ans.answer)
    if ans.citations:
        st.markdown("**Sources:** " + " · ".join(f"`[{c.n}]` {c.source}, p. {c.page}" for c in ans.citations))
    elif ans.refused:
        st.caption(f"Refused: {ans.refusal_reason}")
    cols = st.columns(4)
    cols[0].metric("Latency", f"{ans.total_ms / 1000:.2f}s")
    cols[1].metric("Retrieval", f"{ans.retrieval_ms:.0f} ms")
    cols[2].metric("Tokens in/out", f"{ans.input_tokens}/{ans.output_tokens}")
    cols[3].metric("Cost", f"${ans.cost_usd:.4f}")
    with st.expander(f"Retrieved chunks ({len(ans.retrieved)})"):
        for i, c in enumerate(ans.retrieved, start=1):
            st.markdown(f"**[{i}] {c.source} — page {c.page}** · similarity `{c.score:.3f}`")
            st.text(c.text[:1500])


# ---------------- chat ----------------
st.title("📄 Document Q&A with Citations")
st.caption("Answers come only from your PDFs. Every claim cites file + page; weak evidence → \"I don't know\".")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["content"])

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching documents…"):
            try:
                ans = qa.ask(question)
            except anthropic.AuthenticationError:
                st.error("No valid Claude credentials. Set ANTHROPIC_API_KEY in .env (local) or in the app's secrets (cloud).")
                st.stop()
            except Exception as e:  # show API errors in the UI instead of crashing
                st.error(f"Error: {e}")
                st.stop()
        render_answer(ans)
    st.session_state.messages.append({"role": "assistant", "content": ans})
