"""Gradio version of Document Q&A with Citations, for Hugging Face Spaces.

Answers are written by Qwen2.5-1.5B-Instruct running on the CPU with llama.cpp, using only the
retrieved passages, with [n] citations. No API key, no GPU, no usage limit, $0 per question.
If llama-cpp-python isn't installed, the app answers by quoting the best sentences instead.

Local run:  python gradio_app.py
"""
import os

try:  # Hugging Face ZeroGPU runtime (the free Space hardware); imported first, as it requires
    import spaces
except ImportError:  # running locally
    spaces = None

import html
import io
import re
import time
import traceback
import uuid
from collections import OrderedDict
from pathlib import Path

import gradio as gr
import pymupdf as fitz
from PIL import Image

from rag.config import Settings
from rag.pipeline import Answer, DocQA
from rag.preview import render_page
from rag.vector_store import Retrieved, VectorStore, embed

if spaces is not None:
    @spaces.GPU(duration=1)
    def _noop() -> None:
        """ZeroGPU Spaces need one GPU function. Never called: everything runs on the CPU, so no quota is used."""

LLM = None
if os.getenv("USE_LLM", "1") == "1":
    try:
        from rag.llm_cpu import CpuLLM

        LLM = CpuLLM()
    except ImportError:
        print("[llm] llama-cpp-python not installed: answering by quoting sentences", flush=True)
MODEL_NAME = LLM.name if LLM else "Quote mode"

HERE = Path(__file__).parent
SAMPLE_DIR = HERE / "eval" / "sample_docs"
SAMPLE_PDFS = sorted(SAMPLE_DIR.glob("*.pdf"))
SAMPLE_NAMES = {p.name for p in SAMPLE_PDFS}
EXAMPLES = [
    "What is this document about?",
    "How many days of paid annual leave do employees get?",
    "What does error code E2 mean?",
    "wat was greenfeild's net profit in 2025?",
    "How often should the sediment filter be replaced?",
    "Who won the 2022 FIFA World Cup?",
]
MAX_SESSIONS = 200

embed(["warm up"])  # load the embedding model at startup, not on the first question


class Session:
    """One visitor's documents: a private in-memory index plus the PDF bytes for page previews."""

    def __init__(self):
        self.qa = DocQA(Settings(), store=VectorStore(None, f"s_{uuid.uuid4().hex[:12]}"), log_path=None,
                        generate=LLM)
        self.pdfs: dict[str, bytes] = {}
        self.pages: dict[str, int] = {}
        self.last_seen = time.time()

    def add(self, name: str, data: bytes) -> int:
        with fitz.open(stream=data, filetype="pdf") as doc:
            n_pages = doc.page_count
        n = self.qa.ingest_bytes(data, name)
        self.pdfs[name] = data
        self.pages[name] = n_pages
        return n

    def remove(self, name: str) -> None:
        self.qa.store.delete_source(name)
        self.pdfs.pop(name, None)
        self.pages.pop(name, None)

    def load_samples(self) -> None:
        for pdf in SAMPLE_PDFS:
            if pdf.name not in self.pdfs:
                self.add(pdf.name, pdf.read_bytes())

    def clear(self) -> None:
        self.qa.store.reset()
        self.pdfs.clear()
        self.pages.clear()


SESSIONS: "OrderedDict[str, Session]" = OrderedDict()


def get_session(request: gr.Request | None) -> Session:
    key = getattr(request, "session_hash", None) or "default"
    s = SESSIONS.get(key)
    if s is None:
        s = Session()
        s.load_samples()  # visitors can ask questions right away
        SESSIONS[key] = s
        while len(SESSIONS) > MAX_SESSIONS:
            SESSIONS.popitem(last=False)
    SESSIONS.move_to_end(key)
    s.last_seen = time.time()
    return s


# ---------------- rendering ----------------
def docs_html(s: Session, note: str = "") -> str:
    names = s.qa.store.sources()
    if not names:
        body = '<div class="empty">No documents yet. Upload a PDF to start.</div>'
    else:
        items = "".join(
            f'<li><span class="doc-icon">📄</span><span class="doc-name" title="{html.escape(n)}">{html.escape(n)}</span>'
            f'<span class="doc-meta">{s.pages.get(n, "?")} p{" · sample" if n in SAMPLE_NAMES else ""}</span></li>'
            for n in names
        )
        body = f'<ul class="doc-list">{items}</ul>'
    count = f"{len(names)} document{'s' if len(names) != 1 else ''} · {s.qa.store.count()} passages indexed"
    note_html = f'<div class="note">{note}</div>' if note else ""
    return f'<div class="docs"><div class="docs-count">{count}</div>{body}{note_html}</div>'


def _sup(text: str) -> str:
    return re.sub(r"\s*\[(\d+)\]", r"<sup>[\1]</sup>", text)


def format_answer(ans: Answer) -> str:
    meta = [f"{MODEL_NAME} on CPU" if ans.mode == "generative" else "Quoted from the document",
            f"{ans.total_ms / 1000:.1f} s"]
    if ans.corrected:
        meta.append(f"searched for “{html.escape(ans.corrected, quote=False)}”")
    meta_html = f'<div class="ans-meta">{" · ".join(meta)}</div>'
    if ans.refused:
        return (f"🤷 **I don't know.** The uploaded documents don't contain this information, "
                f"so I won't guess.\n\n{meta_html}")
    chips = " ".join(f'<span class="chip">[{c.n}] {html.escape(c.source)} · p. {c.page}</span>' for c in ans.citations)
    return f"{_sup(ans.answer)}\n\n<div class=\"chips\">{chips}</div>{meta_html}"


def sources_html(ans: Answer | None) -> str:
    if ans is None:
        return '<div class="empty">Ask a question to see where the answer comes from.</div>'
    if ans.refused:
        return ('<div class="empty">No source: the closest passages didn\'t answer the question, '
                "so the app didn't guess. Open “Passages read” below to see what it looked at.</div>")
    cards = []
    for c in ans.citations:
        cards.append(
            f'<div class="src-card"><div class="src-head"><span class="badge">{c.n}</span>'
            f'<span class="src-file">{html.escape(c.source)}</span><span class="src-page">page {c.page}</span></div>'
            f'<blockquote>{html.escape(c.quote)}</blockquote></div>'
        )
    return "".join(cards)


def passages_markdown(passages: list[Retrieved] | None) -> str:
    if not passages:
        return "_Nothing retrieved yet._"
    parts = []
    for i, c in enumerate(passages, start=1):
        snippet = " ".join(c.text.split())[:500]
        parts.append(f"**[{i}] {c.source}, page {c.page}**\n\n> {snippet}…")
    return "\n\n".join(parts)


def page_images(s: Session, ans: Answer) -> list | None:
    out = []
    for c in ans.citations:
        data = s.pdfs.get(c.source)
        if data:
            img = Image.open(io.BytesIO(render_page(data, c.page, c.quote)))
            out.append((img, f"[{c.n}] {c.source} — page {c.page}"))
    return out or None


def _stream_view(raw: str) -> str:
    text = re.sub(r"\s*\[\d*\]?$", "", re.sub(r"\s*\[\d+\]", "", raw))  # numbers are final only at the end
    if text.strip().lower().startswith("i don"):
        return '<span class="thinking">Checking…</span>'
    return text + " ▌"


# ---------------- event handlers ----------------
def on_load(request: gr.Request):
    return docs_html(get_session(request))


def on_upload(files: list[str] | None, request: gr.Request):
    s = get_session(request)
    notes, added = [], False
    for path in files or []:
        p = Path(path)
        try:
            n = s.add(p.name, p.read_bytes())
        except Exception:
            traceback.print_exc()
            notes.append(f"⚠️ {html.escape(p.name)} couldn't be read as a PDF.")
            continue
        if n == 0:
            notes.append(f"⚠️ {html.escape(p.name)} has no text layer (scanned images?), so it can't be searched.")
        added = added or (n > 0 and p.name not in SAMPLE_NAMES)
    if added:  # your own files replace the samples, so answers come from them (removed last: no empty index)
        for name in list(s.pdfs):
            if name in SAMPLE_NAMES:
                s.remove(name)
    return docs_html(s, "<br>".join(notes)), None


def on_samples(request: gr.Request):
    s = get_session(request)
    s.load_samples()
    return docs_html(s)


def on_clear(request: gr.Request):
    s = get_session(request)
    s.clear()
    return docs_html(s), [], None, sources_html(None), passages_markdown(None)


def ask(question: str, history: list | None, request: gr.Request):
    """Answer a question from the uploaded PDFs, with file + page citations.

    Streams the answer as it is written. Returns the chat history, highlighted cited pages,
    source cards and the passages the model read.
    """
    history = list(history or [])
    question = (question or "").strip()
    if not question:
        yield history, gr.skip(), gr.skip(), gr.skip(), ""
        return
    s = get_session(request)
    history.append({"role": "user", "content": question})
    if s.qa.store.count() == 0:
        history.append({"role": "assistant", "content": "Upload a PDF first (or load the sample PDFs)."})
        yield history, None, sources_html(None), passages_markdown(None), ""
        return

    history.append({"role": "assistant", "content": '<span class="thinking">Searching your documents…</span>'})
    yield history, None, sources_html(None), "", ""

    if LLM is None:
        ans = s.qa.ask(question)
    else:
        prep = s.qa.prepare(question)
        raw = ""
        if prep.passages:
            history[-1]["content"] = '<span class="thinking">Reading the relevant pages…</span>'
            yield history, gr.skip(), gr.skip(), passages_markdown(prep.passages), ""
            last = 0.0
            for piece in LLM.stream(prep.messages):
                raw += piece
                if time.perf_counter() - last > 0.15:  # don't flood the browser
                    history[-1]["content"] = _stream_view(raw)
                    yield history, gr.skip(), gr.skip(), gr.skip(), ""
                    last = time.perf_counter()
        ans = s.qa.finalize(prep, raw)

    history[-1]["content"] = format_answer(ans)
    yield history, page_images(s, ans), sources_html(ans), passages_markdown(ans.retrieved), ""


def on_unload(request: gr.Request):
    SESSIONS.pop(getattr(request, "session_hash", None), None)


# ---------------- layout ----------------
CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
#hero { padding: 18px 4px 6px; }
#hero h1 { font-size: 1.9rem; font-weight: 800; margin: 0 0 4px; letter-spacing: -0.02em; }
#hero p { margin: 0; color: var(--body-text-color-subdued); font-size: 1rem; max-width: 900px; }
.badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.badges span { font-size: .8rem; padding: 4px 10px; border-radius: 999px;
  background: var(--color-accent-soft); color: var(--color-accent); font-weight: 600; }
.card { border: 1px solid var(--border-color-primary) !important; border-radius: 16px !important;
  padding: 14px !important; background: var(--background-fill-primary) !important; }
.section-title { font-weight: 700; font-size: 1rem; margin: 2px 0 8px; }
.docs-count { font-size: .85rem; color: var(--body-text-color-subdued); margin-bottom: 6px; }
.doc-list { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 6px; }
.doc-list li { display: flex; align-items: center; gap: 8px; padding: 8px 10px; border-radius: 10px;
  background: var(--background-fill-secondary); font-size: .9rem; margin: 0; }
.doc-name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; }
.doc-meta { font-size: .75rem; color: var(--body-text-color-subdued); white-space: nowrap; }
.empty { color: var(--body-text-color-subdued); font-size: .9rem; padding: 10px 2px; }
.note { margin-top: 8px; font-size: .85rem; color: #e5484d; }
.tips { font-size: .82rem; color: var(--body-text-color-subdued); line-height: 1.55; }
#chat sup { color: var(--color-accent); font-weight: 700; margin-left: 1px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.chip { font-size: .75rem; padding: 3px 9px; border-radius: 999px; border: 1px solid var(--border-color-primary);
  background: var(--background-fill-secondary); }
.ans-meta { margin-top: 8px; font-size: .72rem; color: var(--body-text-color-subdued); }
.thinking { color: var(--body-text-color-subdued); font-style: italic; }
#ask-row { align-items: stretch; gap: 8px; }
#ask-btn { min-width: 90px; }
.src-card { border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 10px 12px; margin-bottom: 10px;
  background: var(--background-fill-secondary); }
.src-head { display: flex; align-items: center; gap: 8px; font-size: .85rem; margin-bottom: 6px; }
.badge { display: inline-flex; width: 22px; height: 22px; border-radius: 50%; align-items: center; justify-content: center;
  background: var(--color-accent); color: white; font-weight: 700; font-size: .75rem; flex: none; }
.src-file { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.src-page { margin-left: auto; color: var(--body-text-color-subdued); white-space: nowrap; }
.src-card blockquote { margin: 0; padding-left: 10px; border-left: 3px solid var(--color-accent); font-size: .88rem; }
footer { display: none !important; }
@media (max-width: 768px) {
  #hero h1 { font-size: 1.45rem; }
  #hero p { font-size: .92rem; }
  #main-row { flex-direction: column !important; }
  #chat-col { order: -1; }
  .hide-mobile { display: none; }
}
"""

THEME = gr.themes.Soft(
    primary_hue="indigo", secondary_hue="violet", neutral_hue="slate", radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

HERO = f"""
<div id="hero">
  <h1>📄 Document Q&amp;A with Citations</h1>
  <p>Upload a PDF and ask anything about it, in your own words (spelling mistakes are fine).
  Every answer shows the <b>file and page</b> it comes from, and the app says <b>“I don't know”</b> instead of guessing.</p>
  <div class="badges"><span>🔑 No API key</span><span>🧠 {html.escape(MODEL_NAME)} on CPU</span>
  <span>📍 File + page citations</span><span>🖍️ Highlighted source page</span><span>♾️ No usage limit</span></div>
</div>
"""

with gr.Blocks(title="Document Q&A with Citations") as demo:
    gr.HTML(HERO)
    with gr.Row(equal_height=False, elem_id="main-row"):
        with gr.Column(scale=4, min_width=290, elem_classes="card", elem_id="docs-col"):
            gr.HTML('<div class="section-title">📚 Your documents</div>')
            upload = gr.File(label="Upload PDFs", file_types=[".pdf"], file_count="multiple", height=120)
            docs = gr.HTML()
            with gr.Row():
                samples_btn = gr.Button("Load sample PDFs", size="sm", variant="secondary")
                clear_btn = gr.Button("Remove all", size="sm", variant="stop")
            gr.HTML(
                '<div class="tips hide-mobile"><b>Try asking</b><br>• What is this document about?<br>• What is the title? Who is '
                "the author?<br>• Summarize the conclusion<br>• List the requirements or steps<br>• How much is the fee?"
                "<br><br>Your uploads stay in this browser session only and replace the sample PDFs.</div>"
            )
        with gr.Column(scale=8, min_width=330, elem_classes="card", elem_id="chat-col"):
            chat = gr.Chatbot(elem_id="chat", height=520, show_label=False, buttons=["copy"],
                              placeholder="<div style='text-align:center;opacity:.75'><h3>Ask about your PDFs</h3>"
                                          "Answers come with [n] citations to the file and page.</div>")
            with gr.Row(elem_id="ask-row"):
                question = gr.Textbox(show_label=False, placeholder="Ask anything about your documents…",
                                      container=False, scale=8, autofocus=True, max_lines=4)
                ask_btn = gr.Button("Ask ➤", variant="primary", scale=1, elem_id="ask-btn")
            gr.Examples(EXAMPLES, inputs=[question], label="Examples (sample PDFs)", examples_per_page=6)

    with gr.Row(equal_height=False):
        with gr.Column(scale=7, min_width=330, elem_classes="card"):
            gr.HTML('<div class="section-title">🖍️ Cited pages (supporting sentence highlighted)</div>')
            pages = gr.Gallery(show_label=False, columns=1, height=560, object_fit="contain", preview=True)
        with gr.Column(scale=5, min_width=290, elem_classes="card"):
            gr.HTML('<div class="section-title">📎 Sources</div>')
            cites = gr.HTML(sources_html(None))
            with gr.Accordion("🔎 Passages read for the last answer", open=False):
                chunks = gr.Markdown()

    gr.HTML(
        '<div class="tips" style="text-align:center;margin-top:8px">Hybrid search (MiniLM embeddings + BM25) over '
        "Chroma · spelling correction from your documents' words · title-page and section lookup · "
        f"{html.escape(MODEL_NAME)} via llama.cpp · "
        '<a href="https://github.com/Sahilpatil0008/Document-Q-A-with-Citations" target="_blank">Source on GitHub</a></div>'
    )

    demo.load(on_load, outputs=docs, api_visibility="private")
    upload.upload(on_upload, inputs=upload, outputs=[docs, upload], api_name="upload", api_visibility="undocumented")
    samples_btn.click(on_samples, outputs=docs, api_visibility="private")
    clear_btn.click(on_clear, outputs=[docs, chat, pages, cites, chunks], api_visibility="private")
    outputs = [chat, pages, cites, chunks, question]
    ask_btn.click(ask, inputs=[question, chat], outputs=outputs, api_name="ask", concurrency_limit=2)
    question.submit(ask, inputs=[question, chat], outputs=outputs, api_visibility="private", concurrency_limit=2)
    demo.unload(on_unload)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
