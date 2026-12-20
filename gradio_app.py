"""Gradio version of Document Q&A with Citations, for Hugging Face Spaces (ZeroGPU, free tier).

On the Space, answers are written by an open model (Qwen2.5-7B-Instruct) running on ZeroGPU, using only
the retrieved passages, with [n] citations. No API key, no cost per question.
Locally (no GPU) the app answers by quoting the best sentences instead.
Local run:  python gradio_app.py
"""
import os

try:  # Hugging Face ZeroGPU runtime; must be imported before torch
    import spaces
except ImportError:  # running locally
    spaces = None

import io
import re
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import gradio as gr
from PIL import Image

from rag.config import Settings
from rag.pipeline import Answer, DocQA
from rag.preview import render_page
from rag.vector_store import VectorStore, embed

LLM_ID = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
GENERATE = None
if spaces is not None and os.getenv("USE_LLM", "1") == "1":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(LLM_ID)
    llm = AutoModelForCausalLM.from_pretrained(LLM_ID, dtype=torch.bfloat16).to("cuda").eval()

    # Each question reserves this much of the visitor's daily ZeroGPU quota (spaces multiplies it by 1.5),
    # so keep it close to the real generation time.
    @spaces.GPU(duration=int(os.getenv("GPU_SECONDS", "15")))
    def llm_generate(messages: list[dict]) -> str:
        """Write an answer from the numbered passages (runs on the ZeroGPU worker)."""
        t = time.perf_counter()
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = llm.generate(**inputs, max_new_tokens=256, do_sample=False, repetition_penalty=1.05,
                               pad_token_id=tokenizer.eos_token_id)
        new = out[0, inputs["input_ids"].shape[1]:]
        print(f"[llm] {inputs['input_ids'].shape[1]} prompt + {len(new)} new tokens in {time.perf_counter() - t:.1f}s",
              flush=True)
        return tokenizer.decode(new, skip_special_tokens=True)

    GENERATE = llm_generate
elif spaces is not None:
    @spaces.GPU(duration=1)
    def _noop() -> None:
        """ZeroGPU needs at least one GPU function; unused when the LLM is turned off."""

HERE = Path(__file__).parent
SAMPLE_DIR = HERE / "eval" / "sample_docs"
SAMPLE_PDFS = sorted(SAMPLE_DIR.glob("*.pdf"))
EXAMPLES = [
    "How many days of paid annual leave do employees get?",
    "What does error code E2 mean?",
    "How often should the sediment filter be replaced?",
    "What was Greenfield's net profit in 2025?",
    "How many members did Greenfield have in 2025?",
    "Who won the 2022 FIFA World Cup?",
]
MAX_SESSIONS = 200

embed(["warm up"])  # load the embedding model at startup, not on the first question


class Session:
    """One visitor's documents: a private in-memory index plus the PDF bytes for page previews."""

    def __init__(self):
        self.qa = DocQA(Settings(), store=VectorStore(None, f"s_{uuid.uuid4().hex[:12]}"), log_path=None,
                        generate=GENERATE)
        self.pdfs: dict[str, bytes] = {}
        self.last_seen = time.time()

    def add(self, name: str, data: bytes) -> int:
        n = self.qa.ingest_bytes(data, name)
        self.pdfs[name] = data
        return n

    def load_samples(self) -> None:
        for pdf in SAMPLE_PDFS:
            if pdf.name not in self.pdfs:
                self.add(pdf.name, pdf.read_bytes())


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


def docs_markdown(s: Session) -> str:
    names = s.qa.store.sources()
    if not names:
        return "_No documents yet. Upload PDFs or load the samples._"
    lines = "\n".join(f"- 📄 `{n}`" for n in names)
    return f"**{len(names)} document(s), {s.qa.store.count()} chunks indexed**\n\n{lines}"


def format_answer(ans: Answer) -> str:
    text = re.sub(r"\s*\[(\d+)\]", r" <sup>[\1]</sup>", ans.answer)
    pct = round(ans.confidence * 100)
    how = f"Written by {LLM_ID.split('/')[-1]} from the passages" if ans.mode == "generative" else "Quoted"
    if ans.mode.startswith("extractive ("):
        how = "Quoted (model busy, try again later for a written answer)"
    if ans.refused and ans.mode == "generative":
        how = f"{LLM_ID.split('/')[-1]} found no answer in the {len(ans.retrieved)} closest passages"
    support = "" if ans.refused else f" · support {pct}%"
    meta = f"<sub>{how}{support} · {ans.total_ms / 1000:.1f} s · $0.00</sub>"
    if ans.refused:
        return f"🤷 {text}\n\n{meta}"
    sources = " · ".join(f"**[{c.n}]** {c.source}, p. {c.page}" for c in ans.citations)
    return f"{text}\n\n📎 {sources}\n\n{meta}"


def chunks_markdown(ans: Answer) -> str:
    if not ans.retrieved:
        return "_Nothing retrieved._"
    parts = []
    for i, c in enumerate(ans.retrieved, start=1):
        snippet = c.text[:600].replace("\n", " ")
        parts.append(f"**{i}. {c.source}, page {c.page}** · similarity `{c.score:.2f}` · keyword `{c.keyword_score:.1f}`\n\n> {snippet}")
    return "\n\n".join(parts)


# ---------------- event handlers ----------------
def on_load(request: gr.Request):
    return docs_markdown(get_session(request))


def on_upload(files: list[str] | None, request: gr.Request):
    s = get_session(request)
    notes = []
    for path in files or []:
        p = Path(path)
        n = s.add(p.name, p.read_bytes())
        if n == 0:
            notes.append(f"⚠️ `{p.name}` has no text layer (scanned PDF?) and can't be searched.")
    md = docs_markdown(s)
    return (md + ("\n\n" + "\n".join(notes) if notes else "")), None


def on_samples(request: gr.Request):
    s = get_session(request)
    s.load_samples()
    return docs_markdown(s)


def on_clear(request: gr.Request):
    s = get_session(request)
    s.qa.store.reset()
    s.pdfs.clear()
    return docs_markdown(s), [], None, "", ""


def ask(question: str, history: list | None = None, top_k: int = 6, threshold: float = 0.40,
        max_sentences: int = 2, request: gr.Request = None):
    """Answer a question from the uploaded PDFs, quoting the documents with file and page citations.

    Args:
        question: The question to answer from the documents.
        history: Chat history (list of {"role", "content"} messages).
        top_k: How many passages to retrieve (the first page of each document is added too).
        threshold: Quote mode only: confidence below which the answer is "I don't know".
        max_sentences: Quote mode only: maximum sentences quoted in the answer.

    Returns:
        Updated chat history, highlighted source pages, citation details and retrieved chunks.
    """
    history = list(history or [])
    question = (question or "").strip()
    if not question:
        return history, None, "", "", ""
    s = get_session(request)
    s.qa.s.min_confidence, s.qa.s.max_sentences = float(threshold), int(max_sentences)
    if GENERATE:
        s.qa.s.llm_top_k = int(top_k)
    else:
        s.qa.s.top_k = int(top_k)
    ans = s.qa.ask(question)

    history += [{"role": "user", "content": question}, {"role": "assistant", "content": format_answer(ans)}]

    gallery, cites = [], []
    for c in ans.citations:
        data = s.pdfs.get(c.source)
        if data:
            img = Image.open(io.BytesIO(render_page(data, c.page, c.quote)))
            gallery.append((img, f"[{c.n}] {c.source} — page {c.page}"))
        cites.append(f"**[{c.n}] {c.source}, page {c.page}**\n\n> {c.quote}")
    if ans.refused:
        cites_md = "_No citation: the closest passages didn't answer the question, so the app didn't guess._"
    else:
        cites_md = "\n\n".join(cites)
    return history, (gallery or None), cites_md, chunks_markdown(ans), ""


def on_unload(request: gr.Request):
    SESSIONS.pop(getattr(request, "session_hash", None), None)


# ---------------- layout ----------------
CSS = """
#col-container { max-width: 1200px; margin: 0 auto; }
.dark .gradio-container { color: var(--body-text-color); }
#chat sup { color: var(--color-accent); font-weight: 600; }
footer { display: none !important; }
"""

with gr.Blocks(title="Document Q&A with Citations") as demo:
    with gr.Column(elem_id="col-container"):
        gr.Markdown(
            "# 📄 Document Q&A with Citations\n"
            "Ask questions about PDFs. Every answer cites **file + page**, the source page is shown with the supporting "
            "sentence **highlighted**, and the app says **“I don't know”** when the documents don't say. "
            + ("Answers are written by the open **Qwen2.5-7B-Instruct** model on a free ZeroGPU, using only the "
               "retrieved passages: no API key, $0 per question. " if GENERATE else
               "Running without a GPU, so answers are quoted sentences: no API key, $0 per question. ") +
            "Three sample PDFs are already loaded, so try a question or upload your own."
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=280):
                upload = gr.File(label="Upload PDFs", file_types=[".pdf"], file_count="multiple", height=130)
                docs = gr.Markdown()
                with gr.Row():
                    samples_btn = gr.Button("Load samples", size="sm")
                    clear_btn = gr.Button("Clear all", size="sm", variant="stop")
                with gr.Accordion("⚙️ Settings", open=False):
                    top_k = gr.Slider(1, 10, value=6 if GENERATE else 4, step=1, label="Passages to retrieve")
                    threshold = gr.Slider(0.0, 1.0, value=0.40, step=0.05, label="\"I don't know\" threshold (quote mode)",
                                          info="Below this confidence the app refuses instead of guessing.")
                    max_sent = gr.Slider(1, 4, value=2, step=1, label="Max sentences (quote mode)")
            with gr.Column(scale=2, min_width=320):
                chat = gr.Chatbot(elem_id="chat", height=380, label="Answers",
                                  placeholder="Ask about the sample handbook, product manual or annual report…")
                with gr.Row():
                    question = gr.Textbox(show_label=False, placeholder="Ask a question about your documents",
                                          container=False, scale=5, autofocus=True)
                    ask_btn = gr.Button("Ask", variant="primary", scale=1, min_width=80)
                gr.Examples(EXAMPLES, inputs=[question], label="Try these (sample documents)")

        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=320):
                pages = gr.Gallery(label="Cited pages (quote highlighted)", columns=1, height=520,
                                   object_fit="contain", show_label=True, preview=True)
            with gr.Column(scale=2, min_width=280):
                cites = gr.Markdown(label="Citations")
                with gr.Accordion("🔎 Retrieved chunks", open=False):
                    chunks = gr.Markdown()

        gr.Markdown(
            "<sub>Hybrid retrieval (MiniLM embeddings + BM25) over Chroma + section-heading lookup · "
            "quote mode scores 100% answer, citation and refusal accuracy on 20 test questions · "
            "[Source on GitHub](https://github.com/Sahilpatil0008/Document-Q-A-with-Citations)</sub>"
        )

    demo.load(on_load, outputs=docs, api_visibility="private")
    upload.upload(on_upload, inputs=upload, outputs=[docs, upload], api_name="upload", api_visibility="undocumented")
    samples_btn.click(on_samples, outputs=docs, api_visibility="private")
    clear_btn.click(on_clear, outputs=[docs, chat, pages, cites, chunks], api_visibility="private")
    outputs = [chat, pages, cites, chunks, question]
    inputs = [question, chat, top_k, threshold, max_sent]
    ask_btn.click(ask, inputs=inputs, outputs=outputs, api_name="ask")
    question.submit(ask, inputs=inputs, outputs=outputs, api_visibility="private")
    demo.unload(on_unload)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Citrus(), css=CSS)
