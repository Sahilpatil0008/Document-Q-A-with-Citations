# 📄 Document Q&A with Citations

Upload PDFs and ask questions. Every answer cites its **file name and page number**, the cited page is shown with the supporting sentence **highlighted**, and the app says **"I don't know"** when the documents don't contain the answer.

**No API key, no paid service, $0 per question.** Two answer modes:
- **Written answers (live demo):** the open model **Qwen2.5-7B-Instruct** runs on the Space's free ZeroGPU and writes the answer from the retrieved passages only, with `[n]` citations after each sentence. Typical answer: 1–10 s.
- **Quoted answers (local, CPU only):** the best sentences are copied word for word, about 20 ms per question. The live demo also falls back to this mode if the GPU is busy.

**Stack:** Python · Streamlit / Gradio · Chroma (vector DB) · PyMuPDF · MiniLM embeddings (ONNX, CPU) · BM25 · Qwen2.5-7B-Instruct (transformers, ZeroGPU)

> **Live demo:** https://huggingface.co/spaces/sahilpatil8205/document-q-a-with-citations (Gradio version on Hugging Face Spaces)

---

## How it works

```
PDF ──PyMuPDF──► pages (file, page#) ──chunker──► overlapping chunks (+ file, page)
                                                       │
                                       MiniLM embeddings ► Chroma        BM25 keyword index
                                                       │                       │
question ──────────────► embedding search + keyword search ──► merged (reciprocal rank fusion) ► top-k chunks
                                                       │
                       split chunks into sentences; score each one:
                       0.5 × embedding similarity + 0.5 × keyword coverage (rare words count more)
                                                       │
            confidence < threshold? ──yes──► "I don't know"
                                                       │ no
                       answer = best 1–2 sentences, copied word for word, each cited [n] → file + page
```

| Step | File |
|---|---|
| 1. Extract text per page, keep file name and page number | `rag/pdf_loader.py` |
| 2. Chunk with overlap (default ≈300 tokens, 15% overlap). Chunks never cross pages, so each one cites exactly one page | `rag/chunker.py` |
| 3. Embed with MiniLM, store in Chroma, plus a BM25 keyword index | `rag/vector_store.py`, `rag/bm25.py` |
| 4. Hybrid retrieval of the top-k chunks | `rag/vector_store.py` |
| 5. Extractive answer with citations, plus the retrieved chunks and a highlighted page preview | `rag/answerer.py`, `rag/pipeline.py`, `app.py` |
| 5b. Written answer (live demo): numbered passages + the first page of each document + the section whose heading matches the question go to Qwen2.5-7B-Instruct, which must cite `[n]` or say "I don't know" | `rag/generator.py`, `rag/pipeline.py`, `gradio_app.py` |
| 6. Refusal: low confidence means "I don't know" | `rag/answerer.py` |
| Logging: latency and confidence per query go to `logs/queries.jsonl` | `rag/pipeline.py` |

**Making it work on real reports (e.g. a 53-page project report)**
- **Title page always included.** "What is the title?", "Who are the team members?" or "Who is the guide?" rarely match the title page by similarity, so the first chunk of each retrieved document is always added to the model's context.
- **Section lookup that skips the table of contents.** For "what is the future scope / abstract / conclusion", similarity search prefers the contents page, which repeats the heading without the content. `VectorStore.section()` finds the real heading in a prose page, skipping chunks that look like a TOC, and adds that section.
- **Abbreviation-aware sentence splitting**, so "Prof. Dr. Waseem Mir" isn't cut at "Prof.".
- **Name spelling check.** If the model changes one letter of a name that's in the passages ("KUTAL" → "Kotal"), it's snapped back to the PDF's spelling.
- **Small GPU reservation per question** (15 s, ×1.5 by ZeroGPU), so visitors' free daily ZeroGPU quota lasts many questions.

**Why also keep extractive (no LLM) mode?**
- **Faithful by design.** The answer can't contain anything the document doesn't say, because it *is* the document's text. The eval checks this automatically against the PDF.
- **Free and fast.** It runs on a laptop CPU or the free Streamlit Cloud tier, with no API key and about 20 ms per question.
- **Trade-off:** it answers with the source sentence(s), for example "Full-time employees receive 27 days of paid annual leave per calendar year", rather than a rewritten summary. It works best for factual lookup questions, not "summarize this whole report".

**Engineering details worth mentioning in an interview**
- **Hybrid search:** embeddings catch paraphrases ("lost laptop" ↔ "lost devices"), and BM25 catches exact terms like error codes ("E2") and numbers.
- **IDF-weighted keyword coverage** drives refusal. Words of the question that never appear in the documents ("FIFA", "ticker") pull confidence down.
- **Focus word:** in "how **many members** …" the focus is `member`, and a sentence like "412,000 members" gets a boost.
- **20× faster embeddings:** Chroma's ONNX MiniLM pads every text to 256 tokens. `FastMiniLM` pads each batch only to its longest text and produces the same vectors (difference < 1e-7). 40 sentences take 43 ms instead of 944 ms.

---

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

Then click **✨ Try with sample documents**, or upload your own PDFs. The first start downloads the embedding model (~80 MB) once.

Settings (env vars or the ⚙️ panel in the sidebar): `CHUNK_TOKENS` (300), `OVERLAP_RATIO` (0.15), `TOP_K` (4), `MIN_CONFIDENCE` (0.40), `MAX_SENTENCES` (2).

---

## Evaluation

The eval uses 3 fictional PDFs (`eval/sample_docs/`: an employee handbook, a product manual and an annual report) and **20 test questions** (`eval/questions.json`): 17 answerable, each with its expected file, page and answer, plus 3 that the documents can't answer.

```bash
python -m eval.run_eval
```

```bash
python -m eval.run_eval --docs my_pdfs/ --questions my_questions.json
```

| Metric | How it is measured |
|---|---|
| **Hit rate@k** | The share of answerable questions whose expected file + page is in the top-k chunks (also MRR) |
| Answer accuracy | The answer contains the expected fact, for example "27" or "March 31" |
| Citation accuracy | The expected file + page is cited |
| Refusal accuracy | Unanswerable questions get "I don't know" and answerable ones get an answer |
| **Faithfulness** | The share of answer sentences found word for word on the PDF page they cite |
| **Answer relevance** | Embedding similarity between the question and the answer (0–1) |
| **Latency per query** | Average and p95, measured with a cold sentence cache |
| **Cost per query** | $0, since nothing is sent to a paid API |

### Results (measured, 4-core CPU)

| chunk tokens | hit@1 | hit@3 | MRR | answer acc | citation acc | refusal acc | faithfulness | relevance | latency avg / p95 |
|---|---|---|---|---|---|---|---|---|---|
| **300** | 0.94 | 1.00 | 0.96 | **1.00** | **1.00** | **1.00** | **1.00** | 0.71 | 18 ms / 121 ms |
| 500 | 0.94 | 1.00 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 0.71 | 19 ms / 139 ms |
| 800 | 0.94 | 1.00 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 0.71 | 18 ms / 122 ms |

**Chunk sizes:** the sample pages are short (about 200 words), so every size gives one chunk per page and the results tie. Ties go to the smaller chunk, which gives tighter citations. Run the comparison on your own, longer documents to see a real difference. MiniLM reads at most ~256 word-pieces per chunk, so text beyond that in an 800-token chunk is ignored when embedding.

**"I don't know" threshold sweep:**

| threshold | answerable wrongly refused | unanswerable correctly refused |
|---|---|---|
| 0.30 | 0% | 67% |
| 0.35 – 0.45 | 0% | 100% |
| 0.50 | 12% | 100% |

The default is 0.40, in the middle of the safe range. Caveats:
- 20 questions is a small test set, so treat these numbers as a sanity check rather than a benchmark.
- The heuristics were developed while looking at these same questions. Write 10–20 questions for your own PDFs to get an honest score.

---

## Deploy (free)

**Streamlit Community Cloud**
1. Push this repo to GitHub.
2. Go to https://share.streamlit.io, click **New app**, pick this repo and branch, and use `app.py` as the main file.
3. Click Deploy. No secrets or API keys are needed.
4. Put the link at the top of this README and on your resume.

**Hugging Face Spaces (free account): Gradio version.** `gradio_app.py` is the same app built with Gradio; `space/` has the Space README and requirements.

```bash
bash space/build.sh /tmp/space
```

```bash
hf repos create <user>/document-q-a-with-citations --type space --space-sdk gradio --flavor zero-a10g --public
```

```bash
hf upload <user>/document-q-a-with-citations /tmp/space . --repo-type space
```

Free accounts can't host Docker or `cpu-basic` Spaces, so it runs on ZeroGPU (free). Retrieval runs on the CPU; only answer writing uses the GPU, through one `@spaces.GPU` function. Each question uses some of the visitor's daily ZeroGPU quota (more for visitors who are logged in to Hugging Face); when it runs out, the app answers in quote mode instead of failing. Set `USE_LLM=0` on the Space to run quote mode only. With a PRO account, the `Dockerfile` runs the Streamlit version as a Docker Space instead.

Each visitor gets a separate in-memory index, so people never see each other's files.

---

## Tests

```bash
pytest -q
```

The tests cover chunk overlap and metadata, page extraction, text helpers, a word-for-word quote check against the cited PDF page, all three "I don't know" cases, an empty index, a speed check, abbreviation-aware sentence splitting, the written-answer mode with a stand-in model (title page and section in context, citations renumbered, refusal), and the name spelling check.

## Resume bullet

> Built a document Q&A web app (Python, Gradio/Streamlit, Chroma, PyMuPDF, Qwen2.5-7B on Hugging Face ZeroGPU) that answers from uploaded PDFs with file + page citations, highlights the supporting sentence on the page, and refuses when evidence is missing, with no paid API. Uses hybrid retrieval (MiniLM + BM25) plus title-page and section-heading lookup, and a 20-question eval of the extractive mode: 100% answer, citation and refusal accuracy, hit@3 = 1.0, ~20 ms average latency, $0 per query. Sped up embedding 20× by replacing fixed 256-token padding with per-batch padding.
