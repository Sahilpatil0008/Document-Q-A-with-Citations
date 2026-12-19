# 📄 Document Q&A with Citations

A chat app where you upload PDFs and ask questions. Answers come **only** from your documents. Every answer cites its **source file and page**, and the app says **"I don't know"** when the evidence is missing.

**Stack:** Python · Streamlit · Claude API (`anthropic`) · Chroma (vector DB) · PyMuPDF · local ONNX embeddings (all-MiniLM-L6-v2)

> Live demo: _add your Streamlit Cloud link here_

---

## How it works

```
PDF ──PyMuPDF──► pages (file, page#) ──chunker──► overlapping chunks (+ metadata)
                                                     │
                                         embed (MiniLM ONNX) ► Chroma (cosine)
                                                     │
question ──embed──► top-k chunks + similarity scores ┘
                         │
          best score < threshold? ──yes──► "I don't know" (no LLM call, $0)
                         │ no
                         ▼
   Claude: "answer ONLY from these numbered passages, cite [n], else say I don't know"
                         │
                         ▼
     answer + [n] citations ► mapped to (file, page) + retrieved chunks shown in UI
```

| Step | File |
|---|---|
| 1. Extract text per page, keep file name + page number | `rag/pdf_loader.py` |
| 2. Chunk with overlap (default ≈500 tokens, 15% overlap). Chunks never cross pages, so each one cites exactly one page | `rag/chunker.py` |
| 3. Embed and store in Chroma | `rag/vector_store.py` |
| 4. Retrieve top-k and build a grounded prompt | `rag/pipeline.py`, `rag/llm.py` |
| 5. Return the answer with citations and show the retrieved chunks | `rag/pipeline.py`, `app.py` |
| 6. Refusal: a low retrieval score means "I don't know" without calling the LLM, and the prompt makes the model say it too when the context lacks the answer | `rag/pipeline.py`, `rag/llm.py` |
| Logging: latency (retrieval / LLM / total), tokens and cost per query go to `logs/queries.jsonl` | `rag/pipeline.py` |

**Design choices**
- **No LangChain/LlamaIndex.** The pipeline is about 300 lines of plain Python, so every step is visible and easy to explain in an interview.
- **Free local embeddings.** Chroma's built-in ONNX MiniLM model runs on CPU, so only the answer step needs an API key.
- **Two-layer refusal.** A similarity threshold alone can't separate answerable from unanswerable questions (see the threshold sweep below). The gate catches obviously off-topic questions for free, and the prompt handles near-misses.
- **Per-session index in the UI**, so visitors of the deployed app never see each other's files.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env   # then put your ANTHROPIC_API_KEY in .env
```

```bash
streamlit run app.py
```

Get an API key at https://platform.claude.com. You can also sign in with `ant auth login` (the Anthropic CLI) instead of setting a key.

Settings (env vars or `.env`): `LLM_MODEL` (default `claude-opus-5-5`), `LLM_EFFORT` (default `low`), `CHUNK_TOKENS` (500), `OVERLAP_RATIO` (0.15), `TOP_K` (4), `MIN_SCORE` (0.25).

Refusal fallbacks are on: if Claude's safety classifier declines a request, the API retries it on a fallback model inside the same call (`fallbacks="default"` in `rag/llm.py`). This doesn't affect normal questions.

---

## Evaluation

The eval uses 3 fictional PDFs (`eval/sample_docs/`: an employee handbook, a product manual and an annual report) and **20 test questions** (`eval/questions.json`): 17 answerable, each with its expected file, page and answer, plus 3 that the documents can't answer. The documents are invented, so the model can't answer from memory.

```bash
python -m eval.make_sample_docs          # (re)generate the sample PDFs
```

```bash
python -m eval.run_eval                  # retrieval only: free, no API key
```

```bash
python -m eval.run_eval --answer         # + answers from Claude, LLM-judged faithfulness/relevance, latency, cost
```

```bash
python -m eval.run_eval --docs my_pdfs/ --questions my_questions.json   # your own data
```

| Metric | How it is measured |
|---|---|
| **Hit rate@k** | The share of answerable questions where a chunk from the expected file + page is among the top-k results (also MRR) |
| **Faithfulness** | An LLM judge rates from 1 to 5 whether every claim is supported by the retrieved passages |
| **Answer relevance** | An LLM judge rates from 1 to 5 whether the answer addresses the question |
| Answer / citation accuracy | The expected keyword is in the answer, and the expected file + page is cited |
| Refusal accuracy | Unanswerable questions get "I don't know" and answerable ones don't |
| **Latency per query** | Average and p95, split into retrieval and LLM time |
| **Cost per query** | Computed from `usage` tokens × the model's price per token (`rag/config.py`) |

### Results: retrieval (measured, CPU)

| chunk tokens | chunks | hit@1 | hit@3 | hit@5 | MRR | retrieval ms |
|---|---|---|---|---|---|---|
| 300 | 12 | 0.94 | 1.00 | 1.00 | 0.96 | ~140 |
| 500 | 12 | 0.94 | 1.00 | 1.00 | 0.96 | ~140 |
| 800 | 12 | 0.94 | 1.00 | 1.00 | 0.96 | ~145 |

The sample pages are short (about 200 words), so every size gives one chunk per page and they tie. Run the comparison on your own longer documents to get a real winner. Smaller sizes do separate on this corpus (120 tokens: hit@3 drops to 0.94). Note that MiniLM reads at most ~256 word-pieces per chunk, so text beyond that in an 800-token chunk is ignored when embedding.

**Refusal threshold sweep (score gate alone):**

| min_score | answerable wrongly refused | unanswerable caught |
|---|---|---|
| 0.25 (default) | 0% | 33% |
| 0.35 | 12% | 67% |
| 0.45 | 24% | 100% |

A stricter gate starts refusing real questions, so the default stays at 0.25 and the prompt catches the remaining unanswerable questions.

### Results: answers

_Run `python -m eval.run_eval --answer` and paste `eval/results/answers_*_summary.json` here (answer accuracy, citation accuracy, refusal accuracy, faithfulness, relevance, average and p95 latency, cost per query)._

---

## Deploy

**Streamlit Community Cloud (recommended)**
1. Push this repo to GitHub.
2. Go to https://share.streamlit.io, click **New app**, pick the repo, and use `app.py` as the main file.
3. Under **Advanced settings → Secrets**, add `ANTHROPIC_API_KEY = "sk-ant-..."`.
4. Deploy, then put the link at the top of this README and on your resume.

**Hugging Face Spaces:** create a Space that runs Streamlit, upload this repo, and add `ANTHROPIC_API_KEY` as a Space secret.

The first run downloads the ~80 MB embedding model once.

---

## Tests

```bash
pytest -q
```

The tests cover chunk overlap and metadata, PDF page extraction, citation parsing, cost math, and both refusal paths. Claude is replaced by a stub, so the tests need no API key.

## Resume bullet (fill in your measured numbers)

> Built a document Q&A app (Python, Streamlit, Chroma, Claude API) that answers only from uploaded PDFs with file + page citations and refuses when evidence is missing. Built a 20-question eval with hit rate@k, LLM-judged faithfulness, latency and cost tracking. Reached hit@3 = __, faithfulness __/5, __ s p95 latency and $__/query.
