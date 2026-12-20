---
title: Document Q&A with Citations
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
python_version: "3.12"
short_description: Ask PDFs; answers cited by file + page, no API key
pinned: false
startup_duration_timeout: 1h
models:
  - Qwen/Qwen2.5-7B-Instruct
---

# 📄 Document Q&A with Citations

Upload PDFs and ask questions. Every answer cites its **file name and page number**, the cited page is shown with the supporting sentence **highlighted**, and the app says **"I don't know"** when the documents don't contain the answer.

- **No API key, $0 per question.** Answers are written by the open [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) model running on this Space's free ZeroGPU, using only the retrieved passages, with `[n]` citations after each sentence.
- **Retrieval:** hybrid MiniLM ONNX embeddings + BM25 over Chroma, plus a section-heading lookup (questions like "future scope" or "abstract" go to that section, not the table of contents) and the first page of each document (title, authors, guide, organisation).
- **Fallback:** if the GPU is busy or a visitor's ZeroGPU quota is used up, the app answers by quoting the best sentences word for word instead of failing.
- Each visitor gets a private in-memory index; uploads are not stored.

Source code, eval and Streamlit version: https://github.com/Sahilpatil0008/Document-Q-A-with-Citations
