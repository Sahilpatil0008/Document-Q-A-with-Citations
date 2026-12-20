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
models:
  - Qwen/Qwen2.5-1.5B-Instruct-GGUF
---

# 📄 Document Q&A with Citations

Upload PDFs and ask anything about them, in your own words (spelling mistakes are fine). Every answer cites its **file name and page number**, the cited page is shown with the supporting sentence **highlighted**, and the app says **"I don't know"** when the documents don't contain the answer.

- **No API key, no GPU, no usage limit, $0 per question.** Answers are written by [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) (4-bit GGUF) running on the CPU with llama.cpp, using only the retrieved passages, with `[n]` citations. Answers stream in as they are written.
- **Retrieval:** hybrid MiniLM ONNX embeddings + BM25 over Chroma, spelling correction from the documents' own vocabulary, a section-heading lookup that skips the table of contents, and each document's title page.
- **Guards:** answers that use words mostly absent from the documents are rejected as outside knowledge, and names are kept as spelled in the PDF.
- Each visitor gets a private in-memory index; uploads are not stored. Your own uploads replace the sample PDFs.

The Space uses free ZeroGPU hardware only because free accounts can't host CPU Spaces; its single GPU function is never called, so visitors use no GPU quota.

Source code, eval and Streamlit version: https://github.com/Sahilpatil0008/Document-Q-A-with-Citations
