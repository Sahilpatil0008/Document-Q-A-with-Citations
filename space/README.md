---
title: Document Q&A with Citations
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
python_version: "3.12"
short_description: Ask PDFs; quoted answers cited by file + page
pinned: false
---

# 📄 Document Q&A with Citations

Upload PDFs and ask questions. Every answer is **quoted from the documents** with its **file name and page number**, the cited page is shown with the quote **highlighted**, and the app says **"I don't know"** when the documents don't contain the answer.

- **No LLM, no API key, $0 per question.** Hybrid retrieval (MiniLM ONNX embeddings + BM25) over Chroma, then extractive answering: the best sentences are copied word for word, so answers can't contain anything the PDF doesn't say.
- **Evaluated** on 20 questions over 3 sample PDFs: 100% answer, citation and refusal accuracy, hit@3 = 1.0, ~20 ms per query.
- Runs on CPU. The ZeroGPU function is a required placeholder and is never called, so visitors use no GPU quota.
- Each visitor gets a private in-memory index; uploads are not stored.

Source code, eval and Streamlit version: https://github.com/Sahilpatil0008/Document-Q-A-with-Citations
