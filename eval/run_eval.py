"""Evaluate the whole pipeline offline: free, no API key.

    python -m eval.run_eval                       # sample docs, chunk sizes 300 / 500 / 800
    python -m eval.run_eval --docs my_pdfs/ --questions my_questions.json

Metrics per chunk size:
  hit@k            share of answerable questions whose expected file+page is in the top-k chunks
  mrr              mean reciprocal rank of the first correct chunk
  answer_acc       answer contains the expected keyword (and was not refused)
  citation_acc     the expected file+page is among the citations
  refusal_acc      unanswerable -> "I don't know", answerable -> an answer
  faithfulness     share of answer sentences found word for word on the cited PDF page
  relevance        embedding cosine similarity between question and answer (0..1)
  latency          average and p95 per query (ms); cost is always $0
"""
import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path

from rag.answerer import relevance
from rag.config import Settings
from rag.pdf_loader import load_pdf
from rag.pipeline import DocQA
from rag import vector_store
from rag.vector_store import VectorStore

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def build_qa(docs_dir: Path, chunk_tokens: int, top_k: int, min_confidence: float) -> DocQA:
    s = Settings()
    s.chunk_tokens, s.top_k, s.min_confidence = chunk_tokens, top_k, min_confidence
    store = VectorStore(persist_dir=None, collection=f"eval_{chunk_tokens}_{int(time.time() * 1000)}")
    qa = DocQA(s, store=store, log_path=None)
    for pdf in sorted(docs_dir.glob("*.pdf")):
        qa.ingest_file(pdf)
    return qa


def evaluate(qa: DocQA, questions: list[dict], pages: dict, ks: list[int]) -> tuple[dict, list[dict]]:
    rows = []
    for q in questions:
        ranked = qa.retrieve(q["question"], k=max(ks))
        ans = qa.ask(q["question"])
        answerable = q["source"] is not None
        row = {"id": q["id"], "question": q["question"], "answerable": answerable,
               "refused": ans.refused, "confidence": round(ans.confidence, 3),
               "latency_ms": round(ans.total_ms, 1), "answer": ans.answer}
        row["refusal_correct"] = ans.refused != answerable
        if answerable:
            rank = next((i for i, c in enumerate(ranked, 1) if (c.source, c.page) == (q["source"], q["page"])), None)
            row["rank"] = rank
            text = ans.answer.lower()
            row["answer_correct"] = not ans.refused and any(k.lower() in text for k in q["keywords"])
            row["citation_correct"] = any((c.source, c.page) == (q["source"], q["page"]) for c in ans.citations)
        if not ans.refused:
            # Faithfulness: every quoted sentence must appear on the page it cites.
            quotes = [(c, s) for c in ans.citations for s in re.split(r"(?<=[.!?])\s+", c.quote) if s.strip()]
            ok = sum(norm(s) in pages.get((c.source, c.page), "") for c, s in quotes)
            row["faithfulness"] = ok / len(quotes) if quotes else 0.0
            row["relevance"] = round(relevance(q["question"], re.sub(r"\s*\[\d+\]", "", ans.answer)), 3)
        rows.append(row)

    ans_rows = [r for r in rows if r["answerable"]]
    answered = [r for r in rows if not r["refused"]]
    lat = sorted(r["latency_ms"] for r in rows)
    summary = {f"hit@{k}": statistics.mean(r["rank"] is not None and r["rank"] <= k for r in ans_rows) for k in ks}
    summary.update({
        "mrr": statistics.mean(1 / r["rank"] if r["rank"] else 0 for r in ans_rows),
        "answer_acc": statistics.mean(r["answer_correct"] for r in ans_rows),
        "citation_acc": statistics.mean(r["citation_correct"] for r in ans_rows),
        "refusal_acc": statistics.mean(r["refusal_correct"] for r in rows),
        "faithfulness": statistics.mean(r["faithfulness"] for r in answered) if answered else 0.0,
        "relevance": statistics.mean(r["relevance"] for r in answered) if answered else 0.0,
        "latency_ms_avg": statistics.mean(lat),
        "latency_ms_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
        "cost_usd_per_query": 0.0,
        "chunks": qa.store.count(),
    })
    return summary, rows


def threshold_sweep(rows: list[dict]) -> None:
    ans = [r["confidence"] for r in rows if r["answerable"]]
    unans = [r["confidence"] for r in rows if not r["answerable"]]
    print("\n\"I don't know\" threshold sweep (confidence below threshold -> refuse):")
    print("  threshold | answerable wrongly refused | unanswerable correctly refused")
    for t in [0.30, 0.35, 0.40, 0.45, 0.50]:
        fr = sum(c < t for c in ans) / len(ans)
        caught = sum(c < t for c in unans) / len(unans) if unans else float("nan")
        print(f"  {t:>9.2f} | {fr:>26.0%} | {caught:>30.0%}")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docs", type=Path, default=HERE / "sample_docs")
    p.add_argument("--questions", type=Path, default=HERE / "questions.json")
    p.add_argument("--chunk-sizes", type=int, nargs="+", default=[300, 500, 800])
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--top-k", type=int, default=Settings().top_k)
    p.add_argument("--min-confidence", type=float, default=Settings().min_confidence)
    args = p.parse_args()

    pdfs = sorted(args.docs.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {args.docs}. Run: python -m eval.make_sample_docs")
    questions = json.loads(args.questions.read_text())
    pages = {(pg.source, pg.page): norm(pg.text) for pdf in pdfs for pg in load_pdf(pdf)}

    print(f"{len(questions)} questions ({sum(q['source'] is not None for q in questions)} answerable), "
          f"{len(pdfs)} PDFs, top-k {args.top_k}, threshold {args.min_confidence}\n")
    cols = [f"hit@{k}" for k in args.k] + ["mrr", "answer_acc", "citation_acc", "refusal_acc",
                                            "faithfulness", "relevance", "latency_ms_avg", "latency_ms_p95"]
    print(f"{'chunk':>6} {'chunks':>6} " + " ".join(f"{c:>13}" for c in cols))
    table, all_rows = [], {}
    for size in args.chunk_sizes:
        qa = build_qa(args.docs, size, args.top_k, args.min_confidence)
        qa.ask("warm-up")  # loads the embedding model so latency numbers are per query
        vector_store._CACHE.clear()  # measure every chunk size cold
        summary, rows = evaluate(qa, questions, pages, args.k)
        table.append({"chunk_tokens": size, **summary})
        all_rows[size] = rows
        print(f"{size:>6} {summary['chunks']:>6} " + " ".join(f"{summary[c]:>13.3f}" for c in cols))

    best = max(table, key=lambda r: (r["answer_acc"] + r["refusal_acc"], r["citation_acc"], r["mrr"], -r["chunk_tokens"]))
    print(f"\nBest chunk size: {best['chunk_tokens']} tokens "
          "(by answer + refusal accuracy, then citations, MRR; ties go to the smaller chunk)")
    threshold_sweep(all_rows[best["chunk_tokens"]])

    write_csv(RESULTS / "summary.csv", table)
    write_csv(RESULTS / f"answers_{best['chunk_tokens']}.csv", all_rows[best["chunk_tokens"]])
    (RESULTS / "summary.json").write_text(json.dumps({"best_chunk_tokens": best["chunk_tokens"], "runs": table}, indent=2))
    print(f"\nResults written to {RESULTS}/")


if __name__ == "__main__":
    main()
