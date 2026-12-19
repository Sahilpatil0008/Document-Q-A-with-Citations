"""Evaluate retrieval and answers.

Retrieval only (free, no API key) - compares chunk sizes with hit rate@k and MRR:
    python -m eval.run_eval

Full answers (calls Claude) - adds refusal accuracy, answer accuracy, citation accuracy,
LLM-judged faithfulness and relevance, latency and cost per query:
    python -m eval.run_eval --answer --chunk-sizes 500

Use your own documents and questions:
    python -m eval.run_eval --docs path/to/pdfs --questions my_questions.json
"""
import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path

from rag.config import Settings
from rag.llm import ClaudeClient
from rag.pipeline import DocQA, build_context
from rag.vector_store import VectorStore

HERE = Path(__file__).parent
RESULTS = HERE / "results"

JUDGE_PROMPT = """You are grading a question-answering system that must answer ONLY from the given context.

Context passages:
{context}

Question: {question}
System answer: {answer}

Score two things from 1 (worst) to 5 (best):
- faithfulness: is every claim in the answer supported by the context passages? (5 = fully supported, 1 = mostly unsupported)
- relevance: does the answer directly address the question? (5 = fully, 1 = not at all)

Reply with only a JSON object, for example: {{"faithfulness": 5, "relevance": 4}}"""


def build_qa(docs_dir: Path, chunk_tokens: int, top_k: int, min_score: float) -> DocQA:
    s = Settings()
    s.chunk_tokens, s.top_k, s.min_score = chunk_tokens, top_k, min_score
    store = VectorStore(persist_dir=None, collection=f"eval_{chunk_tokens}_{int(time.time() * 1000)}")
    qa = DocQA(s, store=store, log_path=None)
    for pdf in sorted(docs_dir.glob("*.pdf")):
        qa.ingest_file(pdf)
    return qa


def is_hit(chunk, q) -> bool:
    return chunk.source == q["source"] and chunk.page == q["page"]


def retrieval_eval(qa: DocQA, questions: list[dict], ks: list[int]) -> dict:
    answerable = [q for q in questions if q["source"]]
    hits = {k: 0 for k in ks}
    rr, latencies = [], []
    top_scores_ans, top_scores_unans = [], []
    for q in questions:
        t0 = time.perf_counter()
        results = qa.retrieve(q["question"], k=max(ks))
        latencies.append((time.perf_counter() - t0) * 1000)
        top = results[0].score if results else 0.0
        if not q["source"]:
            top_scores_unans.append(top)
            continue
        top_scores_ans.append(top)
        rank = next((i for i, c in enumerate(results, start=1) if is_hit(c, q)), None)
        rr.append(1 / rank if rank else 0.0)
        for k in ks:
            hits[k] += int(rank is not None and rank <= k)
    out = {f"hit@{k}": hits[k] / len(answerable) for k in ks}
    out["mrr"] = statistics.mean(rr)
    out["retrieval_ms_avg"] = statistics.mean(latencies)
    out["top_score_answerable_avg"] = statistics.mean(top_scores_ans)
    out["top_score_unanswerable_avg"] = statistics.mean(top_scores_unans) if top_scores_unans else None
    out["chunks"] = qa.store.count()
    out["_top_ans"], out["_top_unans"] = top_scores_ans, top_scores_unans
    return out


def threshold_sweep(top_ans: list[float], top_unans: list[float]) -> None:
    """How well does the score gate alone separate answerable from unanswerable questions?"""
    print("\nRefusal threshold sweep (score gate only; the LLM prompt is a second line of defence):")
    print("  min_score | answerable wrongly refused | unanswerable caught by gate")
    for t in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:
        fr = sum(s < t for s in top_ans) / len(top_ans)
        caught = sum(s < t for s in top_unans) / len(top_unans) if top_unans else float("nan")
        print(f"  {t:>9.2f} | {fr:>26.0%} | {caught:>27.0%}")


def judge(llm: ClaudeClient, context: str, question: str, answer: str) -> dict:
    res = llm.complete("You are a strict, fair evaluator.", JUDGE_PROMPT.format(
        context=context, question=question, answer=answer))
    m = re.search(r"\{.*\}", res.text, re.S)
    try:
        scores = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        scores = {}
    return {"faithfulness": scores.get("faithfulness"), "relevance": scores.get("relevance"), "judge_cost": res.cost_usd}


def answer_eval(qa: DocQA, questions: list[dict], use_judge: bool) -> tuple[dict, list[dict]]:
    rows = []
    for q in questions:
        ans = qa.ask(q["question"])
        expected_refusal = q["source"] is None
        row = {
            "id": q["id"], "question": q["question"], "answer": ans.answer,
            "refused": ans.refused, "expected_refusal": expected_refusal,
            "refusal_correct": ans.refused == expected_refusal,
            "latency_ms": round(ans.total_ms), "cost_usd": ans.cost_usd,
            "input_tokens": ans.input_tokens, "output_tokens": ans.output_tokens,
        }
        if not expected_refusal:
            text = ans.answer.lower()
            row["answer_correct"] = (not ans.refused) and any(k.lower() in text for k in q["keywords"])
            row["citation_correct"] = any(c.source == q["source"] and c.page == q["page"] for c in ans.citations)
        if use_judge and not ans.refused:
            j = judge(qa.llm, build_context(ans.retrieved), q["question"], ans.answer)
            row.update(faithfulness=j["faithfulness"], relevance=j["relevance"])
            row["judge_cost_usd"] = j["judge_cost"]
        rows.append(row)
        print(f"  Q{q['id']:>2} {'REFUSED' if ans.refused else 'answered'} "
              f"{row['latency_ms']:>6} ms  ${row['cost_usd']:.4f}  {ans.answer[:70]!r}")

    ans_rows = [r for r in rows if not r["expected_refusal"]]
    llm_rows = [r for r in rows if r["cost_usd"] > 0]
    lat = sorted(r["latency_ms"] for r in rows)

    def avg(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(statistics.mean(vals), 2) if vals else None

    summary = {
        "answer_accuracy": statistics.mean(r["answer_correct"] for r in ans_rows),
        "citation_accuracy": statistics.mean(r["citation_correct"] for r in ans_rows),
        "refusal_accuracy": statistics.mean(r["refusal_correct"] for r in rows),
        "faithfulness_avg_1to5": avg("faithfulness"),
        "relevance_avg_1to5": avg("relevance"),
        "latency_ms_avg": round(statistics.mean(lat)),
        "latency_ms_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
        "cost_usd_per_query_avg": statistics.mean(r["cost_usd"] for r in rows),
        "cost_usd_per_llm_call_avg": statistics.mean(r["cost_usd"] for r in llm_rows) if llm_rows else 0.0,
        "cost_usd_total": sum(r["cost_usd"] for r in rows),
    }
    return summary, rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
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
    p.add_argument("--top-k", type=int, default=4, help="chunks sent to the LLM in --answer mode")
    p.add_argument("--min-score", type=float, default=Settings().min_score)
    p.add_argument("--answer", action="store_true", help="also generate answers with Claude (costs money)")
    p.add_argument("--no-judge", action="store_true", help="skip LLM-judged faithfulness/relevance")
    args = p.parse_args()

    if not list(args.docs.glob("*.pdf")):
        raise SystemExit(f"No PDFs in {args.docs}. Run: python -m eval.make_sample_docs")
    questions = json.loads(args.questions.read_text())

    print(f"\n== Retrieval: {len(questions)} questions, chunk sizes {args.chunk_sizes} ==")
    table = []
    for size in args.chunk_sizes:
        qa = build_qa(args.docs, size, args.top_k, args.min_score)
        r = retrieval_eval(qa, questions, args.k)
        table.append({"chunk_tokens": size, **r})
    header = ["chunk_tokens", "chunks"] + [f"hit@{k}" for k in args.k] + [
        "mrr", "retrieval_ms_avg", "top_score_answerable_avg", "top_score_unanswerable_avg"]
    print(" | ".join(f"{h:>14}" for h in header))
    for row in table:
        print(" | ".join(f"{row[h]:>14.3f}" if isinstance(row[h], float) else f"{row[h]:>14}" for h in header))
    for row in table:
        row["_sweep"] = (row.pop("_top_ans"), row.pop("_top_unans"))
    best = max(table, key=lambda r: (r[f"hit@{args.k[1] if len(args.k) > 1 else args.k[0]}"], r["mrr"]))
    print(f"\nBest chunk size by hit rate then MRR: {best['chunk_tokens']} tokens")
    threshold_sweep(*best.pop("_sweep"))
    for row in table:
        row.pop("_sweep", None)
    write_csv(RESULTS / "retrieval.csv", table)

    if args.answer:
        size = args.chunk_sizes[0] if len(args.chunk_sizes) == 1 else best["chunk_tokens"]
        print(f"\n== Answers with Claude (chunk size {size}, top-k {args.top_k}, min score {args.min_score}) ==")
        qa = build_qa(args.docs, size, args.top_k, args.min_score)
        summary, rows = answer_eval(qa, questions, use_judge=not args.no_judge)
        print("\n" + json.dumps(summary, indent=2))
        write_csv(RESULTS / f"answers_{size}.csv", rows)
        (RESULTS / f"answers_{size}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults written to {RESULTS}/")


if __name__ == "__main__":
    main()
