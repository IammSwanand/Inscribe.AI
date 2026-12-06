# eval/evaluate.py
"""
Evaluation Runner for Inscribe.AI
Benchmarks retrieval recall@5, factual accuracy, LLM-as-judge faithfulness/accuracy,
refusal precision, citations, latency breakdown, and token usage.
"""

import os
import re
import sys
import json
import time
import argparse
import statistics
from pathlib import Path
from dotenv import load_dotenv

EVAL_DIR = Path(__file__).resolve().parent
# Support running from either root/eval or Inscribe.AI/eval
if (EVAL_DIR.parent / "ingest.py").exists():
    INSCRIBE_DIR = EVAL_DIR.parent
else:
    INSCRIBE_DIR = EVAL_DIR.parent / "Inscribe.AI"

# Load API keys from Inscribe.AI/.env, then isolate eval storage from app storage
load_dotenv(INSCRIBE_DIR / ".env")
os.environ["CHROMA_PERSIST_DIR"] = str(EVAL_DIR / "chroma_eval_db")
os.environ["ENCRYPTED_FILES_DIR"] = str(EVAL_DIR / ".tmp_encrypted")

sys.path.insert(0, str(INSCRIBE_DIR))

from ingest import ingest_file, get_client, COLLECTION_NAME
from search import answer_query, get_retriever, get_llm
from agent import answer_agent_query
from router import answer_adaptive_query


def _normalize_text(text: str) -> str:
    """Normalize Unicode spaces and hyphens so exact comparisons don't fail on NBSP/thin spaces."""
    text = text.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2011", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def _has_valid_citation(answer: str) -> bool:
    """Check for inline citations referencing filename or page number."""
    if re.search(r"[\[\【][^\]\】]*(?:page\s*\d+|\.txt|\.pdf|\.docx)[^\]\】]*[\]\】]", answer, re.IGNORECASE):
        return True
    if re.search(r"source\s*:\s*\*?[^*\n]*(?:\.txt|\.pdf|\.docx).*?page\s*\d+", answer, re.IGNORECASE):
        return True
    return False


def _judge_answer(judge_llm, question: str, expected_answer: str, actual_answer: str, context_snippets: str) -> dict:
    """Use LLM-as-judge to evaluate semantic accuracy and faithfulness to retrieved context."""
    judge_prompt = f"""You are a strict legal RAG evaluator. Grade the actual answer on two binary criteria:
1. "accurate": Does the actual answer convey the same core legal facts as the expected answer? (Allow equivalent number formatting like "180 days" vs "one hundred eighty (180) days", or "$2,000,000" vs "$2,000,000 per occurrence" if clear.)
2. "faithful": Is every factual claim in the actual answer strictly supported by the retrieved context (or is it a proper "Not found in the documents." refusal)?

Question: {question}
Expected Answer: {expected_answer}
Retrieved Context:
{context_snippets[:6500]}

Actual Answer:
{actual_answer}

Reply ONLY with valid JSON: {{"accurate": true/false, "faithful": true/false, "reason": "short 1-sentence explanation"}}"""

    try:
        resp = judge_llm.invoke(judge_prompt)
        raw = (resp.content if hasattr(resp, "content") else str(resp)).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            return {
                "accurate": bool(parsed.get("accurate", False)),
                "faithful": bool(parsed.get("faithful", False)),
                "reason": str(parsed.get("reason", "")),
            }
    except Exception as e:
        return {"accurate": None, "faithful": None, "reason": f"Judge error: {e}"}
    return {"accurate": None, "faithful": None, "reason": "Unparseable judge response"}


def ingest_benchmark_documents(doc_dir: Path, strategy: str | None = None):
    """Reset the isolated eval collection and ingest benchmark documents."""
    print(f"\n📂 Ingesting benchmark documents from: {doc_dir} (strategy={strategy or 'default'})")
    doc_files = sorted(
        list(doc_dir.glob("*.txt"))
        + list(doc_dir.glob("*.pdf"))
        + list(doc_dir.glob("*.docx"))
    )

    if not doc_files:
        print(f"❌ No document files found in {doc_dir}")
        return

    client = get_client()
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
        print(f"🧹 Cleared previous '{COLLECTION_NAME}' eval collection.")

    for doc_path in doc_files:
        with open(doc_path, "rb") as f:
            file_bytes = f.read()
        res = ingest_file(
            filename=doc_path.name,
            file_bytes=file_bytes,
            uploader="benchmark_runner",
            strategy=strategy,
        )
        print(f"  ✓ {res['file']} -> {res['added']} chunks ingested ({res.get('strategy')})")
    print("✅ Benchmark documents successfully indexed in isolated eval ChromaDB!\n")


def _extract_doc_page_pairs(docs) -> set[tuple[str, int]]:
    pairs = set()
    for d in docs:
        src = str(d.metadata.get("source_file", ""))
        raw_page = d.metadata.get("page", 0)
        try:
            page = int(raw_page)
        except (TypeError, ValueError):
            page = 0
        pairs.add((src, page))
    return pairs


def evaluate(
    test_cases_path: Path,
    output_path: Path,
    limit: int = 0,
    delay: float = 0.5,
    use_judge: bool = True,
    model_name: str | None = None,
    retrieval_only: bool = False,
    agentic: bool = False,
    auto_route: bool = False,
    max_steps: int = 5,
):
    """Run test cases through the RAG pipeline and measure metrics."""
    with open(test_cases_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    if limit and limit > 0:
        test_cases = test_cases[:limit]

    if not retrieval_only and not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing. Set it in Inscribe.AI/.env before running evaluation.")

    mode_str = "retrieval_only" if retrieval_only else (
        f"adaptive(max_steps={max_steps}), judge={'ON' if use_judge else 'OFF'}"
        if auto_route
        else (
            f"agentic(max_steps={max_steps}), judge={'ON' if use_judge else 'OFF'}"
            if agentic
            else f"fixed, judge={'ON' if use_judge else 'OFF'}"
        )
    )
    print(f"🚀 Starting evaluation on {len(test_cases)} test cases ({mode_str})...\n")
    retriever = get_retriever()
    llm = None if retrieval_only else get_llm(model_name=model_name)

    results = []
    latencies = []
    retrieval_latencies = []
    generation_latencies = []
    token_counts = []
    step_counts = []
    cost_values = []
    recall_at_5_hits = []
    recall_all_hits = []
    factual_hits = []
    judge_acc_hits = []
    judge_faith_hits = []
    refusal_hits = []
    citation_hits = []
    error_count = 0

    for idx, tc in enumerate(test_cases, 1):
        tc_id = tc["id"]
        category = tc["category"]
        question = tc["question"]
        expected_answer = tc["expected_answer"]
        gt_docs = tc.get("ground_truth_docs", [])
        gt_pages = tc.get("ground_truth_pages", [])
        keywords = tc.get("keywords", [])

        print(f"[{idx}/{len(test_cases)}] Evaluating {tc_id} ({category}): {question[:60]}...")

        is_error = False
        agent_trace = {}
        start_time = time.perf_counter()
        if retrieval_only:
            source_docs = retriever.invoke(question)
            latency = time.perf_counter() - start_time
            answer = "[RETRIEVAL_ONLY]"
            sources = [
                {"source": d.metadata.get("source_file", ""), "page": d.metadata.get("page", 1)}
                for d in source_docs
            ]
            metrics = {"retrieval_sec": round(latency, 3), "generation_sec": 0.0, "total_tokens": 0}
        else:
            try:
                if auto_route:
                    response = answer_adaptive_query(
                        question, retriever=retriever, llm=llm, max_steps=max_steps
                    )
                elif agentic:
                    response = answer_agent_query(
                        question, retriever=retriever, llm=llm, max_steps=max_steps
                    )
                else:
                    response = answer_query(question, retriever=retriever, llm=llm)
                latency = time.perf_counter() - start_time
                answer = response.get("result", "").strip()
                source_docs = response.get("source_documents", [])
                sources = response.get("sources", [])
                metrics = response.get("metrics", {})
                agent_trace = response.get("agent_trace", {})
            except Exception as e:
                latency = time.perf_counter() - start_time
                is_error = True
                error_count += 1
                answer = f"ERROR: {str(e)}"
                # Still evaluate retrieval even if LLM API hit rate limit
                try:
                    source_docs = retriever.invoke(question)
                    sources = [
                        {"source": d.metadata.get("source_file", ""), "page": d.metadata.get("page", 1)}
                        for d in source_docs
                    ]
                except Exception:
                    source_docs = []
                    sources = []
                metrics = {}
                print(f"  ⚠️ Error on {tc_id}: {e}")

        if not is_error:
            latencies.append(latency)
        if metrics.get("retrieval_sec") is not None:
            retrieval_latencies.append(metrics["retrieval_sec"])
        if metrics.get("generation_sec") is not None:
            generation_latencies.append(metrics["generation_sec"])
        if metrics.get("total_tokens"):
            token_counts.append(metrics["total_tokens"])
        if metrics.get("steps") is not None and not is_error:
            step_counts.append(metrics["steps"])
        if metrics.get("estimated_cost_usd") is not None and not is_error:
            cost_values.append(metrics["estimated_cost_usd"])

        # 1. Exact (source_file, page) Retrieval Recall Check
        if not gt_docs:
            retrieval_top5_success = None
            retrieval_all_success = None
        else:
            top5_pairs = _extract_doc_page_pairs(source_docs[:5])
            all_pairs = _extract_doc_page_pairs(source_docs)
            if len(gt_docs) == 1 and len(gt_pages) >= 1:
                acceptable = {(gt_docs[0], int(p)) for p in gt_pages}
                retrieval_top5_success = len(acceptable.intersection(top5_pairs)) > 0
                retrieval_all_success = len(acceptable.intersection(all_pairs)) > 0
            else:
                expected_pairs = set(zip(gt_docs, [int(p) for p in gt_pages]))
                retrieval_top5_success = expected_pairs.issubset(top5_pairs)
                retrieval_all_success = expected_pairs.issubset(all_pairs)
            recall_at_5_hits.append(retrieval_top5_success)
            recall_all_hits.append(retrieval_all_success)

        # 2-4. Generation metrics (skip if retrieval-only or API error)
        if retrieval_only or is_error:
            refusal_correct = None
            factual_accuracy = None
            has_citation = None
        else:
            is_refusal_expected = category == "unanswerable"
            norm_answer = _normalize_text(answer)
            refusal_markers = (
                "not found in the documents",
                "does not identify",
                "does not mention",
                "does not specify",
                "does not contain",
                "does not provide",
                "no mention of",
                "not mentioned in the",
                "not specified in the",
                "not present in the",
            )
            did_refuse = any(m in norm_answer for m in refusal_markers)

            if is_refusal_expected:
                refusal_correct = did_refuse
                refusal_hits.append(refusal_correct)
            else:
                refusal_correct = None

            if keywords:
                keyword_matches = [_normalize_text(kw) in norm_answer for kw in keywords]
                factual_accuracy = sum(keyword_matches) / len(keyword_matches)
                factual_hits.append(factual_accuracy >= 0.5)
            else:
                factual_accuracy = 1.0 if did_refuse else 0.0
                if is_refusal_expected:
                    factual_hits.append(did_refuse)

            has_citation = _has_valid_citation(answer)
            if category in ["single_doc", "multi_doc"]:
                citation_hits.append(has_citation)

        # 5. LLM-as-Judge Scoring
        judge_res = {"accurate": None, "faithful": None, "reason": ""}
        if use_judge and not retrieval_only and not is_error:
            ctx = "\n\n".join(
                f"[{d.metadata.get('source_file', '')}, page {d.metadata.get('page', 1)}]\n{d.page_content}"
                for d in source_docs
            )
            judge_res = _judge_answer(llm, question, expected_answer, answer, ctx)
            if judge_res["accurate"] is not None:
                judge_acc_hits.append(judge_res["accurate"])
            if judge_res["faithful"] is not None:
                judge_faith_hits.append(judge_res["faithful"])

        rerank_scores = [d.metadata.get("rerank_score") for d in source_docs if "rerank_score" in d.metadata]

        results.append({
            "id": tc_id,
            "category": category,
            "question": question,
            "latency_sec": round(latency, 3),
            "retrieval_sec": metrics.get("retrieval_sec"),
            "generation_sec": metrics.get("generation_sec"),
            "total_tokens": metrics.get("total_tokens"),
            "retrieval_recall_at_5": retrieval_top5_success,
            "retrieval_recall_all": retrieval_all_success,
            "retrieved_count": len(source_docs),
            "rerank_scores": rerank_scores,
            "retrieved_sources": sources,
            "factual_match_rate": round(factual_accuracy, 3) if factual_accuracy is not None else None,
            "judge_accurate": judge_res["accurate"],
            "judge_faithful": judge_res["faithful"],
            "judge_reason": judge_res["reason"],
            "refused_properly": refusal_correct,
            "has_citation": has_citation,
            "steps": agent_trace.get("steps", 1 if not is_error else 0),
            "stop_reason": agent_trace.get("stop_reason", "single_pass" if not is_error else "error"),
            "tool_calls": agent_trace.get("tool_calls", []),
            "estimated_cost_usd": metrics.get("estimated_cost_usd"),
            "answer_preview": answer[:300],
        })

        if delay > 0 and idx < len(test_cases):
            time.sleep(delay)

    # Summary calculations
    recall_at_5 = (sum(recall_at_5_hits) / len(recall_at_5_hits) * 100) if recall_at_5_hits else 0.0
    recall_all = (sum(recall_all_hits) / len(recall_all_hits) * 100) if recall_all_hits else 0.0
    accuracy = (sum(factual_hits) / len(factual_hits) * 100) if factual_hits else 0.0
    judge_acc = (sum(judge_acc_hits) / len(judge_acc_hits) * 100) if judge_acc_hits else None
    judge_faith = (sum(judge_faith_hits) / len(judge_faith_hits) * 100) if judge_faith_hits else None
    refusal_rate = (sum(refusal_hits) / len(refusal_hits) * 100) if refusal_hits else 0.0
    citation_rate = (sum(citation_hits) / len(citation_hits) * 100) if citation_hits else 0.0
    avg_latency = float(statistics.mean(latencies)) if latencies else 0.0
    sorted_lat = sorted(latencies)
    p95_idx = max(0, int(0.95 * len(sorted_lat)) - 1)
    p95_latency = float(sorted_lat[p95_idx]) if sorted_lat else 0.0

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pipeline": (
            "adaptive_router_hybrid_rag"
            if auto_route
            else ("agentic_tool_calling_hybrid_rag" if agentic else "hybrid_bm25_vector_rrf_cross_encoder")
        ),
        "total_test_cases": len(test_cases),
        "error_count": error_count,
        "retrieval_recall_at_5_pct": round(recall_at_5, 1),
        "retrieval_recall_all_pct": round(recall_all, 1),
        "factual_accuracy_pct": round(accuracy, 1),
        "llm_judge_accuracy_pct": round(judge_acc, 1) if judge_acc is not None else None,
        "llm_judge_faithfulness_pct": round(judge_faith, 1) if judge_faith is not None else None,
        "refusal_accuracy_pct": round(refusal_rate, 1),
        "citation_rate_pct": round(citation_rate, 1),
        "average_latency_sec": round(avg_latency, 2),
        "p95_latency_sec": round(p95_latency, 2),
        "avg_retrieval_sec": round(float(statistics.mean(retrieval_latencies)), 3) if retrieval_latencies else None,
        "avg_generation_sec": round(float(statistics.mean(generation_latencies)), 3) if generation_latencies else None,
        "avg_tokens_per_query": round(float(statistics.mean(token_counts)), 1) if token_counts else None,
        "avg_steps": round(float(statistics.mean(step_counts)), 2) if step_counts else None,
        "avg_cost_usd": round(float(statistics.mean(cost_values)), 6) if cost_values else None,
        "total_cost_usd": round(float(sum(cost_values)), 6) if cost_values else None,
        "detailed_results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("📊 EVALUATION BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Total Test Cases        : {summary['total_test_cases']}")
    if summary.get("error_count"):
        print(f"API Errors              : {summary['error_count']}")
    print(f"Retrieval Recall@5      : {summary['retrieval_recall_at_5_pct']}%")
    print(f"Retrieval Recall@All    : {summary['retrieval_recall_all_pct']}%")
    if not retrieval_only:
        print(f"Keyword Accuracy        : {summary['factual_accuracy_pct']}%")
        if summary["llm_judge_accuracy_pct"] is not None:
            print(f"LLM-Judge Accuracy      : {summary['llm_judge_accuracy_pct']}%")
            print(f"LLM-Judge Faithfulness  : {summary['llm_judge_faithfulness_pct']}%")
        print(f"Refusal Precision       : {summary['refusal_accuracy_pct']}%")
        print(f"Citation Grounding      : {summary['citation_rate_pct']}%")
    print(f"Average Latency         : {summary['average_latency_sec']}s")
    print(f"P95 Latency             : {summary['p95_latency_sec']}s")
    if summary["avg_retrieval_sec"] is not None:
        print(f"Avg Retrieval / Gen     : {summary['avg_retrieval_sec']}s / {summary['avg_generation_sec']}s")
    if summary["avg_tokens_per_query"] is not None:
        print(f"Avg Tokens / Query      : {summary['avg_tokens_per_query']}")
    if summary.get("avg_steps") is not None:
        print(f"Avg Steps               : {summary['avg_steps']}")
    if summary.get("total_cost_usd") is not None:
        print(f"Avg / Total Cost (USD)  : ${summary['avg_cost_usd']} / ${summary['total_cost_usd']}")
    print(f"Output saved to         : {output_path}")
    print("=" * 60 + "\n")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Inscribe.AI Benchmark Evaluation")
    parser.add_argument("--ingest", action="store_true", help="Ingest benchmark documents first")
    parser.add_argument("--doc-dir", default=str(EVAL_DIR / "documents"), help="Path to benchmark docs")
    parser.add_argument("--test-cases", default=str(EVAL_DIR / "test_cases.json"), help="Path to test cases")
    parser.add_argument("--output", default=str(EVAL_DIR / "results_hybrid.json"), help="Output results path")
    parser.add_argument("--limit", type=int, default=0, help="Run only first N test cases (0 = all)")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds to wait between queries")
    parser.add_argument("--no-judge", action="store_true", help="Disable LLM-as-judge scoring")
    parser.add_argument("--model", default=None, help="Groq model override (default from GROQ_MODEL or openai/gpt-oss-20b)")
    parser.add_argument("--strategy", default=None, choices=["recursive", "parent_child", "section_aware"], help="Chunking strategy for --ingest")
    parser.add_argument("--retrieval-only", action="store_true", help="Benchmark retrieval Recall@5 only (0 LLM tokens)")
    parser.add_argument("--agentic", action="store_true", help="Use bounded multi-step tool-calling agent (agent.py)")
    parser.add_argument("--auto", action="store_true", help="Use adaptive router (Fixed for single-doc, Agentic for multi-doc/escalation)")
    parser.add_argument("--max-steps", type=int, default=5, help="Max tool-calling steps in agentic/adaptive mode")
    args = parser.parse_args()

    if args.ingest:
        ingest_benchmark_documents(Path(args.doc_dir), strategy=args.strategy)

    evaluate(
        Path(args.test_cases),
        Path(args.output),
        limit=args.limit,
        delay=0 if args.retrieval_only else args.delay,
        use_judge=not args.no_judge,
        model_name=args.model,
        retrieval_only=args.retrieval_only,
        agentic=args.agentic,
        auto_route=args.auto,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
