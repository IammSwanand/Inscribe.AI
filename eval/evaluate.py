# eval/evaluate.py
"""
Evaluation Runner for Inscribe.AI
Benchmarks retrieval recall@5, factual accuracy, refusal precision, citations, and latency.
"""

import os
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
from search import answer_query, get_retrieval_qa


def ingest_benchmark_documents(doc_dir: Path):
    """Reset the isolated eval collection and ingest benchmark documents."""
    print(f"\n📂 Ingesting benchmark documents from: {doc_dir}")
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
        res = ingest_file(filename=doc_path.name, file_bytes=file_bytes, uploader="benchmark_runner")
        print(f"  ✓ {res['file']} -> {res['added']} chunks ingested")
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


def evaluate(test_cases_path: Path, output_path: Path, limit: int = 0, delay: float = 1.0):
    """Run test cases through the RAG pipeline and measure metrics."""
    with open(test_cases_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    if limit and limit > 0:
        test_cases = test_cases[:limit]

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing. Set it in Inscribe.AI/.env before running evaluation.")

    print(f"🚀 Starting evaluation on {len(test_cases)} test cases...\n")
    qa_chain = get_retrieval_qa()

    results = []
    latencies = []
    recall_at_5_hits = []
    recall_all_hits = []
    factual_hits = []
    refusal_hits = []
    citation_hits = []

    for idx, tc in enumerate(test_cases, 1):
        tc_id = tc["id"]
        category = tc["category"]
        question = tc["question"]
        gt_docs = tc.get("ground_truth_docs", [])
        gt_pages = tc.get("ground_truth_pages", [])
        keywords = tc.get("keywords", [])

        print(f"[{idx}/{len(test_cases)}] Evaluating {tc_id} ({category}): {question[:60]}...")

        start_time = time.perf_counter()
        try:
            response = answer_query(question, qa=qa_chain)
            latency = time.perf_counter() - start_time
            answer = response.get("result", "").strip()
            source_docs = response.get("source_documents", [])
            sources = response.get("sources", [])
        except Exception as e:
            latency = time.perf_counter() - start_time
            answer = f"ERROR: {str(e)}"
            source_docs = []
            sources = []
            print(f"  ⚠️ Error on {tc_id}: {e}")

        latencies.append(latency)

        # 1. Exact (source_file, page) Retrieval Recall Check
        expected_pairs = set(zip(gt_docs, [int(p) for p in gt_pages]))
        if not expected_pairs:
            retrieval_top5_success = None
            retrieval_all_success = None
        else:
            top5_pairs = _extract_doc_page_pairs(source_docs[:5])
            all_pairs = _extract_doc_page_pairs(source_docs)
            retrieval_top5_success = expected_pairs.issubset(top5_pairs)
            retrieval_all_success = expected_pairs.issubset(all_pairs)
            recall_at_5_hits.append(retrieval_top5_success)
            recall_all_hits.append(retrieval_all_success)

        # 2. Refusal Check (for unanswerable questions)
        is_refusal_expected = category == "unanswerable"
        did_refuse = "not found in the documents" in answer.lower()

        if is_refusal_expected:
            refusal_correct = did_refuse
            refusal_hits.append(refusal_correct)
        else:
            refusal_correct = None

        # 3. Factual Keyword Accuracy Check
        if keywords:
            keyword_matches = [kw.lower() in answer.lower() for kw in keywords]
            factual_accuracy = sum(keyword_matches) / len(keyword_matches)
            factual_hits.append(factual_accuracy >= 0.5)
        else:
            factual_accuracy = 1.0 if did_refuse else 0.0
            if is_refusal_expected:
                factual_hits.append(did_refuse)

        # 4. Inline Citation Check
        has_citation = (
            "[" in answer
            and "]" in answer
            and (
                "page" in answer.lower()
                or ".txt" in answer.lower()
                or ".pdf" in answer.lower()
                or ".docx" in answer.lower()
            )
        )
        if category in ["single_doc", "multi_doc"]:
            citation_hits.append(has_citation)

        results.append({
            "id": tc_id,
            "category": category,
            "question": question,
            "latency_sec": round(latency, 3),
            "retrieval_recall_at_5": retrieval_top5_success,
            "retrieval_recall_all": retrieval_all_success,
            "retrieved_count": len(source_docs),
            "retrieved_sources": sources,
            "factual_match_rate": round(factual_accuracy, 3),
            "refused_properly": refusal_correct,
            "has_citation": has_citation,
            "answer_preview": answer[:300],
        })

        if delay > 0 and idx < len(test_cases):
            time.sleep(delay)

    # Summary calculations
    recall_at_5 = (sum(recall_at_5_hits) / len(recall_at_5_hits) * 100) if recall_at_5_hits else 0.0
    recall_all = (sum(recall_all_hits) / len(recall_all_hits) * 100) if recall_all_hits else 0.0
    accuracy = (sum(factual_hits) / len(factual_hits) * 100) if factual_hits else 0.0
    refusal_rate = (sum(refusal_hits) / len(refusal_hits) * 100) if refusal_hits else 0.0
    citation_rate = (sum(citation_hits) / len(citation_hits) * 100) if citation_hits else 0.0
    avg_latency = float(statistics.mean(latencies)) if latencies else 0.0
    sorted_lat = sorted(latencies)
    p95_idx = max(0, int(0.95 * len(sorted_lat)) - 1)
    p95_latency = float(sorted_lat[p95_idx]) if sorted_lat else 0.0

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_test_cases": len(test_cases),
        "retrieval_recall_at_5_pct": round(recall_at_5, 1),
        "retrieval_recall_all_pct": round(recall_all, 1),
        "factual_accuracy_pct": round(accuracy, 1),
        "refusal_accuracy_pct": round(refusal_rate, 1),
        "citation_rate_pct": round(citation_rate, 1),
        "average_latency_sec": round(avg_latency, 2),
        "p95_latency_sec": round(p95_latency, 2),
        "detailed_results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("📊 EVALUATION BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Total Test Cases      : {summary['total_test_cases']}")
    print(f"Retrieval Recall@5    : {summary['retrieval_recall_at_5_pct']}%")
    print(f"Retrieval Recall@All  : {summary['retrieval_recall_all_pct']}%")
    print(f"Factual Accuracy      : {summary['factual_accuracy_pct']}%")
    print(f"Refusal Precision     : {summary['refusal_accuracy_pct']}%")
    print(f"Citation Grounding    : {summary['citation_rate_pct']}%")
    print(f"Average Latency       : {summary['average_latency_sec']}s")
    print(f"P95 Latency           : {summary['p95_latency_sec']}s")
    print(f"Output saved to       : {output_path}")
    print("=" * 60 + "\n")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Inscribe.AI Benchmark Evaluation")
    parser.add_argument("--ingest", action="store_true", help="Ingest benchmark documents first")
    parser.add_argument("--doc-dir", default=str(EVAL_DIR / "documents"), help="Path to benchmark docs")
    parser.add_argument("--test-cases", default=str(EVAL_DIR / "test_cases.json"), help="Path to test cases")
    parser.add_argument("--output", default=str(EVAL_DIR / "results_baseline.json"), help="Output results path")
    parser.add_argument("--limit", type=int, default=0, help="Run only first N test cases (0 = all)")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between queries")
    args = parser.parse_args()

    if args.ingest:
        ingest_benchmark_documents(Path(args.doc_dir))

    evaluate(Path(args.test_cases), Path(args.output), limit=args.limit, delay=args.delay)


if __name__ == "__main__":
    main()
