# eval/chunking_experiment.py
"""
Chunking Strategy Comparison Runner for Inscribe.AI
Compares recursive (800-char baseline), section_aware, and parent_child (small-to-big + headers).
"""

import json
import argparse
from pathlib import Path
from evaluate import EVAL_DIR, ingest_benchmark_documents, evaluate


def run_experiment(
    strategies: list[str],
    doc_dir: Path,
    test_cases: Path,
    output_path: Path,
    limit: int = 0,
    delay: float = 1.0,
    use_judge: bool = True,
    model_name: str | None = None,
):
    comparison = []
    for strat in strategies:
        print("\n" + "#" * 60)
        print(f"🧪 RUNNING CHUNKING STRATEGY: {strat.upper()}")
        print("#" * 60)
        ingest_benchmark_documents(doc_dir, strategy=strat)
        per_strat_out = output_path.parent / f"{output_path.stem}_{strat}.json"
        summary = evaluate(
            test_cases_path=test_cases,
            output_path=per_strat_out,
            limit=limit,
            delay=delay,
            use_judge=use_judge,
            model_name=model_name,
        )
        comparison.append({
            "strategy": strat,
            "recall_at_5_pct": summary["retrieval_recall_at_5_pct"],
            "keyword_accuracy_pct": summary["factual_accuracy_pct"],
            "judge_accuracy_pct": summary["llm_judge_accuracy_pct"],
            "judge_faithfulness_pct": summary["llm_judge_faithfulness_pct"],
            "refusal_precision_pct": summary["refusal_accuracy_pct"],
            "citation_rate_pct": summary["citation_rate_pct"],
            "avg_latency_sec": summary["average_latency_sec"],
            "p95_latency_sec": summary["p95_latency_sec"],
            "avg_tokens_per_query": summary["avg_tokens_per_query"],
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print("\n" + "=" * 88)
    print("📊 CHUNKING EXPERIMENT COMPARISON TABLE")
    print("=" * 88)
    print("| Strategy | Recall@5 | Judge Acc | Faithfulness | Citations | Avg Lat | Avg Tokens |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in comparison:
        j_acc = f"{row['judge_accuracy_pct']}%" if row["judge_accuracy_pct"] is not None else "N/A"
        j_faith = f"{row['judge_faithfulness_pct']}%" if row["judge_faithfulness_pct"] is not None else "N/A"
        toks = f"{row['avg_tokens_per_query']}" if row["avg_tokens_per_query"] is not None else "N/A"
        print(
            f"| {row['strategy']} | {row['recall_at_5_pct']}% | {j_acc} | {j_faith} | "
            f"{row['citation_rate_pct']}% | {row['avg_latency_sec']}s | {toks} |"
        )
    print("=" * 88)
    print(f"Summary saved to: {output_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Compare chunking strategies in Inscribe.AI")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["recursive", "section_aware", "parent_child"],
        choices=["recursive", "section_aware", "parent_child"],
        help="Chunking strategies to compare",
    )
    parser.add_argument("--doc-dir", default=str(EVAL_DIR / "documents"), help="Path to benchmark docs")
    parser.add_argument("--test-cases", default=str(EVAL_DIR / "test_cases.json"), help="Path to test cases")
    parser.add_argument("--output", default=str(EVAL_DIR / "results_chunking_comparison.json"), help="Comparison output JSON")
    parser.add_argument("--limit", type=int, default=0, help="Run only first N test cases (0 = all)")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between queries")
    parser.add_argument("--no-judge", action="store_true", help="Disable LLM-as-judge scoring")
    parser.add_argument("--model", default=None, help="Groq model override")
    args = parser.parse_args()

    run_experiment(
        strategies=args.strategies,
        doc_dir=Path(args.doc_dir),
        test_cases=Path(args.test_cases),
        output_path=Path(args.output),
        limit=args.limit,
        delay=args.delay,
        use_judge=not args.no_judge,
        model_name=args.model,
    )


if __name__ == "__main__":
    main()
