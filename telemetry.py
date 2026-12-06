# telemetry.py
"""
Lightweight latency, token throughput, and cost observability middleware for Inscribe.AI.
Writes one JSON line per query to logs/query_metrics.jsonl and provides summary statistics.
"""

import os
import json
import time
import statistics
from pathlib import Path
from typing import Dict, Any, Optional

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = BASE_DIR / "logs" / "query_metrics.jsonl"

# Estimated USD per 1M tokens (input, output) for common Groq-hosted models
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.10, 0.50),
    "openai/gpt-oss-120b": (0.15, 0.75),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}


def get_log_path() -> Path:
    return Path(os.getenv("QUERY_METRICS_LOG", str(DEFAULT_LOG_PATH)))


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.10, 0.50))
    cost = (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)


def record_query_metric(
    model: str,
    retrieval_sec: float,
    generation_sec: float,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    total_tokens: Optional[int],
    retrieved_chunks: int,
    status: str = "ok",
    mode: str = "fixed",
    steps: int = 1,
    tool_calls: Optional[list] = None,
    stop_reason: str = "single_pass",
    matter_id: Optional[str] = None,
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build and persist a structured JSONL telemetry record for a single RAG query."""
    in_tok = int(input_tokens or 0)
    out_tok = int(output_tokens or 0)
    tot_tok = int(total_tokens if total_tokens is not None else (in_tok + out_tok))
    total_sec = round(float(retrieval_sec) + float(generation_sec), 4)
    tokens_per_sec = round(out_tok / generation_sec, 1) if generation_sec > 0 and out_tok > 0 else 0.0
    cost_usd = estimate_cost_usd(model, in_tok, out_tok)

    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode,
        "model": model,
        "matter_id": matter_id or "default",
        "status": status,
        "steps": int(steps),
        "tool_calls": tool_calls or [],
        "stop_reason": stop_reason,
        "retrieval_sec": round(float(retrieval_sec), 4),
        "generation_sec": round(float(generation_sec), 4),
        "total_sec": total_sec,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "tokens_per_sec": tokens_per_sec,
        "estimated_cost_usd": cost_usd,
        "retrieved_chunks": int(retrieved_chunks),
    }

    target = log_path or get_log_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception:
        # Telemetry must never break the user query path
        pass

    return record


def summarize_metrics(log_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute aggregate latency, token, and cost metrics from JSONL logs."""
    target = log_path or get_log_path()
    if not target.exists():
        return {"count": 0, "log_path": str(target)}

    records = []
    with open(target, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not records:
        return {"count": 0, "log_path": str(target)}

    totals = sorted(r["total_sec"] for r in records)
    p95_idx = max(0, int(0.95 * len(totals)) - 1)
    tps_vals = [r["tokens_per_sec"] for r in records if r.get("tokens_per_sec", 0) > 0]
    costs = [r.get("estimated_cost_usd", 0.0) for r in records]

    return {
        "count": len(records),
        "avg_steps": round(statistics.mean(r.get("steps", 1) for r in records), 2),
        "avg_total_sec": round(statistics.mean(totals), 3),
        "p95_total_sec": round(totals[p95_idx], 3),
        "avg_retrieval_sec": round(statistics.mean(r["retrieval_sec"] for r in records), 3),
        "avg_generation_sec": round(statistics.mean(r["generation_sec"] for r in records), 3),
        "avg_tokens_per_query": round(statistics.mean(r["total_tokens"] for r in records), 1),
        "avg_tokens_per_sec": round(statistics.mean(tps_vals), 1) if tps_vals else 0.0,
        "avg_cost_usd": round(statistics.mean(costs), 6),
        "total_cost_usd": round(sum(costs), 6),
        "log_path": str(target),
    }


if __name__ == "__main__":
    summary = summarize_metrics()
    print(json.dumps(summary, indent=2))
