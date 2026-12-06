# router.py
"""
Adaptive Production Query Router for Inscribe.AI.
Routes simple single-document queries to the fast Fixed Hybrid pipeline (1 LLM call)
and escalates only multi-document comparisons or low-confidence misses to the
bounded 4-5 step Agentic tool-calling loop.
"""

import re
from typing import Dict, Any, Optional, Tuple, List
from search import (
    answer_query,
    get_retriever,
    get_llm,
    list_indexed_documents,
    sanitize_query,
    DEFAULT_GROQ_MODEL,
)
from agent import answer_agent_query, MAX_AGENT_STEPS
from telemetry import record_query_metric

_MULTI_DOC_PATTERNS = [
    re.compile(r"\b(?:across|between)\s+(?:all|both|multiple|the)\s+(?:three|two|four|\d+\s+)?(?:agreements|contracts|documents|judgments|files)\b", re.IGNORECASE),
    re.compile(r"\ball\s+(?:three|two|four|\d+)\s+(?:agreements|contracts|documents|judgments|files)\b", re.IGNORECASE),
    re.compile(r"\b(?:compare|comparison|contrast)\b.{0,40}\b(?:agreements|contracts|documents|judgments|files)\b", re.IGNORECASE),
]


def should_use_agentic(
    query: str, indexed_docs: Optional[List[Dict[str, Any]]] = None
) -> Tuple[bool, str]:
    """Lightweight (<1ms) heuristic deciding whether a query needs multi-step agentic search."""
    for pat in _MULTI_DOC_PATTERNS:
        if pat.search(query):
            return True, "multi_doc_heuristic"

    # Also escalate upfront if the user explicitly names 2+ distinct indexed documents
    if indexed_docs:
        q_lower = query.lower()
        hits = 0
        for d in indexed_docs:
            stem = re.sub(r"(?:\.(?:pdf|docx|txt))+$", "", d["source_file"], flags=re.IGNORECASE)
            tokens = [t for t in re.split(r"[_\-\s]+", stem.lower()) if len(t) >= 4]
            if any(t in q_lower for t in tokens[:3]):
                hits += 1
        if hits >= 2:
            return True, "multi_doc_named"

    return False, "fixed_single_doc"


def answer_adaptive_query(
    query: str,
    model_name: Optional[str] = None,
    retriever=None,
    llm=None,
    max_steps: int = MAX_AGENT_STEPS,
    escalate_on_low_confidence: bool = True,
) -> Dict[str, Any]:
    """Route query adaptively between Fixed Hybrid RAG and Bounded Agentic RAG."""
    active_retriever = retriever or get_retriever()
    active_llm = llm or get_llm(model_name=model_name)
    active_model_name = getattr(active_llm, "model_name", model_name or DEFAULT_GROQ_MODEL)

    clean_query, is_pure_injection = sanitize_query(query)
    if is_pure_injection:
        metrics = record_query_metric(
            model=active_model_name,
            retrieval_sec=0.0,
            generation_sec=0.0,
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            retrieved_chunks=0,
            status="blocked_injection",
            mode="adaptive",
            steps=0,
            tool_calls=[],
            stop_reason="injection_blocked",
        )
        return {
            "result": "Not found in the documents.",
            "sources": [],
            "source_documents": [],
            "citation_validation": {"valid_citations": [], "unverified_citations": [], "all_verified": True},
            "metrics": metrics,
            "route_reason": "injection_blocked",
        }

    indexed_docs = list_indexed_documents(chroma_dir=active_retriever.chroma_dir)
    use_agent, reason = should_use_agentic(clean_query, indexed_docs=indexed_docs)

    if use_agent:
        res = answer_agent_query(
            clean_query,
            model_name=model_name,
            retriever=active_retriever,
            llm=active_llm,
            max_steps=max_steps,
        )
        res["route_reason"] = reason
        return res

    # Fast path: Fixed Hybrid + Parent-Child (1 LLM call)
    fixed_res = answer_query(
        clean_query,
        model_name=model_name,
        retriever=active_retriever,
        llm=active_llm,
    )

    # Check whether Fixed missed with weak/ambiguous retrieval and should escalate
    ans_lower = fixed_res.get("result", "").lower()
    src_docs = fixed_res.get("source_documents", [])
    max_rerank = max(
        (d.metadata.get("rerank_score", 0.0) for d in src_docs),
        default=-99.0,
    )
    should_escalate = (
        escalate_on_low_confidence
        and "not found in the documents" in ans_lower
        and bool(src_docs)
        and max_rerank < 0.0
    )

    if not should_escalate:
        fixed_res["route_reason"] = "fixed_sufficient"
        return fixed_res

    # Escalate to Bounded Agentic Loop
    agent_res = answer_agent_query(
        clean_query,
        model_name=model_name,
        retriever=active_retriever,
        llm=active_llm,
        max_steps=max_steps,
    )
    agent_res["route_reason"] = "escalated_low_confidence"
    return agent_res
