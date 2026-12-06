# router.py
"""
Adaptive Production Query Router for Inscribe.AI.
Routes simple single-document queries to the fast Fixed Hybrid pipeline (1 LLM call)
and escalates only multi-document comparisons or low-confidence misses to the
bounded 4-5 step Agentic tool-calling loop.
"""

import re
from typing import Dict, Any, Optional, Tuple, List, Iterator
from search import (
    answer_query,
    stream_answer_query,
    get_retriever,
    get_llm,
    list_indexed_documents,
    sanitize_query,
    DEFAULT_GROQ_MODEL,
)
from agent import answer_agent_query, stream_answer_agent_query, MAX_AGENT_STEPS
from telemetry import record_query_metric

_MULTI_DOC_PATTERNS = [
    re.compile(r"\b(?:across|between)\s+(?:all|both|multiple|the)\s+(?:three|two|four|\d+\s+)?(?:agreements|contracts|documents|judgments|files)\b", re.IGNORECASE),
    re.compile(r"\ball\s+(?:three|two|four|\d+)\s+(?:agreements|contracts|documents|judgments|files)\b", re.IGNORECASE),
    re.compile(r"\b(?:compare|comparison|contrast)\b.{0,40}\b(?:agreements|contracts|documents|judgments|files)\b", re.IGNORECASE),
]


def _should_escalate_to_agent(
    answer_text: Optional[str],
    source_docs: List[Any],
    escalate_on_low_confidence: bool,
) -> bool:
    if not escalate_on_low_confidence or not source_docs:
        return False
    if "not found in the documents" not in (answer_text or "").lower():
        return False
    max_rerank = max(
        (d.metadata.get("rerank_score", 0.0) for d in source_docs),
        default=-99.0,
    )
    return max_rerank < 0.0


def _build_injection_blocked_response(
    model_name: str, matter_id: Optional[str] = None
) -> Dict[str, Any]:
    metrics = record_query_metric(
        model=model_name,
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
        matter_id=matter_id,
    )
    return {
        "result": "Not found in the documents.",
        "sources": [],
        "source_documents": [],
        "citation_validation": {"valid_citations": [], "unverified_citations": [], "all_verified": True},
        "metrics": metrics,
        "route_reason": "injection_blocked",
    }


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


def stream_answer_adaptive_query(
    query: str,
    model_name: Optional[str] = None,
    retriever=None,
    llm=None,
    max_steps: int = MAX_AGENT_STEPS,
    escalate_on_low_confidence: bool = True,
    matter_id: Optional[str] = None,
) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Stream Adaptive Query Router execution as (event_name, payload) pairs for SSE."""
    active_retriever = retriever or get_retriever(matter_id=matter_id)
    active_matter = matter_id if matter_id is not None else getattr(active_retriever, "matter_id", None)
    active_llm = llm or get_llm(model_name=model_name)
    active_model_name = getattr(active_llm, "model_name", model_name or DEFAULT_GROQ_MODEL)

    clean_query, is_pure_injection = sanitize_query(query)
    if is_pure_injection:
        payload = _build_injection_blocked_response(active_model_name, matter_id=active_matter)
        yield ("route", {"mode": "blocked", "reason": "injection_blocked"})
        yield ("sources", {"sources": []})
        yield ("token", {"token": payload["result"]})
        yield ("metadata", payload)
        yield ("done", {"status": "blocked_injection"})
        return

    indexed_docs = list_indexed_documents(
        chroma_dir=active_retriever.chroma_dir, matter_id=active_matter
    )
    use_agent, reason = should_use_agentic(clean_query, indexed_docs=indexed_docs)

    if use_agent:
        yield ("route", {"mode": "agentic", "reason": reason})
        for event_type, payload in stream_answer_agent_query(
            clean_query,
            model_name=model_name,
            retriever=active_retriever,
            llm=active_llm,
            max_steps=max_steps,
            matter_id=active_matter,
        ):
            if event_type == "metadata":
                payload = {**payload, "route_reason": reason}
            yield (event_type, payload)
        return

    yield ("route", {"mode": "fixed", "reason": reason})

    # Stream Fixed path; hold short prefix buffer when escalation is enabled so phantom refusals don't flicker
    token_buffer: List[str] = []
    buffered_text = ""
    flushed = not escalate_on_low_confidence
    fixed_meta: Dict[str, Any] = {}
    fixed_done_status = "ok"

    for event_type, payload in stream_answer_query(
        clean_query,
        model_name=model_name,
        retriever=active_retriever,
        llm=active_llm,
        matter_id=active_matter,
    ):
        if event_type == "token":
            tok = payload.get("token", "")
            if flushed:
                yield ("token", payload)
            else:
                token_buffer.append(tok)
                buffered_text += tok
                # Release buffer once it clearly cannot be a refusal prefix
                if len(buffered_text) >= 40 and not buffered_text.lstrip().lower().startswith("not found"):
                    yield ("token", {"token": buffered_text})
                    token_buffer.clear()
                    buffered_text = ""
                    flushed = True
        elif event_type == "metadata":
            fixed_meta = payload
        elif event_type == "done":
            fixed_done_status = payload.get("status", "ok")
        else:
            yield (event_type, payload)

    should_escalate = _should_escalate_to_agent(
        fixed_meta.get("result"),
        fixed_meta.get("source_documents", []),
        escalate_on_low_confidence,
    )

    if not should_escalate:
        if buffered_text:
            yield ("token", {"token": buffered_text})
        fixed_meta = {**fixed_meta, "route_reason": "fixed_sufficient"}
        yield ("metadata", fixed_meta)
        yield ("done", {"status": fixed_done_status})
        return

    # Escalate silently to Bounded Agentic Loop
    yield ("route", {"mode": "agentic", "reason": "escalated_low_confidence"})
    yield ("status", {"stage": "escalating", "message": "Low-confidence match; escalating to multi-step agent..."})
    for event_type, payload in stream_answer_agent_query(
        clean_query,
        model_name=model_name,
        retriever=active_retriever,
        llm=active_llm,
        max_steps=max_steps,
        matter_id=active_matter,
    ):
        if event_type == "metadata":
            payload = {**payload, "route_reason": "escalated_low_confidence"}
        yield (event_type, payload)


def answer_adaptive_query(
    query: str,
    model_name: Optional[str] = None,
    retriever=None,
    llm=None,
    max_steps: int = MAX_AGENT_STEPS,
    escalate_on_low_confidence: bool = True,
    matter_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Route query adaptively between Fixed Hybrid RAG and Bounded Agentic RAG."""
    active_retriever = retriever or get_retriever(matter_id=matter_id)
    active_matter = matter_id if matter_id is not None else getattr(active_retriever, "matter_id", None)
    active_llm = llm or get_llm(model_name=model_name)
    active_model_name = getattr(active_llm, "model_name", model_name or DEFAULT_GROQ_MODEL)

    clean_query, is_pure_injection = sanitize_query(query)
    if is_pure_injection:
        return _build_injection_blocked_response(active_model_name, matter_id=active_matter)

    indexed_docs = list_indexed_documents(
        chroma_dir=active_retriever.chroma_dir, matter_id=active_matter
    )
    use_agent, reason = should_use_agentic(clean_query, indexed_docs=indexed_docs)

    if use_agent:
        res = answer_agent_query(
            clean_query,
            model_name=model_name,
            retriever=active_retriever,
            llm=active_llm,
            max_steps=max_steps,
            matter_id=active_matter,
        )
        res["route_reason"] = reason
        return res

    # Fast path: Fixed Hybrid + Parent-Child (1 LLM call)
    fixed_res = answer_query(
        clean_query,
        model_name=model_name,
        retriever=active_retriever,
        llm=active_llm,
        matter_id=active_matter,
    )

    should_escalate = _should_escalate_to_agent(
        fixed_res.get("result"),
        fixed_res.get("source_documents", []),
        escalate_on_low_confidence,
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
        matter_id=active_matter,
    )
    agent_res["route_reason"] = "escalated_low_confidence"
    return agent_res
