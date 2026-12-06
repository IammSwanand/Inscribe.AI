# api.py
"""
FastAPI Backend Service for Inscribe.AI (Phase 3).
Provides:
  - Matter-isolated document upload with async background ingestion (202 Accepted + task polling)
  - Synchronous & real-time Server-Sent Events (SSE) RAG query endpoints (Auto / Fixed / Agentic)
  - Document page inspection, matter listing/deletion, telemetry metrics, and health probes
"""

import os
import json
import time
import uuid
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import MAX_AGENT_STEPS, answer_agent_query, stream_answer_agent_query
from ingest import (
    COLLECTION_NAME,
    DEFAULT_CHUNKING_STRATEGY,
    delete_matter_documents,
    get_client,
    ingest_file,
    list_matters,
    sanitize_matter_id,
)
from router import answer_adaptive_query, stream_answer_adaptive_query
from search import (
    DEFAULT_GROQ_MODEL,
    answer_query,
    get_document_page,
    list_indexed_documents,
    stream_answer_query,
)
from telemetry import summarize_metrics

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "50")) * 1024 * 1024


def _cors_origins() -> List[str]:
    raw = os.getenv("CORS_ORIGINS", "*").strip()
    if raw == "*" or not raw:
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """Enforce API key authentication when INSCRIBE_API_KEY is configured."""
    expected = os.getenv("INSCRIBE_API_KEY", "").strip()
    if not expected:
        return
    bearer = ""
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization[7:].strip()
    if x_api_key == expected or bearer == expected:
        return
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key.",
    )


class IngestionTaskStore:
    """Thread-safe store for async background document ingestion jobs (with disk backup across reloads)."""

    def __init__(self, max_records: int = 200, state_path: Optional[Path] = None):
        self._lock = threading.Lock()
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._max_records = max_records
        self._state_path = state_path
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self._state_path or not self._state_path.exists():
            return
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._tasks = {k: v for k, v in data.items() if isinstance(v, dict)}
                self._order = list(self._tasks.keys())[-self._max_records :]
        except Exception:
            pass

    def _persist_locked(self) -> None:
        if not self._state_path:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._state_path.write_text(json.dumps(self._tasks, default=str), encoding="utf-8")
        except Exception:
            pass

    def create(self, matter_id: str, filenames: List[str], uploader: str) -> Dict[str, Any]:
        task_id = uuid.uuid4().hex[:12]
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record: Dict[str, Any] = {
            "task_id": task_id,
            "matter_id": matter_id,
            "uploader": uploader,
            "status": "queued",
            "stage": "queued",
            "progress_pct": 0,
            "message": f"Queued {len(filenames)} file(s) for ingestion.",
            "files": filenames,
            "files_total": len(filenames),
            "files_completed": 0,
            "results": [],
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._tasks[task_id] = record
            self._order.append(task_id)
            while len(self._order) > self._max_records:
                oldest = self._order.pop(0)
                self._tasks.pop(oldest, None)
            self._persist_locked()
            return dict(record)

    def update(self, task_id: str, **fields: Any) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec:
                return
            rec.update(fields)
            rec["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self._persist_locked()

    def get(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None and self._state_path and self._state_path.exists():
                self._load_from_disk()
                rec = self._tasks.get(task_id)
            return dict(rec) if rec else None


task_store = IngestionTaskStore(state_path=BASE_DIR / "logs" / "ingestion_tasks.json")


def _run_ingestion_job(
    task_id: str,
    matter_id: str,
    file_payloads: List[tuple[str, bytes]],
    uploader: str,
    strategy: Optional[str],
) -> None:
    total_files = len(file_payloads)
    results: List[Dict[str, Any]] = []
    task_store.update(
        task_id,
        status="processing",
        stage="starting",
        progress_pct=2,
        message=f"Starting ingestion for {total_files} file(s)...",
    )
    try:
        for file_idx, (fname, file_bytes) in enumerate(file_payloads):
            base_pct = int((file_idx / max(total_files, 1)) * 100)
            span_pct = 100.0 / max(total_files, 1)

            def _progress(stage: str, cur: int, tot: int, msg: str, _base=base_pct, _span=span_pct):
                frac = (cur / tot) if tot > 0 else 0.25
                pct = min(99, max(1, int(_base + frac * _span * 0.95)))
                task_store.update(
                    task_id,
                    status="processing",
                    stage=stage,
                    progress_pct=pct,
                    message=msg,
                )

            res = ingest_file(
                filename=fname,
                file_bytes=file_bytes,
                uploader=uploader,
                strategy=strategy,
                matter_id=matter_id,
                progress_callback=_progress,
            )
            results.append(res)
            task_store.update(
                task_id,
                files_completed=file_idx + 1,
                results=list(results),
                progress_pct=min(99, int(((file_idx + 1) / max(total_files, 1)) * 100)),
            )

        task_store.update(
            task_id,
            status="completed",
            stage="ready",
            progress_pct=100,
            message=f"Ready ({sum(r.get('added', 0) for r in results)} chunks indexed).",
            results=results,
        )
    except Exception as exc:
        task_store.update(
            task_id,
            status="failed",
            stage="error",
            message=f"Ingestion failed: {exc}",
            error=str(exc),
        )


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    matter_id: str = Field(default="default")
    mode: Literal["auto", "fixed", "agentic"] = Field(default="auto")
    model_name: Optional[str] = Field(default=None)
    max_steps: int = Field(default=MAX_AGENT_STEPS, ge=1, le=8)
    escalate_on_low_confidence: bool = Field(default=True)


def _serialize_query_response(
    raw: Dict[str, Any], matter_id: str, mode: str
) -> Dict[str, Any]:
    passages = []
    for doc in raw.get("source_documents", []) or []:
        meta = getattr(doc, "metadata", {}) or {}
        content = getattr(doc, "page_content", "") or ""
        passages.append({
            "source_file": meta.get("source_file", "Unknown Document"),
            "page": int(meta.get("page", 1)),
            "rerank_score": meta.get("rerank_score"),
            "rrf_score": meta.get("rrf_score"),
            "preview": content[:240],
        })

    out: Dict[str, Any] = {
        "result": raw.get("result", ""),
        "sources": raw.get("sources", []),
        "retrieved_passages": passages,
        "citation_validation": raw.get("citation_validation", {}),
        "metrics": raw.get("metrics", {}),
        "matter_id": matter_id,
        "mode": mode,
    }
    if "route_reason" in raw:
        out["route_reason"] = raw["route_reason"]
    if "agent_trace" in raw:
        out["agent_trace"] = raw["agent_trace"]
    return out


def _format_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


app = FastAPI(
    title="Inscribe.AI Legal RAG API",
    version="0.3.0",
    description="Matter-isolated Legal RAG engine with hybrid reranking, adaptive routing, and SSE streaming.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
@app.get("/api/v1/health", tags=["Health"])
@app.get("/api/v1/health/ready", tags=["Health"])
def health_check() -> Dict[str, Any]:
    chroma_ok = True
    indexed_chunks = 0
    try:
        client = get_client()
        if COLLECTION_NAME in [c.name for c in client.list_collections()]:
            indexed_chunks = client.get_collection(COLLECTION_NAME).count()
    except Exception:
        chroma_ok = False

    return {
        "status": "ok" if chroma_ok else "degraded",
        "chroma_ok": chroma_ok,
        "indexed_chunks": indexed_chunks,
        "groq_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "default_model": os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        "chunking_strategy": os.getenv("CHUNKING_STRATEGY", DEFAULT_CHUNKING_STRATEGY),
    }


@app.get("/api/v1/matters", tags=["Matters"], dependencies=[Depends(verify_api_key)])
def get_matters() -> Dict[str, Any]:
    return {"matters": list_matters()}


@app.get("/api/v1/documents", tags=["Documents"], dependencies=[Depends(verify_api_key)])
def get_documents(matter_id: str = Query(default="default")) -> Dict[str, Any]:
    safe_matter = sanitize_matter_id(matter_id)
    docs = list_indexed_documents(matter_id=safe_matter)
    return {"matter_id": safe_matter, "documents": docs}


@app.get(
    "/api/v1/documents/page",
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)],
)
def read_document_page(
    source_file: str = Query(..., min_length=1),
    page: int = Query(default=1, ge=1),
    matter_id: str = Query(default="default"),
) -> Dict[str, Any]:
    safe_matter = sanitize_matter_id(matter_id)
    res = get_document_page(source_file=source_file, page=page, matter_id=safe_matter)
    if not res.get("found"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Page {page} of '{source_file}' was not found in matter '{safe_matter}'.",
        )
    return {**res, "matter_id": safe_matter}


@app.post(
    "/api/v1/documents",
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)],
)
async def upload_documents(
    request: Request,
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    matter_id: Optional[str] = Form(default=None),
    uploader: str = Form(default="api_user"),
    strategy: Optional[str] = Form(default=None),
) -> JSONResponse:
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No files provided.")

    safe_matter = sanitize_matter_id(
        matter_id or request.query_params.get("matter_id") or "default"
    )
    payloads: List[tuple[str, bytes]] = []

    for f in files:
        fname = Path(f.filename or "document.txt").name
        ext = Path(fname).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type '{ext}' for '{fname}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
            )
        raw_bytes = await f.read()
        await f.close()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{fname}' is empty.",
            )
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File '{fname}' exceeds max upload size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
            )
        payloads.append((fname, raw_bytes))

    task = task_store.create(
        matter_id=safe_matter,
        filenames=[p[0] for p in payloads],
        uploader=uploader,
    )
    background_tasks.add_task(
        _run_ingestion_job,
        task["task_id"],
        safe_matter,
        payloads,
        uploader,
        strategy,
    )
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={
            "task_id": task["task_id"],
            "status": task["status"],
            "matter_id": safe_matter,
            "files": task["files"],
            "poll_url": f"/api/v1/tasks/{task['task_id']}",
        },
    )


@app.get("/api/v1/tasks/{task_id}", tags=["Documents"], dependencies=[Depends(verify_api_key)])
def get_task_status(task_id: str) -> Dict[str, Any]:
    task = task_store.get(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingestion task '{task_id}' not found.",
        )
    return task


@app.delete("/api/v1/documents", tags=["Documents"], dependencies=[Depends(verify_api_key)])
def delete_documents(
    matter_id: str = Query(default="default"),
    source_file: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    safe_matter = sanitize_matter_id(matter_id)
    return delete_matter_documents(matter_id=safe_matter, source_file=source_file)


@app.post("/api/v1/query", tags=["Query"], dependencies=[Depends(verify_api_key)])
def query_documents(req: QueryRequest) -> Dict[str, Any]:
    if not os.getenv("GROQ_API_KEY", "").strip():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GROQ_API_KEY is not configured.",
        )

    safe_matter = sanitize_matter_id(req.matter_id)
    if req.mode == "fixed":
        raw = answer_query(
            req.query,
            model_name=req.model_name,
            matter_id=safe_matter,
        )
    elif req.mode == "agentic":
        raw = answer_agent_query(
            req.query,
            model_name=req.model_name,
            max_steps=req.max_steps,
            matter_id=safe_matter,
        )
    else:
        raw = answer_adaptive_query(
            req.query,
            model_name=req.model_name,
            max_steps=req.max_steps,
            escalate_on_low_confidence=req.escalate_on_low_confidence,
            matter_id=safe_matter,
        )
    return _serialize_query_response(raw, matter_id=safe_matter, mode=req.mode)


def iter_query_sse_events(req: QueryRequest) -> Iterator[str]:
    """Yield formatted SSE events for a streaming query request."""
    safe_matter = sanitize_matter_id(req.matter_id)
    try:
        if req.mode == "fixed":
            stream = stream_answer_query(
                req.query,
                model_name=req.model_name,
                matter_id=safe_matter,
            )
        elif req.mode == "agentic":
            stream = stream_answer_agent_query(
                req.query,
                model_name=req.model_name,
                max_steps=req.max_steps,
                matter_id=safe_matter,
            )
        else:
            stream = stream_answer_adaptive_query(
                req.query,
                model_name=req.model_name,
                max_steps=req.max_steps,
                escalate_on_low_confidence=req.escalate_on_low_confidence,
                matter_id=safe_matter,
            )

        for event_type, payload in stream:
            if event_type == "metadata":
                serialized = _serialize_query_response(
                    payload, matter_id=safe_matter, mode=req.mode
                )
                yield _format_sse("metadata", serialized)
            else:
                yield _format_sse(event_type, payload)
    except Exception as exc:
        yield _format_sse("error", {"detail": str(exc)})


@app.post("/api/v1/query/stream", tags=["Query"], dependencies=[Depends(verify_api_key)])
def stream_query_documents(req: QueryRequest) -> StreamingResponse:
    if not os.getenv("GROQ_API_KEY", "").strip():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GROQ_API_KEY is not configured.",
        )

    return StreamingResponse(
        iter_query_sse_events(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/v1/metrics", tags=["Telemetry"], dependencies=[Depends(verify_api_key)])
def get_metrics() -> Dict[str, Any]:
    return summarize_metrics()


_STATIC_DIR = BASE_DIR / "static"
if _STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
else:
    @app.get("/", include_in_schema=False)
    def root() -> Dict[str, Any]:
        return {
            "service": "Inscribe.AI API",
            "version": "0.3.0",
            "docs_url": "/docs",
            "health_url": "/api/v1/health",
        }
