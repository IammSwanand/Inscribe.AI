# ingest.py
import os
import re
import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
from utils import encrypt_bytes, parse_document_pages
from sentence_transformers import SentenceTransformer
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
import chromadb
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()
COLLECTION_NAME = "legal_docs"
DEFAULT_CHUNKING_STRATEGY = os.getenv("CHUNKING_STRATEGY", "parent_child")


def _resolve_storage_path(env_var: str, default_subdir: str) -> str:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return str(BASE_DIR / default_subdir)
    p = Path(raw)
    if not p.is_absolute():
        return str((BASE_DIR / p).resolve())
    return str(p)


def get_chroma_dir() -> str:
    return _resolve_storage_path("CHROMA_PERSIST_DIR", "chroma_db")


def get_encrypted_dir() -> str:
    return _resolve_storage_path("ENCRYPTED_FILES_DIR", "encrypted_files")


_client = None
_client_path = None


def get_client():
    global _client, _client_path
    chroma_dir = get_chroma_dir()
    if _client is None or _client_path != chroma_dir:
        _client = chromadb.PersistentClient(path=chroma_dir)
        _client_path = chroma_dir
    return _client


# Lazy-loaded embedder to prevent reloading model on every file call
_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _embedder


def _clean_doc_label(filename: str) -> str:
    """Create a readable document title for contextual headers."""
    label = re.sub(r"(?:\.(?:pdf|docx|txt))+$", "", filename, flags=re.IGNORECASE)
    return re.sub(r"[_]+", " ", label).strip() or filename


def _detect_section_heading(text: str) -> str:
    """Detect the first concise legal heading or numbered section title in a block."""
    pattern = re.compile(
        r"^\s*((?:ARTICLE|SECTION|CLAUSE|PART|CHAPTER)\s+[A-Z0-9IVX.]+[^\n]{0,50}|\d+(?:\.\d+)*\.\s+[A-Z][A-Z0-9\s,&/-]{2,50})\s*$",
        re.MULTILINE,
    )
    match = pattern.search(text)
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()
    return ""


def _build_context_prefix(doc_label: str, page_num: int, section: str = "") -> str:
    if section:
        return f"[Doc: {doc_label} | Page: {page_num} | Section: {section}]"
    return f"[Doc: {doc_label} | Page: {page_num}]"


def _split_section_aware(page_text: str, max_chars: int = 900, min_chars: int = 250) -> List[str]:
    """Split text along legal structural headings and paragraph boundaries."""
    raw_blocks = re.split(
        r"\n(?=(?:ARTICLE|SECTION|CLAUSE|PART|CHAPTER)\s+[A-Z0-9IVX]+|\d+(?:\.\d+)*\.\s+[A-Z]|\([a-z0-9]+\)\s)|\n{2,}",
        page_text,
    )
    fallback_splitter = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=150)

    chunks: List[str] = []
    buffer = ""
    for blk in raw_blocks:
        blk_clean = blk.strip()
        if not blk_clean:
            continue
        if len(blk_clean) > max_chars:
            if buffer:
                chunks.append(buffer.strip())
                buffer = ""
            chunks.extend(c.strip() for c in fallback_splitter.split_text(blk_clean) if c.strip())
            continue

        candidate = f"{buffer}\n\n{blk_clean}".strip() if buffer else blk_clean
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if len(buffer) >= min_chars:
                chunks.append(buffer.strip())
                buffer = blk_clean
            else:
                chunks.append(candidate)
                buffer = ""

    if buffer.strip():
        chunks.append(buffer.strip())
    return chunks


def sanitize_matter_id(matter_id: Optional[str]) -> str:
    """Normalize a workspace/matter identifier and block path-traversal characters."""
    raw = (matter_id or "").strip()
    if not raw:
        return "default"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")
    return cleaned or "default"


def _build_chunks_for_page(
    filename: str,
    doc_label: str,
    page_num: int,
    page_text: str,
    strategy: str,
    uploader: str,
    created_at: int,
    start_chunk_idx: int,
    matter_id: str = "default",
) -> tuple[List[str], List[str], List[Dict[str, Any]]]:
    doc_ids: List[str] = []
    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    chunk_counter = start_chunk_idx
    id_prefix = f"{matter_id}::{filename}"

    if strategy == "recursive":
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
        for chunk in splitter.split_text(page_text):
            chunk_clean = chunk.strip()
            if not chunk_clean:
                continue
            doc_ids.append(f"{id_prefix}__p{page_num}__c{chunk_counter}")
            texts.append(chunk_clean)
            metadatas.append({
                "source_file": filename,
                "matter_id": matter_id,
                "page": int(page_num),
                "chunk": chunk_counter,
                "chunk_strategy": "recursive",
                "uploader": uploader,
                "created_at": created_at,
            })
            chunk_counter += 1

    elif strategy == "section_aware":
        for chunk in _split_section_aware(page_text):
            section = _detect_section_heading(chunk)
            prefix = _build_context_prefix(doc_label, page_num, section)
            doc_ids.append(f"{id_prefix}__p{page_num}__c{chunk_counter}")
            texts.append(f"{prefix}\n{chunk}")
            metadatas.append({
                "source_file": filename,
                "matter_id": matter_id,
                "page": int(page_num),
                "chunk": chunk_counter,
                "chunk_strategy": "section_aware",
                "section": section,
                "uploader": uploader,
                "created_at": created_at,
            })
            chunk_counter += 1

    elif strategy == "parent_child":
        parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
        child_splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=75)
        parents = parent_splitter.split_text(page_text)

        for par_idx, parent in enumerate(parents):
            parent_clean = parent.strip()
            if not parent_clean:
                continue
            section = _detect_section_heading(parent_clean)
            prefix = _build_context_prefix(doc_label, page_num, section)
            parent_id = f"{id_prefix}__p{page_num}__par{par_idx}"
            parent_with_header = f"{prefix}\n{parent_clean}"

            children = child_splitter.split_text(parent_clean)
            for child in children:
                child_clean = child.strip()
                if not child_clean:
                    continue
                doc_ids.append(f"{id_prefix}__p{page_num}__c{chunk_counter}")
                texts.append(f"{prefix} {child_clean}")
                metadatas.append({
                    "source_file": filename,
                    "matter_id": matter_id,
                    "page": int(page_num),
                    "chunk": chunk_counter,
                    "chunk_strategy": "parent_child",
                    "parent_id": parent_id,
                    "parent_text": parent_with_header,
                    "section": section,
                    "uploader": uploader,
                    "created_at": created_at,
                })
                chunk_counter += 1
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    return doc_ids, texts, metadatas


def ingest_file(
    filename: str,
    file_bytes: bytes,
    uploader: str = "unknown",
    strategy: str | None = None,
    matter_id: Optional[str] = None,
    progress_callback: Optional[Callable[[str, int, int, str], None]] = None,
):
    safe_filename = Path(filename).name or "document.bin"
    safe_matter = sanitize_matter_id(matter_id)
    active_strategy = (strategy or os.getenv("CHUNKING_STRATEGY", DEFAULT_CHUNKING_STRATEGY)).strip().lower()
    collection = get_client().get_or_create_collection(name=COLLECTION_NAME)
    print(f"Using collection: {collection.name} (matter={safe_matter}, strategy={active_strategy})")

    def _report(stage: str, current: int, total: int, message: str):
        if progress_callback:
            try:
                progress_callback(stage, current, total, message)
            except Exception:
                pass

    # Encrypt and store raw file isolated per matter
    _report("encrypting", 0, 1, f"Encrypting {safe_filename}...")
    enc_dir = Path(get_encrypted_dir()) / safe_matter
    enc_dir.mkdir(parents=True, exist_ok=True)
    enc = encrypt_bytes(file_bytes)
    filepath = enc_dir / f"{safe_filename}.enc"
    with open(filepath, "wb") as f:
        f.write(enc)

    # Parse per-page to preserve citation metadata
    _report("parsing", 0, 1, f"Parsing pages for {safe_filename}...")
    pages = parse_document_pages(safe_filename, file_bytes)
    embedder = get_embedder()
    doc_label = _clean_doc_label(safe_filename)

    doc_ids: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    texts: List[str] = []
    created_at = int(datetime.datetime.now().timestamp())
    chunk_counter = 0
    total_pages = len(pages)

    for page_idx, page_info in enumerate(pages, start=1):
        page_num = page_info.get("page", 1)
        page_text = page_info.get("text", "")
        _report("chunking", page_idx, total_pages, f"Chunking {safe_filename} (page {page_idx}/{total_pages})...")
        if not page_text or not page_text.strip():
            continue

        p_ids, p_texts, p_metas = _build_chunks_for_page(
            filename=safe_filename,
            doc_label=doc_label,
            page_num=page_num,
            page_text=page_text,
            strategy=active_strategy,
            uploader=uploader,
            created_at=created_at,
            start_chunk_idx=chunk_counter,
            matter_id=safe_matter,
        )
        doc_ids.extend(p_ids)
        texts.extend(p_texts)
        metadatas.extend(p_metas)
        chunk_counter += len(p_ids)

    # Fallback if no text extracted
    if not texts:
        doc_ids.append(f"{safe_matter}::{safe_filename}__chunk_0")
        texts.append("[NO TEXT EXTRACTED]")
        metadatas.append({
            "source_file": safe_filename,
            "matter_id": safe_matter,
            "page": 1,
            "chunk": 0,
            "chunk_strategy": active_strategy,
            "uploader": uploader,
            "created_at": created_at,
        })

    # Generate normalized embeddings and persist in Chroma (batch in chunks of 256 for large PDFs)
    _report("embedding", 0, len(texts), f"Embedding {len(texts)} chunks for {safe_filename}...")
    embeddings = embedder.encode(
        texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
    )
    batch_size = 256
    for i in range(0, len(doc_ids), batch_size):
        collection.upsert(
            ids=doc_ids[i : i + batch_size],
            documents=texts[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size].tolist(),
        )
        _report("indexing", min(i + batch_size, len(doc_ids)), len(doc_ids), f"Indexed {min(i + batch_size, len(doc_ids))}/{len(doc_ids)} chunks...")

    return {"added": len(doc_ids), "file": safe_filename, "matter_id": safe_matter, "strategy": active_strategy}


def list_matters() -> List[str]:
    """Return sorted list of active matter/workspace IDs from ChromaDB and encrypted storage."""
    matters = {"default"}
    client = get_client()
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        collection = client.get_collection(name=COLLECTION_NAME)
        data = collection.get(include=["metadatas"])
        for meta in data.get("metadatas", []) or []:
            if meta and meta.get("matter_id"):
                matters.add(str(meta["matter_id"]))
    enc_root = Path(get_encrypted_dir())
    if enc_root.exists():
        for entry in enc_root.iterdir():
            if entry.is_dir():
                matters.add(entry.name)
    return sorted(matters)


def delete_matter_documents(
    matter_id: Optional[str] = None,
    source_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete documents scoped strictly to a specific matter (optionally a single file)."""
    safe_matter = sanitize_matter_id(matter_id)
    safe_file = Path(source_file).name if source_file else None

    deleted_chunks = 0
    client = get_client()
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        collection = client.get_collection(name=COLLECTION_NAME)
        data = collection.get(include=["metadatas"])
        ids_to_delete = []
        for cid, meta in zip(data.get("ids", []) or [], data.get("metadatas", []) or []):
            m = meta or {}
            chunk_matter = m.get("matter_id", "default")
            if chunk_matter != safe_matter:
                continue
            if safe_file and m.get("source_file") != safe_file:
                continue
            ids_to_delete.append(cid)
        if ids_to_delete:
            batch_size = 500
            for i in range(0, len(ids_to_delete), batch_size):
                collection.delete(ids=ids_to_delete[i : i + batch_size])
            deleted_chunks = len(ids_to_delete)

    deleted_files = 0
    matter_enc_dir = Path(get_encrypted_dir()) / safe_matter
    if matter_enc_dir.exists():
        if safe_file:
            target = matter_enc_dir / f"{safe_file}.enc"
            if target.exists():
                target.unlink()
                deleted_files = 1
        else:
            for enc_file in matter_enc_dir.glob("*.enc"):
                enc_file.unlink()
                deleted_files += 1
            try:
                if not any(matter_enc_dir.iterdir()):
                    matter_enc_dir.rmdir()
            except OSError:
                pass

    return {
        "matter_id": safe_matter,
        "source_file": safe_file,
        "deleted_chunks": deleted_chunks,
        "deleted_files": deleted_files,
    }
