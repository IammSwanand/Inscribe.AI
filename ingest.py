# ingest.py
import os
import datetime
from pathlib import Path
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


def get_chroma_dir() -> str:
    return os.getenv("CHROMA_PERSIST_DIR", str(BASE_DIR / "chroma_db"))


def get_encrypted_dir() -> str:
    return os.getenv("ENCRYPTED_FILES_DIR", str(BASE_DIR / "encrypted_files"))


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


def ingest_file(filename: str, file_bytes: bytes, uploader: str = "unknown"):
    collection = get_client().get_or_create_collection(name=COLLECTION_NAME)
    print(f"Using collection: {collection.name}")

    # Encrypt and store raw file
    enc_dir = get_encrypted_dir()
    os.makedirs(enc_dir, exist_ok=True)
    enc = encrypt_bytes(file_bytes)
    filepath = os.path.join(enc_dir, filename + ".enc")
    with open(filepath, "wb") as f:
        f.write(enc)

    # Parse per-page to preserve citation metadata
    pages = parse_document_pages(filename, file_bytes)
    embedder = get_embedder()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)

    doc_ids = []
    metadatas = []
    texts = []
    created_at = int(datetime.datetime.now().timestamp())
    chunk_counter = 0

    for page_info in pages:
        page_num = page_info.get("page", 1)
        page_text = page_info.get("text", "")
        if not page_text or not page_text.strip():
            continue

        chunks = splitter.split_text(page_text)
        for chunk in chunks:
            chunk_clean = chunk.strip()
            if not chunk_clean:
                continue
            chunk_id = f"{filename}__p{page_num}__c{chunk_counter}"
            doc_ids.append(chunk_id)
            texts.append(chunk_clean)
            metadatas.append({
                "source_file": filename,
                "page": int(page_num),
                "chunk": chunk_counter,
                "uploader": uploader,
                "created_at": created_at
            })
            chunk_counter += 1

    # Fallback if no text extracted
    if not texts:
        doc_ids.append(f"{filename}__chunk_0")
        texts.append("[NO TEXT EXTRACTED]")
        metadatas.append({
            "source_file": filename,
            "page": 1,
            "chunk": 0,
            "uploader": uploader,
            "created_at": created_at
        })

    # Generate normalized embeddings and persist in Chroma
    embeddings = embedder.encode(
        texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
    )
    collection.upsert(
        ids=doc_ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings.tolist()
    )

    return {"added": len(doc_ids), "file": filename}
