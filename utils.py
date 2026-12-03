# utils.py
import os
import io
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

_fernet = None

def get_fernet():
    global _fernet
    if _fernet is None:
        try:
            from cryptography.fernet import Fernet
            key = os.getenv("FERNET_KEY")
            if not key:
                key = Fernet.generate_key().decode()
                print("Generated FERNET_KEY:", key)
            _fernet = Fernet(key.encode() if isinstance(key, str) else key)
        except ImportError:
            raise ImportError("cryptography package is required for file encryption/decryption. Install with 'pip install cryptography'")
    return _fernet

def encrypt_bytes(b: bytes) -> bytes:
    return get_fernet().encrypt(b)

def decrypt_bytes(b: bytes) -> bytes:
    return get_fernet().decrypt(b)

# Page-aware file parsers
def parse_pdf_pages(file_bytes: bytes) -> list[dict]:
    """Extract text from PDF on a per-page basis, preserving page numbers."""
    pages = []

    # 1. Try pypdf first
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        for idx, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append({"page": idx + 1, "text": page_text.strip()})
    except Exception:
        pages = []

    # 2. Fallback to pdfminer if pypdf yielded no text
    if not pages:
        try:
            from pdfminer.high_level import extract_pages
            from pdfminer.layout import LTTextContainer
            for idx, page_layout in enumerate(extract_pages(io.BytesIO(file_bytes))):
                page_text = ""
                for element in page_layout:
                    if isinstance(element, LTTextContainer):
                        page_text += element.get_text()
                if page_text.strip():
                    pages.append({"page": idx + 1, "text": page_text.strip()})
        except Exception:
            pass

    # 3. Final fallback: single blob or empty notice
    if not pages:
        try:
            from pdfminer.high_level import extract_text as pdf_extract_text
            with io.BytesIO(file_bytes) as f:
                raw_text = pdf_extract_text(f).strip()
            if raw_text:
                pages.append({"page": 1, "text": raw_text})
        except Exception:
            pass

    if not pages:
        pages.append({"page": 1, "text": "[NO TEXT EXTRACTED]"})

    return pages


def parse_docx_pages(file_bytes: bytes) -> list[dict]:
    """Extract text from DOCX, detecting page breaks when available."""
    try:
        import docx
        with io.BytesIO(file_bytes) as f:
            doc = docx.Document(f)
            pages = []
            current_page_text = []
            current_page = 1

            for p in doc.paragraphs:
                # Detect page break markers in XML runs
                has_break = any(
                    "lastRenderedPageBreak" in run._element.xml or 'w:type="page"' in run._element.xml
                    for run in p.runs
                )
                if has_break and current_page_text:
                    pages.append({"page": current_page, "text": "\n".join(current_page_text).strip()})
                    current_page += 1
                    current_page_text = []

                if p.text.strip():
                    current_page_text.append(p.text)

            if current_page_text:
                pages.append({"page": current_page, "text": "\n".join(current_page_text).strip()})

            if not pages:
                pages.append({"page": 1, "text": "[NO TEXT EXTRACTED]"})
            return pages
    except Exception:
        return [{"page": 1, "text": "[NO TEXT EXTRACTED]"}]


def parse_txt_pages(file_bytes: bytes) -> list[dict]:
    """Extract text from TXT files, supporting page delimiter markers (--- PAGE X ---) if present."""
    import re
    text = file_bytes.decode(errors='ignore').strip()
    if not text:
        return [{"page": 1, "text": "[NO TEXT EXTRACTED]"}]

    # Check for page markers like '--- PAGE 1 ---' or '=== Page 1 ==='
    page_splits = re.split(r'(?i)(?:---|===)\s*page\s*(\d+)\s*(?:---|===)', text)
    if len(page_splits) > 1:
        pages = []
        i = 1
        while i < len(page_splits):
            page_num = int(page_splits[i])
            page_text = page_splits[i + 1].strip() if (i + 1) < len(page_splits) else ""
            if page_text:
                pages.append({"page": page_num, "text": page_text})
            i += 2
        if pages:
            return pages

    return [{"page": 1, "text": text}]


def parse_document_pages(filename: str, file_bytes: bytes) -> list[dict]:
    """Return a list of dicts: [{'page': 1, 'text': '...'}, ...]"""
    name = filename.lower()
    if name.endswith(".pdf"):
        return parse_pdf_pages(file_bytes)
    elif name.endswith(".docx"):
        return parse_docx_pages(file_bytes)
    elif name.endswith(".txt"):
        return parse_txt_pages(file_bytes)
    else:
        text = file_bytes.decode(errors='ignore').strip()
        return [{"page": 1, "text": text if text else "[NO TEXT EXTRACTED]"}]


def parse_document(filename: str, file_bytes: bytes) -> str:
    """Backward-compatible helper returning all extracted text joined together."""
    pages = parse_document_pages(filename, file_bytes)
    return "\n\n".join(p["text"] for p in pages)
