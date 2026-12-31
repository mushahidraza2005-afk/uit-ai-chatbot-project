"""Document Processing Pipeline using PyMuPDF (fitz) with secure validation & chunking."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Document, DocumentChunk
from app.services.vector_store import vector_store

try:
    import pymupdf as fitz  # type: ignore  # PyMuPDF
except ImportError:  # pragma: no cover
    try:
        import fitz  # type: ignore
    except ImportError:
        fitz = None  # type: ignore

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


def validate_upload(filename: str, content: bytes) -> Tuple[str, str]:
    """Validate file extension, size, path safety, and PDF magic bytes."""
    settings = get_settings()
    if not filename:
        raise ValueError("Filename is required.")
    clean_name = Path(filename).name
    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed types: {', '.join(sorted(ALLOWED_EXTENSIONS))}.")
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(content) == 0:
        raise ValueError("Uploaded file is empty.")
    if len(content) > max_bytes:
        raise ValueError(f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB.")
    if ext == ".pdf" and not content.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF signature. File contents do not match PDF format.")
    return clean_name, ext


def extract_pages(file_path: Path) -> List[Tuple[int, str]]:
    """Extract (page_number, text) pairs using PyMuPDF for PDFs or UTF-8 decode for text/markdown."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        if fitz is not None:
            pages: List[Tuple[int, str]] = []
            with fitz.open(str(file_path)) as doc:
                for idx, page in enumerate(doc, start=1):
                    text = page.get_text("text").strip()
                    if text:
                        pages.append((idx, text))
            return pages or [(1, "")]
        # Fallback minimal PDF text extraction if PyMuPDF is not installed yet
        raw = file_path.read_bytes().decode("latin-1", errors="ignore")
        strings = re.findall(r"\(([^()]{3,200})\)", raw)
        extracted = " ".join(s for s in strings if any(ch.isalpha() for ch in s)).strip()
        return [(1, extracted or f"PDF content from {file_path.name} (install PyMuPDF for full parsing).")]

    text = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return [(1, "")]
    # Split long markdown/text documents into virtual pages by section or size
    sections = re.split(r"\n(?=#{1,2}\s+)", text)
    if len(sections) > 1:
        return [(idx, sec.strip()) for idx, sec in enumerate(sections, start=1) if sec.strip()]
    return [(1, text)]


def chunk_text(text: str, chunk_size: int = 750, overlap: int = 120) -> List[str]:
    """Paragraph-aware sliding window chunking for high-precision RAG retrieval."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer breaking on paragraph, newline, or sentence boundary
            for sep in ("\n\n", "\n", ". ", " "):
                pos = cleaned.rfind(sep, start + int(chunk_size * 0.55), end)
                if pos != -1:
                    end = pos + len(sep)
                    break
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def ingest_document_bytes(
    db: Session,
    *,
    title: str,
    filename: str,
    content: bytes,
    doc_type: str = "policy",
    department_id: Optional[int] = None,
    course_id: Optional[int] = None,
    course_code: Optional[str] = None,
    uploaded_by: Optional[int] = None,
    access_level: str = "public",
    source_url: Optional[str] = None,
    skip_if_duplicate: bool = False,
) -> Document:
    """Validate, persist to disk safely, extract pages, chunk, store in DB & index in Vector DB."""
    settings = get_settings()
    clean_name, ext = validate_upload(filename, content)
    sha = hashlib.sha256(content).hexdigest()

    existing = db.query(Document).filter(Document.sha256_hash == sha).first()
    if existing:
        if skip_if_duplicate:
            return existing
        raise ValueError(f"Duplicate document already indexed as '{existing.title}'.")

    safe_disk_name = f"{uuid.uuid4().hex}{ext}"
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    disk_path = (upload_dir / safe_disk_name).resolve()
    if upload_dir.resolve() not in disk_path.parents:
        raise ValueError("Invalid target path.")
    disk_path.write_bytes(content)

    pages = extract_pages(disk_path)
    doc = Document(
        title=title.strip() or clean_name,
        filename=clean_name,
        file_path=str(disk_path),
        doc_type=doc_type,
        department_id=department_id,
        course_id=course_id,
        uploaded_by=uploaded_by,
        page_count=len(pages),
        chunk_count=0,
        status="processing",
        sha256_hash=sha,
        access_level=access_level,
        source_url=source_url,
    )
    db.add(doc)
    db.flush()

    db_chunks: List[DocumentChunk] = []
    vec_records: List[Dict[str, Any]] = []
    chunk_idx = 0

    for page_num, page_text in pages:
        for piece in chunk_text(page_text):
            emb_id = f"doc_{doc.id}_p{page_num}_c{chunk_idx}"
            meta = {
                "document_id": doc.id,
                "doc_title": doc.title,
                "filename": clean_name,
                "doc_type": doc_type,
                "page_number": page_num,
                "chunk_index": chunk_idx,
                "department_id": department_id,
                "course_id": course_id,
                "course_code": course_code or "",
                "access_level": access_level,
                "source_url": source_url or "",
            }
            db_chunks.append(
                DocumentChunk(
                    document_id=doc.id,
                    page_number=page_num,
                    chunk_index=chunk_idx,
                    content=piece,
                    metadata_json=meta,
                    embedding_id=emb_id,
                )
            )
            vec_records.append({"id": emb_id, "text": piece, "metadata": meta})
            chunk_idx += 1

    db.add_all(db_chunks)
    doc.chunk_count = len(db_chunks)
    doc.status = "indexed"
    db.commit()
    db.refresh(doc)

    vector_store.add_chunks(vec_records)
    return doc


def reindex_all_documents(db: Session) -> int:
    """Rebuild vector store entries from persisted DocumentChunk records."""
    chunks = db.query(DocumentChunk).all()
    if not chunks:
        return 0
    records = [
        {"id": c.embedding_id, "text": c.content, "metadata": c.metadata_json or {}}
        for c in chunks
    ]
    vector_store.add_chunks(records)
    return len(records)


def delete_document_complete(db: Session, document: Document) -> None:
    vector_store.delete_document(document.id)
    try:
        path = Path(document.file_path)
        if path.exists():
            path.unlink()
    except OSError:
        pass
    db.delete(document)
    db.commit()
