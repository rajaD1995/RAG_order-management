"""
Unified entry point for turning a file on disk into a list of Chunk objects.
Dispatches to format-specific extraction, then runs shared chunking logic.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — what this file does and why
# ============================================================================
# This file turns a PDF/DOCX/TXT file into a list of `Chunk` objects — small
# pieces of text the rest of the system can search over. An LLM can't read
# a 200-page PDF in one go (context window limits, cost, and "needle in a
# haystack" accuracy problems), so we cut documents into overlapping
# "chunks" first. Each chunk later gets its own embedding (see
# core/retrieval/embedding.py) and gets stored in the vector database.
#
# New concept if you haven't seen it: a "sliding window" splitter.
#   _split_into_chunks() walks through the document `chunk_size` words at a
#   time, but steps forward by less than chunk_size (chunk_size - overlap).
#   That means consecutive chunks share some words. Why? If an important
#   sentence happens to fall right on a chunk boundary, a hard cut would
#   split it in half and neither chunk would make sense alone. Overlap
#   keeps that sentence fully inside at least one chunk.
#
# 💼 INTERVIEW ANGLE — "How would you chunk a book / 2000 files?"
#   The word-count sliding window here is the simplest possible chunking
#   strategy and is fine for a scaffold, but a real interview answer should
#   mention "hierarchical chunking": split by structure first (headings,
#   paragraphs, sections), THEN apply semantic clustering inside each
#   section, and keep a parent/child relationship between a small "child"
#   chunk (high search precision) and a larger "parent" chunk (full context
#   for the LLM). See README.md section 6.1 for example code, and
#   core/retrieval/context_enricher.py for how the parent-child expansion
#   step plugs into the retrieval pipeline. For literally 2000 files, you
#   would also NOT load+chunk+embed them one request at a time like this
#   scaffold's loop in indexing_pipeline.py — you'd push each file onto a
#   task queue (e.g. Celery/RQ) and process them in parallel worker
#   processes, since chunking + embedding is CPU/GPU bound, not I/O bound.
#
# 🚀 PRODUCTION UPGRADE PATH
#   1. Replace `_split_into_chunks` (word-count window) with a structure-aware
#      splitter: use `unstructured` or `langchain.text_splitter` to first
#      split on headings/paragraphs, then sub-split anything still too long.
#   2. Make chunk_size/overlap per-document-type — a contract PDF and a
#      one-line memo shouldn't use the same window size.
#   3. For OCR'd / scanned PDFs, add a confidence threshold and route
#      low-confidence pages to a human-review queue instead of indexing
#      them as fact (see the same idea already implemented for image-only
#      Excel sheets in core/data_ingestion/excel_loader.py).
# ============================================================================


from pathlib import Path
from typing import List

import docx
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models.data_models import Chunk, DocumentType
from utils.config_loader import get
from utils.exception_handler import DocumentParsingError
from utils.helpers import generate_id, normalize_whitespace, stable_hash
from logger.log_manager import log_error, log_info


def _doc_type_for(path: Path) -> DocumentType:
    return {
        ".pdf": DocumentType.PDF,
        ".docx": DocumentType.DOCX,
        ".xlsx": DocumentType.XLSX,
        ".txt": DocumentType.TXT,
    }[path.suffix.lower()]


def _extract_text_pdf(path: Path) -> str:
    text_parts = []
    with fitz.open(path) as doc:
        for page in doc:
            text_parts.append(page.get_text())
    return "\n".join(text_parts)


def _extract_text_docx(path: Path) -> str:
    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _extract_text_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _split_into_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Simple sliding-window splitter by word count. For production, swap in
    `core/data_ingestion` hierarchical/semantic chunking (see notebooks)."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def load_document(path: Path) -> List[Chunk]:
    """
    Load a single document and return a list of Chunk objects.
    Raises DocumentParsingError on failure.
    Note: .xlsx files should go through `excel_loader.MatrixExcelLoader`
    instead, since they need structure-aware parsing, not flat text chunking.
    """
    if not path.exists():
        raise DocumentParsingError(f"File not found: {path}")

    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            raw_text = _extract_text_pdf(path)
        elif suffix == ".docx":
            raw_text = _extract_text_docx(path)
        elif suffix == ".txt":
            raw_text = _extract_text_txt(path)
        else:
            raise DocumentParsingError(f"Unsupported file type for generic loader: {suffix}")
    except Exception as exc:  # noqa: BLE001
        log_error("document_load_failed", path=str(path), error=str(exc))
        raise DocumentParsingError(f"Failed to parse {path.name}: {exc}") from exc

    raw_text = normalize_whitespace(raw_text)
    chunk_size = get("retrieval.chunk_size", 800)
    overlap = get("retrieval.chunk_overlap", 100)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=[
            "\n\n",  # paragraph
            "\n",    # line
            ". ",    # sentence
            " ",     # word
            ""       # character fallback
        ]
    )

    text_chunks = splitter.split_text(raw_text)

    doc_type = _doc_type_for(path)
    chunks = [
        Chunk(
            chunk_id=generate_id(f"{doc_type.value}_{stable_hash(text)}"),
            text=text,
            source_document=path.name,
            source_path=str(path),
            document_type=doc_type,
        )
        for text in text_chunks
    ]
    log_info("document_loaded", path=str(path), num_chunks=len(chunks))
    return chunks



# test
def _extract_text_pdf(path: Path) -> str:
    text_parts = []

    with fitz.open(path) as doc:
        for page_no, page in enumerate(doc):
            page_text = page.get_text()

            print(f"\nPAGE {page_no + 1}")
            print(page_text[:1000])

            text_parts.append(page_text)

    return "\n".join(text_parts)