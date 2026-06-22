"""Core business objects shared across ingestion, retrieval, and API layers."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    TXT = "txt"
    ORACLE = "oracle"


class UserRole(str, Enum):
    OMT = "omt"
    STAKEHOLDER = "stakeholder"
    ADMIN = "admin"


class Chunk(BaseModel):
    """A single retrievable unit of text plus its metadata."""

    chunk_id: str
    text: str
    source_document: str
    source_path: str
    document_type: DocumentType
    customer_name: Optional[str] = None
    department: Optional[str] = None
    sheet_name: Optional[str] = None
    row_reference: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    chunk: Chunk
    score: float
    retrieval_method: str  # "bm25" | "vector" | "rrf" | "rerank"


class ChatRequest(BaseModel):
    query: str
    user_id: str
    conversation_id: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, str]] = Field(default_factory=list)
    confidence: Optional[float] = None
    cached: bool = False
    latency_ms: Optional[float] = None
    conversation_id: Optional[str] = None


class EvaluationScore(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    context_precision: float
    query: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class IndexingStatus(BaseModel):
    total_documents: int
    indexed_documents: int
    failed_documents: int
    in_progress: bool = False

    successful_files: List[str] = []
    failed_files: List[Dict] = []
