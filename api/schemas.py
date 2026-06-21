"""Pydantic schemas for API request/response bodies (separate from the
internal business models in models/data_models.py so API contracts can
evolve independently of internal representations)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    role: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, str]] = Field(default_factory=list)
    cached: bool = False
    latency_ms: float
    warnings: List[str] = Field(default_factory=list)
    conversation_id: Optional[str] = None


class ReindexRequest(BaseModel):
    source_dir: Optional[str] = None


class ReindexResponse(BaseModel):
    total_documents: int
    indexed_documents: int
    failed_documents: int


class IndexingStatusResponse(BaseModel):
    total_documents: int
    indexed_documents: int
    failed_documents: int
    in_progress: bool


class MetricsResponse(BaseModel):
    uptime_seconds: float
    latency_ms: Dict[str, Any]
    cache_hit_rate: Optional[float]
    avg_ragas_scores: Dict[str, float]


class HealthResponse(BaseModel):
    status: str = "ok"
