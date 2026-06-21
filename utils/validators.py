"""Reusable validation helpers for API inputs and ingestion."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from utils.config_loader import get


def is_supported_file(path: Path) -> bool:
    supported = get("document_ingestion.supported_formats", [])
    return path.suffix.lower() in supported


def is_within_size_limit(path: Path) -> bool:
    max_mb = get("document_ingestion.max_file_size_mb", 50)
    if not path.exists():
        return False
    size_mb = path.stat().st_size / (1024 * 1024)
    return size_mb <= max_mb


def validate_query_text(query: str, max_length: int = 2000) -> Optional[str]:
    """Return an error message if invalid, otherwise None."""
    if not query or not query.strip():
        return "Query cannot be empty."
    if len(query) > max_length:
        return f"Query exceeds maximum length of {max_length} characters."
    return None


def validate_user_id(user_id: str) -> Optional[str]:
    if not user_id or len(user_id) < 3:
        return "Invalid user_id."
    return None
