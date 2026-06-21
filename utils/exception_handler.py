"""Custom exceptions used across the application."""
from __future__ import annotations


class OMCoPilotError(Exception):
    """Base exception for all application-specific errors."""


class SecurityError(OMCoPilotError):
    """Raised when a request fails a security check (e.g. prompt injection)."""


class TopicDenialError(OMCoPilotError):
    """Raised when a query is outside the allowed domain."""


class RateLimitExceededError(OMCoPilotError):
    """Raised when a user exceeds their allotted queries per hour."""


class DocumentParsingError(OMCoPilotError):
    """Raised when a document cannot be parsed during ingestion."""


class OracleConnectionError(OMCoPilotError):
    """Raised when the Oracle EBS API is unreachable or returns an error."""


class RetrievalError(OMCoPilotError):
    """Raised when the retrieval pipeline fails."""


class GenerationError(OMCoPilotError):
    """Raised when the LLM generation step fails."""


def to_http_status(exc: Exception) -> int:
    """Map a known exception type to an HTTP status code."""
    mapping = {
        SecurityError: 403,
        TopicDenialError: 422,
        RateLimitExceededError: 429,
        DocumentParsingError: 422,
        OracleConnectionError: 502,
        RetrievalError: 500,
        GenerationError: 500,
    }
    for exc_type, status in mapping.items():
        if isinstance(exc, exc_type):
            return status
    return 500
